"""Command-line surface for the Multi-Source Candidate Data Transformer.

Simple usage — drop files in input/<name>/ and run:

    python cli.py c1              -> output/c1/result.json
    python cli.py c1 --slim       -> output/c1_slim/result.json

Bulk usage — every subfolder of input/ (GitHub URL from github.txt, ATS, or resume):

    python cli.py --all           -> output/<id>/result.json for each id
    python cli.py --all --slim -v
    python cli.py --all --delay 2 # seconds between candidates (Gemini pacing)

Advanced usage (explicit paths):

    python cli.py \\
        --ats inputs/candidate_ats.json \\
        --resume inputs/resume.txt \\
        --notes inputs/recruiter_notes.txt \\
        --config configs/slim.json \\
        --output output/result.json

API key: resume/notes use Google Gemini (gemini-2.0-flash). Set GEMINI_API_KEY
in your environment or in a .env file at the project root (see .env.example).
Get a free key at https://aistudio.google.com/apikey.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import click

from pipeline.extractors.ats_extractor import ATSExtractor
from pipeline.extractors.github_extractor import GitHubExtractor, discover_github_url
from pipeline.extractors.notes_extractor import NotesExtractor
from pipeline.extractors.resume_extractor import ResumeExtractor
from pipeline.merge import merge
from pipeline.normalize import normalize_source_result, renormalize_merged_phones
from pipeline.projection import project, validate_canonical, validate_projection

logger = logging.getLogger("candidate_transformer")

DEFAULT_CONFIG = "configs/default.json"
SLIM_CONFIG = "configs/slim.json"
RESULT_FILENAME = "result.json"
BATCH_REPORT_FILENAME = "_batch_report.json"
DEFAULT_BULK_DELAY_SECONDS = 2.0


#: Per-candidate file holding the public GitHub profile URL.
GITHUB_FILENAME = "github.txt"


@dataclass(frozen=True)
class CandidateSources:
    ats: Optional[Path] = None
    resume: Optional[Path] = None
    notes: Optional[Path] = None
    github: Optional[Path] = None


@dataclass(frozen=True)
class CandidateRunResult:
    candidate: str
    status: str
    output_path: Optional[str] = None
    error: Optional[str] = None
    sources: Optional[dict[str, Optional[str]]] = None


def _load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader: KEY=VALUE lines, without overriding real env vars."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _score_name(name: str, keywords: tuple[str, ...]) -> int:
    lower = name.lower()
    return sum(1 for kw in keywords if kw in lower)


def _pick_best(candidates: list[Path], keywords: tuple[str, ...]) -> Optional[Path]:
    if not candidates:
        return None
    return max(candidates, key=lambda p: (_score_name(p.name, keywords), p.name.lower()))


def discover_sources(input_dir: Path) -> CandidateSources:
    """Infer ATS JSON, resume, and notes files from a candidate input folder."""
    if not input_dir.is_dir():
        raise click.ClickException(f"Input folder not found: {input_dir}")

    files = sorted(
        p for p in input_dir.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    if not files:
        raise click.ClickException(f"No files found in {input_dir}")

    jsons = [p for p in files if p.suffix.lower() == ".json"]
    pdfs = [p for p in files if p.suffix.lower() == ".pdf"]
    txts = [p for p in files if p.suffix.lower() == ".txt"]

    notes = _pick_best(txts, ("notes", "recruiter", "note"))
    resume_txts = [p for p in txts if p != notes]
    resume = _pick_best(pdfs, ("resume", "cv")) or _pick_best(resume_txts, ("resume", "cv"))
    if resume is None and len(resume_txts) == 1:
        resume = resume_txts[0]

    ats = _pick_best(jsons, ("ats", "candidate", "applicant"))
    if ats is None and len(jsons) == 1:
        ats = jsons[0]

    # GitHub is an optional, exactly-named source: present -> use it, absent ->
    # skip silently (it is not an error for a candidate to have no github.txt).
    github_file = input_dir / GITHUB_FILENAME
    github = github_file if github_file.is_file() else None

    return CandidateSources(ats=ats, resume=resume, notes=notes, github=github)


def resolve_candidate_run(candidate: str, slim: bool, input_root: str = "input") -> tuple[CandidateSources, str, Path]:
    """Map a candidate id to discovered sources, config path, and output file."""
    input_dir = Path(input_root) / candidate
    sources = discover_sources(input_dir)

    config_path = SLIM_CONFIG if slim else DEFAULT_CONFIG
    output_name = f"{candidate}_slim" if slim else candidate
    output_path = Path("output") / output_name / RESULT_FILENAME
    return sources, config_path, output_path


def list_candidate_ids(input_root: str = "input") -> list[str]:
    """Return sorted candidate folder names under ``input_root``."""
    root = Path(input_root)
    if not root.is_dir():
        raise click.ClickException(f"Input root not found: {root}")
    ids = sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and not p.name.startswith(".")
    )
    if not ids:
        raise click.ClickException(f"No candidate folders found in {root}")
    return ids


def _sources_summary(sources: CandidateSources) -> dict[str, Optional[str]]:
    return {
        "ats": str(sources.ats) if sources.ats else None,
        "resume": str(sources.resume) if sources.resume else None,
        "notes": str(sources.notes) if sources.notes else None,
        "github": str(sources.github) if sources.github else None,
    }


def _resolve_bulk_delay(delay: Optional[float]) -> float:
    if delay is not None:
        return max(0.0, delay)
    env = os.environ.get("BULK_DELAY_SECONDS")
    if env is not None and env.strip():
        try:
            return max(0.0, float(env))
        except ValueError:
            logger.warning("Ignoring invalid BULK_DELAY_SECONDS=%r", env)
    return DEFAULT_BULK_DELAY_SECONDS


def run_candidate(
    candidate: str,
    *,
    slim: bool,
    input_root: str = "input",
    config_path: Optional[str] = None,
) -> CandidateRunResult:
    """Discover sources for one candidate and run the pipeline."""
    try:
        sources, auto_config, output_path = resolve_candidate_run(candidate, slim, input_root)
    except click.ClickException as exc:
        return CandidateRunResult(
            candidate=candidate,
            status="skipped",
            error=str(exc),
        )

    resolved_config = config_path or auto_config
    summary = _sources_summary(sources)
    if not any(summary.values()):
        return CandidateRunResult(
            candidate=candidate,
            status="skipped",
            error="no_sources_discovered",
            sources=summary,
        )

    try:
        run_pipeline(
            ats_path=summary["ats"],
            resume_path=summary["resume"],
            notes_path=summary["notes"],
            github_path=summary["github"],
            config_path=resolved_config,
            output_path=str(output_path),
        )
    except click.ClickException as exc:
        return CandidateRunResult(
            candidate=candidate,
            status="failed",
            output_path=str(output_path),
            error=str(exc),
            sources=summary,
        )

    return CandidateRunResult(
        candidate=candidate,
        status="ok",
        output_path=str(output_path),
        sources=summary,
    )


def run_bulk(
    *,
    slim: bool,
    input_root: str = "input",
    config_path: Optional[str] = None,
    delay_seconds: Optional[float] = None,
) -> dict[str, Any]:
    """Process every candidate folder sequentially and write a batch report."""
    candidate_ids = list_candidate_ids(input_root)
    delay = _resolve_bulk_delay(delay_seconds)
    results: list[CandidateRunResult] = []

    for index, candidate in enumerate(candidate_ids):
        if index > 0 and delay > 0:
            logger.info("Bulk delay %.1fs before %s", delay, candidate)
            time.sleep(delay)

        logger.info("Bulk processing candidate %s (%d/%d)", candidate, index + 1, len(candidate_ids))
        results.append(run_candidate(
            candidate,
            slim=slim,
            input_root=input_root,
            config_path=config_path,
        ))

    counts = {"ok": 0, "failed": 0, "skipped": 0}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1

    report = {
        "total": len(results),
        **counts,
        "input_root": input_root,
        "delay_seconds": delay,
        "results": [asdict(r) for r in results],
    }

    report_path = Path("output") / BATCH_REPORT_FILENAME
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    click.echo(
        f"Bulk complete: {counts['ok']} ok, {counts['failed']} failed, "
        f"{counts['skipped']} skipped — report at {report_path}",
        err=True,
    )
    return report


def run_pipeline(
    *,
    ats_path: Optional[str],
    resume_path: Optional[str],
    notes_path: Optional[str],
    github_path: Optional[str] = None,
    config_path: str,
    output_path: Optional[str],
) -> dict[str, Any]:
    """Execute extract -> normalize -> merge -> project and optionally write JSON.

    Extractors never raise: each returns a SourceResult and skipped/partial
    sources are logged. A record is *always* emitted — even when every source is
    skipped (all-null fields, confidence 0.0).
    """
    results = []
    primary_jobs = [
        (ats_path, ATSExtractor(), "ats_json"),
        (resume_path, ResumeExtractor(), "resume"),
        (notes_path, NotesExtractor(), "recruiter_notes"),
    ]
    provided = False
    for path, extractor, label in primary_jobs:
        if not path:
            continue
        provided = True
        result = normalize_source_result(extractor.safe_extract(path))
        if result.status == "skipped":
            logger.warning("Source skipped: %s (%s) — %s", path, label, "; ".join(result.errors))
        elif result.warnings:
            logger.info("Source partial: %s (%s) — %s", path, label, "; ".join(result.warnings))
        else:
            logger.info("Extracted from %s (%s)", path, label)
        results.append(result)

    github_url = discover_github_url(
        github_path=github_path,
        ats_path=ats_path,
        resume_path=resume_path,
        notes_path=notes_path,
        source_results=results,
    )
    if github_url:
        provided = True
        gh_result = normalize_source_result(GitHubExtractor().safe_extract_from_url(github_url))
        if gh_result.status == "skipped":
            logger.warning(
                "GitHub API skipped for discovered URL %s — %s",
                github_url,
                "; ".join(gh_result.errors),
            )
        elif gh_result.warnings:
            logger.info("GitHub partial: %s — %s", github_url, "; ".join(gh_result.warnings))
        else:
            logger.info("Extracted from GitHub API (%s)", github_url)
        results.append(gh_result)

    if not provided:
        raise click.ClickException("No sources provided — nothing to transform.")

    try:
        merged = merge(results)
        merged = renormalize_merged_phones(merged)
        canonical = validate_canonical(merged)
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        output = project(canonical, config)
        validate_projection(output, config)
    except Exception as exc:
        raise click.ClickException(f"Pipeline failed: {exc}")

    payload = json.dumps(output, indent=2, ensure_ascii=False)
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload + "\n", encoding="utf-8")
        click.echo(f"Wrote {output_path}", err=True)
    else:
        click.echo(payload)

    return output


@click.command()
@click.argument("candidate", required=False)
@click.option(
    "--all",
    "process_all",
    is_flag=True,
    help="Process every subfolder of input/ (writes output/_batch_report.json).",
)
@click.option(
    "--input-root",
    default="input",
    show_default=True,
    type=click.Path(file_okay=False),
    help="Root folder containing one subfolder per candidate.",
)
@click.option(
    "--delay",
    "delay_seconds",
    default=None,
    type=float,
    help="Seconds to wait between candidates in --all mode (default: 2, or BULK_DELAY_SECONDS).",
)
@click.option("--slim", is_flag=True, help="Use slim projection (output/<candidate>_slim/).")
@click.option("--ats", "ats_path", type=click.Path(dir_okay=False), help="ATS JSON source.")
@click.option("--resume", "resume_path", type=click.Path(dir_okay=False), help="Resume PDF/TXT source.")
@click.option("--notes", "notes_path", type=click.Path(dir_okay=False), help="Recruiter notes TXT source.")
@click.option("--github", "github_path", type=click.Path(dir_okay=False), help="GitHub profile URL source (github.txt).")
@click.option(
    "--config",
    "config_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Output-projection config (overrides --slim default).",
)
@click.option("--output", "output_path", default=None, type=click.Path(dir_okay=False), help="Write JSON here (default: stdout).")
@click.option("-v", "--verbose", is_flag=True, help="Verbose logging.")
def main(
    candidate: Optional[str],
    process_all: bool,
    input_root: str,
    delay_seconds: Optional[float],
    slim: bool,
    ats_path: Optional[str],
    resume_path: Optional[str],
    notes_path: Optional[str],
    github_path: Optional[str],
    config_path: Optional[str],
    output_path: Optional[str],
    verbose: bool,
) -> None:
    """Transform candidate sources into a canonical profile."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
        stream=sys.stderr,
    )
    _load_dotenv()

    if process_all and candidate:
        raise click.ClickException("Use either a candidate id or --all, not both.")
    if process_all and any((ats_path, resume_path, notes_path, github_path, output_path)):
        raise click.ClickException("--all discovers sources per folder; omit explicit --ats/--resume/--notes/--github/--output.")

    if process_all:
        report = run_bulk(
            slim=slim,
            input_root=input_root,
            config_path=config_path,
            delay_seconds=delay_seconds,
        )
        if report["failed"] > 0:
            raise SystemExit(1)
        return

    if candidate:
        sources, auto_config, auto_output = resolve_candidate_run(candidate, slim, input_root)
        if ats_path is None and sources.ats:
            ats_path = str(sources.ats)
            logger.info("Using ATS source: %s", ats_path)
        if resume_path is None and sources.resume:
            resume_path = str(sources.resume)
            logger.info("Using resume source: %s", resume_path)
        if notes_path is None and sources.notes:
            notes_path = str(sources.notes)
            logger.info("Using notes source: %s", notes_path)
        if github_path is None and sources.github:
            github_path = str(sources.github)
            logger.info("Using GitHub source: %s", github_path)
        if config_path is None:
            config_path = auto_config
        if output_path is None:
            output_path = str(auto_output)
    else:
        if not any((ats_path, resume_path, notes_path, github_path)):
            raise click.ClickException(
                "Provide a candidate id (e.g. 'c1') or explicit --ats / --resume / --notes / --github paths."
            )
        if config_path is None:
            config_path = SLIM_CONFIG if slim else DEFAULT_CONFIG
        if slim and output_path is None:
            raise click.ClickException("--slim without a candidate id requires --output.")

    run_pipeline(
        ats_path=ats_path,
        resume_path=resume_path,
        notes_path=notes_path,
        github_path=github_path,
        config_path=config_path,
        output_path=output_path,
    )


if __name__ == "__main__":
    main()
