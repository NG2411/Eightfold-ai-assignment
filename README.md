# Multi-Source Candidate Data Transformer

Eightfold AIs take-home assignment — turns messy candidate inputs from several sources into **one canonical profile per candidate**: fixed fields, normalized formats, deduplicated values, provenance on every field, and per-field confidence. Wrong-but-confident is treated as worse than honestly empty.

## Sources handled

| Source | Type | Input | Method |
|--------|------|-------|--------|
| **ATS JSON** | Structured | `.json` in `input/<candidate>/` | Rule-based field inference + incremental registry (no LLM) |
| **Resume** | Unstructured | `.pdf` or `.txt` | Gemini extraction |
| **Recruiter notes** | Unstructured | `.txt` | Gemini extraction |
| **GitHub** | Unstructured | URL in ATS, resume, notes, or optional `github.txt` | GitHub REST API (profile + repo languages) |

At least one structured and one unstructured source are required by the assignment; any source may be missing — the pipeline still emits JSON with nulls rather than crashing.

## Pipeline

```
discover inputs → extract (per source) → normalize → merge → validate → project → output JSON
```

- **Extract** — ATS uses three-signal field inference (`field_inference.py`) cached in `registry/ats_json.json`. Resume/notes use Gemini. GitHub runs when a profile URL is discovered anywhere in the candidate folder.
- **Normalize** — E.164 phones (country-aware), ISO country codes, `YYYY-MM` dates, canonical skill names.
- **Merge** — Source priority: resume > ATS > notes; GitHub repo skills are additive-only. Conflicts keep the winner and record losers in provenance.
- **Project** — Reshape the internal canonical record via runtime config (`configs/default.json` or `configs/slim.json`) without code changes.

## Setup

```bash
cd candidate-transformer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: add API keys
```

| Variable | Required | Purpose |
|----------|----------|---------|
| `GEMINI_API_KEY` | For resume/notes | Free key at [Google AI Studio](https://aistudio.google.com/apikey) |
| `GEMINI_MODEL` | Optional | Default model for resume/notes (see `.env.example`) |
| `GITHUB_TOKEN` | Optional | Raises GitHub API limit from 60/hr to 5000/hr |
| `BULK_DELAY_SECONDS` | Optional | Pause between candidates in `--all` mode (default: 2) |

ATS-only runs work without any API keys.

## Quick start

Drop source files into a folder under `input/`:

```
input/c1/
  ats.json                 # any .json (ATS data)
  Nayan_Resume.pdf         # or resume.txt / cv.pdf
  recruiter_notes.txt      # optional
  github.txt               # optional — URL also picked up from ATS/resume
```

Run:

```bash
python3 cli.py c1              # → output/c1/result.json
python3 cli.py c1 --slim       # → output/c1_slim/result.json  (custom config)
python3 cli.py c1 -v           # verbose logging
```

## Bulk mode

Process every subfolder of `input/`:

```bash
python3 cli.py --all -v
python3 cli.py --all --slim -v
python3 cli.py --all --delay 5   # seconds between candidates (Gemini pacing)
```

Writes `output/<id>/result.json` per candidate and a summary at `output/_batch_report.json`. Exit code **1** if any candidate failed (empty folders are skipped, not failed).

## File discovery

The CLI auto-picks one file per role from each candidate folder:

| Role | Rule |
|------|------|
| **ATS** | Best `.json` matching `ats`, `candidate`, or `applicant`; or the sole `.json` |
| **Resume** | Best `.pdf` or `.txt` matching `resume` / `cv`; or the sole remaining `.txt` |
| **Notes** | Best `.txt` matching `notes`, `recruiter`, or `note` |
| **GitHub** | `github.txt` if present; otherwise URL from ATS JSON, resume text/PDF links, or notes |

## Advanced usage (explicit paths)

```bash
python3 cli.py \
  --ats input/c1/ats.json \
  --resume input/c1/Nayan_Resume.pdf \
  --notes input/c1/recruiter_notes.txt \
  --config configs/default.json \
  --output output/c1/result.json
```

### CLI reference

| Argument / flag | Description |
|-----------------|-------------|
| `c1` | Candidate folder name under `input/` |
| `--all` | Process every subfolder of `--input-root` |
| `--input-root` | Candidate folders root (default: `input`) |
| `--delay` | Seconds between candidates in `--all` mode (default: 2) |
| `--slim` | Use `configs/slim.json`; output to `output/<name>_slim/` |
| `--ats` / `--resume` / `--notes` / `--github` | Override source file paths |
| `--config` | Override projection config |
| `--output` | Override output file path |
| `-v` / `--verbose` | Info-level logging |

## Output

### Default schema

Full canonical profile — see `configs/default.json`. Sample output for the provided inputs:

```
output/c1/result.json
```

Fields include `candidate_id`, `full_name`, `emails`, `phones` (E.164), `location` (country as ISO-3166 alpha-2), `links`, `headline`, `years_experience`, `skills`, `experience`, `education`, `provenance`, and `overall_confidence`.

### Custom config (assignment twist)

`configs/slim.json` demonstrates runtime reshape — subset of fields, remapping, normalization, provenance toggle:

```json
{
  "fields": [
    { "path": "full_name", "type": "string", "required": true },
    { "path": "primary_email", "from": "emails[0]", "type": "string", "required": true },
    { "path": "phone", "from": "phones[0]", "type": "string", "normalize": "E164" },
    { "path": "skills", "from": "skills[].name", "type": "string[]", "normalize": "canonical" }
  ],
  "include_confidence": true,
  "include_provenance": true,
  "on_missing": "null"
}
```

Run with `--slim` to produce `output/<candidate>_slim/result.json`.

## Project layout

```
candidate-transformer/
├── cli.py                       # CLI entry point
├── pipeline/
│   ├── extractors/              # ATS, resume, notes, GitHub
│   ├── field_inference.py       # three-signal ATS column matcher
│   ├── normalize.py             # phones, dates, countries, skills
│   ├── merge.py                 # cross-source merge + conflict resolution
│   ├── confidence.py            # per-field and overall confidence
│   └── projection.py            # config-driven output reshape
├── schema/canonical.py          # Pydantic CandidateProfile (internal record)
├── configs/
│   ├── default.json             # full canonical output
│   └── slim.json                # subset + remap (assignment example)
├── registry/ats_json.json       # incremental ATS column-name cache
├── data/skills_aliases.json     # skill canonicalization aliases
├── input/<candidate>/           # drop source files here
├── output/                      # generated JSON (gitignored)
├── requirements.txt
└── .env.example
```

## ATS field mapping

Unknown ATS column names (e.g. `mobile`, `contact_email`, `yrs_exp`) are mapped to canonical paths using **rule-based inference** — field-name keywords, value shape (email regex, phone pattern, skill arrays), and scalar vs list cardinality. Results are cached incrementally in `registry/ats_json.json`; low-confidence columns are stored as `needs_review` and not applied. No LLM is used for ATS mapping.

## Assumptions

- One candidate folder = one person; files in that folder belong together.
- ATS input is a JSON **object** (not an array).
- Resume/notes extraction requires `GEMINI_API_KEY`; quality depends on the model configured.
- GitHub enrichment requires a discoverable public profile URL and network access.
- Phone normalization uses the merged profile's country (e.g. `IN` for India) to parse local formats like `07058932265` → `+917058932265`.
- Same inputs → same output (deterministic merge and inference; LLM temperature kept low).

## Deliberately descoped

Under time pressure, these assignment options were **not** implemented:

- Recruiter **CSV** export source
- **LinkedIn** profile scraping/API
- Per-vendor ATS registry files (single accumulating registry is used instead)
- Automatic retry/backoff on Gemini 429 in bulk runs
- UI (CLI only)
- Fixing all file-discovery edge cases (e.g. lone `.txt` misclassified as notes)

## Design document

Stage 1 one-page design PDF submitted separately per assignment instructions (`<YourFullName>_<YourEmail>_Eightfold.pdf`).
