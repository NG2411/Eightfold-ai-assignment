from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Callable, Optional, Sequence
from urllib.parse import urlparse

import requests

from ..source_result import SourceResult
from .base_extractor import BaseExtractor, empty_profile

logger = logging.getLogger(__name__)

#: Public GitHub REST API root.
GITHUB_API_BASE = "https://api.github.com"

#: Every API call is bounded so a hung connection can't stall the pipeline.
REQUEST_TIMEOUT = 10

#: Polite delay between the profile and repos calls (helps the 60/hr limit).
INTER_CALL_SLEEP_SECONDS = 1.0

#: The per-candidate file holding the profile URL.
GITHUB_TXT_FILENAME = "github.txt"

#: Marker source id for skills inferred from repo languages. Must match the
#: constant of the same value in ``pipeline/merge.py`` — the merge layer keys its
#: "additive only" rule on this string.
INFERRED_SKILL_SOURCE = "github_repo_inference"

#: Per-field trust levels. These are deliberately modest: GitHub profile data is
#: self-reported, often a display name/outdated bio, and free-text location.
CONF_FULL_NAME = 0.70    # display name, may not be the legal name
CONF_HEADLINE = 0.65     # bio, may be outdated
CONF_LOCATION = 0.60     # free text, parsed best-effort
CONF_PORTFOLIO = 0.80    # blog URL, usually deliberate
CONF_GITHUB_LINK = 0.99  # the canonical profile URL — definitive
CONF_EMAIL = 0.85        # public profile email, when present

#: Loose profile-URL matcher for raw text / JSON scans (scheme optional).
GITHUB_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/(?!orgs/|settings/|marketplace/|"
    r"sponsors/|login/|features/)([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)"
    r"(?:/[^\s\"'<>]*)?",
    re.IGNORECASE,
)

#: Source priority when multiple extracted profiles mention GitHub.
_EXTRACTED_SOURCE_ORDER = ("ats_json", "resume", "recruiter_notes")


def parse_github_username(url: str) -> Optional[str]:
    """Pull the username out of a GitHub profile URL (scheme optional)."""
    raw = (url or "").strip()
    if not raw:
        return None
    parsed = urlparse(raw if "//" in raw else f"https://{raw}")
    host = (parsed.netloc or "").lower()
    if "github.com" not in host or "gist.github.com" in host:
        return None
    segments = [s for s in parsed.path.split("/") if s]
    if not segments:
        return None
    username = segments[0]
    if username.lower() in {"orgs", "settings", "marketplace", "sponsors", "login", "features"}:
        return None
    return username


def normalize_github_profile_url(url: str) -> Optional[str]:
    """Return a canonical https profile URL, or None if not a profile link."""
    username = parse_github_username(url)
    if not username:
        return None
    return f"https://github.com/{username}"


def find_github_url_in_text(text: str) -> Optional[str]:
    """Return the first GitHub profile URL found in free text."""
    if not text:
        return None
    for match in GITHUB_URL_RE.finditer(text):
        candidate = match.group(0)
        normalized = normalize_github_profile_url(candidate)
        if normalized:
            return normalized
    return None


def find_github_url_in_json(data: Any) -> Optional[str]:
    """Walk a JSON-like structure and return the first GitHub profile URL."""
    if isinstance(data, str):
        return normalize_github_profile_url(data) or find_github_url_in_text(data)
    if isinstance(data, dict):
        for value in data.values():
            found = find_github_url_in_json(value)
            if found:
                return found
        return None
    if isinstance(data, list):
        for item in data:
            found = find_github_url_in_json(item)
            if found:
                return found
    return None


def read_github_txt(source_path: str) -> Optional[str]:
    """Read the first non-empty line from ``github.txt`` as a profile URL."""
    path = source_path
    if os.path.isdir(source_path):
        path = os.path.join(source_path, GITHUB_TXT_FILENAME)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            content = fh.read()
    except OSError:
        return None
    line = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")
    return normalize_github_profile_url(line)


def _read_source_text(source_path: Optional[str]) -> str:
    if not source_path or not os.path.exists(source_path):
        return ""
    if source_path.lower().endswith(".pdf"):
        try:
            import pdfplumber
        except ImportError:
            return ""
        try:
            with pdfplumber.open(source_path) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages)
        except Exception:
            return ""
    try:
        with open(source_path, "r", encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return ""


def _read_pdf_github_hyperlink(source_path: Optional[str]) -> Optional[str]:
    if not source_path or not source_path.lower().endswith(".pdf"):
        return None
    try:
        import pdfplumber
    except ImportError:
        return None
    try:
        with pdfplumber.open(source_path) as pdf:
            for page in pdf.pages:
                for link in page.hyperlinks or []:
                    uri = link.get("uri")
                    if isinstance(uri, str):
                        normalized = normalize_github_profile_url(uri)
                        if normalized:
                            return normalized
    except Exception:
        return None
    return None


def _github_link_from_result(result: SourceResult) -> Optional[str]:
    if result.status == "skipped":
        return None
    links = result.data.get("links") or {}
    github = links.get("github")
    if isinstance(github, str) and github.strip():
        return normalize_github_profile_url(github.strip())
    return None


def discover_github_url(
    *,
    github_path: Optional[str] = None,
    ats_path: Optional[str] = None,
    resume_path: Optional[str] = None,
    notes_path: Optional[str] = None,
    source_results: Optional[Sequence[SourceResult]] = None,
) -> Optional[str]:
    """Find a GitHub profile URL from explicit file, extracted fields, or raw scans.

    Priority: ``github.txt`` → extracted ``links.github`` (ATS, resume, notes) →
    raw ATS JSON → raw resume text/PDF links → raw notes text.
    """
    if github_path:
        url = read_github_txt(github_path)
        if url:
            logger.info("Discovered GitHub URL from %s", github_path)
            return url

    results_by_id = {
        result.source_id: result
        for result in (source_results or [])
        if result.status != "skipped"
    }
    for source_id in _EXTRACTED_SOURCE_ORDER:
        result = results_by_id.get(source_id)
        if result is None:
            continue
        url = _github_link_from_result(result)
        if url:
            logger.info("Discovered GitHub URL from extracted %s links.github", source_id)
            return url

    if ats_path and os.path.exists(ats_path):
        try:
            with open(ats_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            url = find_github_url_in_json(raw)
            if url:
                logger.info("Discovered GitHub URL in ATS JSON %s", ats_path)
                return url
        except (OSError, json.JSONDecodeError):
            pass

    if resume_path:
        url = _read_pdf_github_hyperlink(resume_path)
        if url:
            logger.info("Discovered GitHub URL in resume PDF hyperlink %s", resume_path)
            return url
        url = find_github_url_in_text(_read_source_text(resume_path))
        if url:
            logger.info("Discovered GitHub URL in resume text %s", resume_path)
            return url

    if notes_path:
        url = find_github_url_in_text(_read_source_text(notes_path))
        if url:
            logger.info("Discovered GitHub URL in notes text %s", notes_path)
            return url

    return None


class GitHubExtractor(BaseExtractor):
    source_id = "github"

    # --- Robust entry point ---------------------------------------------------
    def safe_extract(self, source_path: str) -> SourceResult:
        """Extract from ``github.txt`` (file or candidate folder containing it)."""
        url = read_github_txt(source_path)
        if url is None:
            err = "github_txt_not_found" if not os.path.exists(
                source_path if os.path.isfile(source_path)
                else os.path.join(source_path, GITHUB_TXT_FILENAME)
            ) else "no_valid_github_url"
            logger.info("GitHub source skipped (%s): %s", err, source_path)
            return SourceResult.skipped(self.source_id, err)
        return self.safe_extract_from_url(url)

    def safe_extract_from_url(self, url: str) -> SourceResult:
        """Fetch GitHub profile + repos for a profile URL or username."""
        username = parse_github_username(url)
        if username is None:
            logger.info("GitHub source skipped: no_valid_github_url (%s)", url)
            return SourceResult.skipped(self.source_id, "no_valid_github_url")

        headers = self._headers()
        profile = empty_profile()
        warnings: list[str] = []

        try:
            resp = requests.get(
                f"{GITHUB_API_BASE}/users/{username}",
                headers=headers,
                timeout=REQUEST_TIMEOUT,
            )
        except requests.exceptions.RequestException as exc:
            logger.warning("GitHub profile request failed for %s: %s — skipping source", username, exc)
            return SourceResult.skipped(self.source_id, f"github_network_error: {exc}")

        skip_reason = self._status_to_skip(resp.status_code)
        if skip_reason:
            if skip_reason == "github_rate_limited":
                logger.warning(
                    "GitHub API rate limit hit (403) for '%s'. Unauthenticated requests are "
                    "capped at 60/hour — wait and retry, or set a GITHUB_TOKEN environment "
                    "variable to raise the limit to 5000/hour.",
                    username,
                )
            else:
                logger.info("GitHub profile call returned %s for '%s' — skipping source", resp.status_code, username)
            return SourceResult.skipped(self.source_id, skip_reason)

        profile_data = self._safe_json(resp)
        if not isinstance(profile_data, dict):
            logger.warning("GitHub profile response for '%s' was not a JSON object — skipping source", username)
            return SourceResult.skipped(self.source_id, "github_bad_json")

        self._map_profile(profile_data, profile, warnings)
        repos_failed = self._extract_repos(username, headers, profile, warnings)

        has_core = bool(profile["full_name"] or profile["headline"])
        if not has_core:
            warnings.append("github_no_core_fields")

        if repos_failed or warnings:
            return SourceResult.partial(self.source_id, profile, warnings)
        return SourceResult.ok(self.source_id, profile)

    def extract(self, source_path: str) -> dict[str, Any]:
        """Backwards-compatible dict API — delegates to ``safe_extract``."""
        return self.safe_extract(source_path).data

    _parse_username = staticmethod(parse_github_username)

    # --- HTTP helpers --------------------------------------------------------
    @staticmethod
    def _headers() -> dict[str, str]:
        """Standard GitHub headers, with an optional bearer token from the env."""
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "candidate-transformer",
        }
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    @staticmethod
    def _status_to_skip(status_code: int) -> Optional[str]:
        """Map a profile-call HTTP status to a skip reason, or None for 200."""
        if status_code == 200:
            return None
        if status_code == 404:
            return "github_user_not_found"
        if status_code == 403:
            return "github_rate_limited"
        return f"github_api_error: {status_code}"

    @staticmethod
    def _safe_json(resp: Any) -> Any:
        """Parse a response body as JSON, returning None on failure."""
        try:
            return resp.json()
        except ValueError:
            return None

    def _extract_repos(
        self, username: str, headers: dict[str, str], profile: dict[str, Any], warnings: list[str]
    ) -> bool:
        """Fetch repos and map languages to skills. Returns True if it failed."""
        time.sleep(INTER_CALL_SLEEP_SECONDS)
        try:
            resp = requests.get(
                f"{GITHUB_API_BASE}/users/{username}/repos?per_page=100",
                headers=headers,
                timeout=REQUEST_TIMEOUT,
            )
        except requests.exceptions.RequestException as exc:
            logger.warning("GitHub repos request failed for '%s': %s — using profile data only", username, exc)
            warnings.append("github_repos_failed: network_error")
            return True

        if resp.status_code != 200:
            reason = "rate_limited" if resp.status_code == 403 else str(resp.status_code)
            logger.info("GitHub repos call returned %s for '%s' — using profile data only", resp.status_code, username)
            warnings.append(f"github_repos_failed: {reason}")
            return True

        repos = self._safe_json(resp)
        if not isinstance(repos, list):
            logger.warning("GitHub repos response for '%s' was not a JSON array — using profile data only", username)
            warnings.append("github_repos_failed: bad_json")
            return True

        self._map_skills(repos, profile)
        return False

    # --- Field mapping -------------------------------------------------------
    def _map_profile(self, data: dict[str, Any], profile: dict[str, Any], warnings: list[str]) -> None:
        """Map GitHub profile fields onto canonical paths with provenance."""
        prov: list[dict[str, Any]] = profile["provenance"]

        def record(field: str, raw_value: Any, confidence: float) -> None:
            prov.append(
                {
                    "field": field,
                    "source": self.source_id,
                    "method": "github_api",
                    "raw_value": raw_value,
                    "confidence": confidence,
                }
            )

        name = data.get("name")
        if isinstance(name, str) and name.strip():
            profile["full_name"] = name.strip()
            record("full_name", name, CONF_FULL_NAME)

        bio = data.get("bio")
        if isinstance(bio, str) and bio.strip():
            profile["headline"] = bio.strip()
            record("headline", bio, CONF_HEADLINE)

        html_url = data.get("html_url")
        if isinstance(html_url, str) and html_url.strip():
            profile["links"]["github"] = html_url.strip()
            record("links.github", html_url, CONF_GITHUB_LINK)

        blog = data.get("blog")
        if isinstance(blog, str) and blog.strip() and self._looks_like_url(blog):
            profile["links"]["portfolio"] = blog.strip()
            record("links.portfolio", blog, CONF_PORTFOLIO)

        email = data.get("email")
        if isinstance(email, str) and email.strip():
            idx = len(profile["emails"])
            profile["emails"].append(email.strip())
            record(f"emails[{idx}]", email, CONF_EMAIL)

        self._map_location(data.get("location"), profile, warnings, record)

    def _map_location(
        self,
        raw_location: Any,
        profile: dict[str, Any],
        warnings: list[str],
        record: Callable[[str, Any, float], None],
    ) -> None:
        """Parse free-text GitHub location best-effort; null + warn on failure."""
        if not isinstance(raw_location, str) or not raw_location.strip():
            return

        raw = raw_location.strip()
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        # "City, Region, Country" -> city + region; "City, Country" -> city; a
        # lone token is treated as a country candidate (the last part).
        city: Optional[str] = None
        region: Optional[str] = None
        if len(parts) >= 3:
            city, region = parts[0], parts[1]
        elif len(parts) == 2:
            city = parts[0]
        country_raw = parts[-1] if parts else raw

        country_iso = self._lookup_country(country_raw)
        if country_iso is None:
            # Best effort: keep location null rather than guessing, and warn so
            # the failure is auditable. Never crash on unparseable free text.
            logger.info("GitHub location '%s' could not be normalized to a country", raw)
            warnings.append(f"country_normalization_failed: {country_raw}")
            return

        profile["location"]["city"] = city
        profile["location"]["region"] = region
        profile["location"]["country"] = country_iso
        record("location.country", country_raw, CONF_LOCATION)
        if city:
            record("location.city", city, CONF_LOCATION)
        if region:
            record("location.region", region, CONF_LOCATION)

    def _map_skills(self, repos: list[Any], profile: dict[str, Any]) -> None:
        """Aggregate repo languages into inferred skills (additive-only later)."""
        prov: list[dict[str, Any]] = profile["provenance"]

        counts: dict[str, int] = {}
        for repo in repos:
            if not isinstance(repo, dict):
                continue
            lang = repo.get("language")
            if isinstance(lang, str) and lang.strip():
                name = lang.strip()
                counts[name] = counts.get(name, 0) + 1
        if not counts:
            return

        # Most-used language first; name as a deterministic tie-break. Top 8.
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
        for name, count in ranked[:8]:
            confidence = self._skill_confidence(count)
            profile["skills"].append(
                {"name": name, "confidence": confidence, "sources": [INFERRED_SKILL_SOURCE]}
            )
            prov.append(
                {
                    "field": f"skills.{name}",
                    "source": self.source_id,
                    "method": "github_repo_inference",
                    "raw_value": {"language": name, "repo_count": count},
                    "confidence": confidence,
                }
            )

    @staticmethod
    def _skill_confidence(repo_count: int) -> float:
        """Scale confidence by how many repos use a language."""
        if repo_count >= 5:
            return 0.70
        if repo_count >= 2:
            return 0.55
        return 0.40

    @staticmethod
    def _looks_like_url(value: str) -> bool:
        """Loose URL check for the blog field (scheme optional, no whitespace)."""
        v = value.strip()
        if not v or " " in v:
            return False
        return v.startswith("http://") or v.startswith("https://") or "." in v

    @staticmethod
    def _lookup_country(value: str) -> Optional[str]:
        """Resolve a country name/code to ISO-3166 alpha-2, or None."""
        s = (value or "").strip()
        if not s:
            return None
        try:
            import pycountry
        except ImportError:
            return s if len(s) == 2 else None
        try:
            return pycountry.countries.lookup(s).alpha_2
        except LookupError:
            return None


if __name__ == "__main__":
    import sys
    from pprint import pprint

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    path = sys.argv[1] if len(sys.argv) > 1 else "input/c1/github.txt"
    pprint(GitHubExtractor().extract(path), sort_dicts=False)
