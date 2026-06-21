from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

from ..source_result import SourceResult
from .base_extractor import BaseExtractor, empty_profile

logger = logging.getLogger(__name__)

#: Lightweight, low-cost model — sufficient for field extraction from a resume.
LLM_MODEL = "gemini-2.0-flash"

#: Minimum characters of extracted text before we bother calling the LLM.
MIN_TEXT_CHARS = 50

#: Fixed confidence for every value the LLM extracts. The merge/confidence stage
#: can later boost or discount this based on cross-source agreement.
LLM_CONFIDENCE = 0.85

_PROMPT = """\
You are a precise resume parser. Extract candidate information from the resume \
text below and return ONLY a single JSON object — no prose, no markdown fences.

Rules:
- Use exactly these keys: full_name, emails, phones, location, links, headline, \
years_experience, skills, experience, education.
- emails and phones are arrays of strings (verbatim from the text).
- phones: keep the digits/formatting as written; do not reformat.
- location is an object: {{"city": str|null, "region": str|null, "country": str|null}}.
- links is an object: {{"linkedin": str|null, "github": str|null, "portfolio": \
str|null, "other": [str]}}. Capture profile URLs even when written without a \
scheme (e.g. "linkedin.com/in/jane", "github.com/jane"); keep them verbatim. \
Put any other personal/professional URL in "other".
- headline: the candidate's current title/tagline, or null.
- years_experience: a number if stated or clearly inferable, else null.
- skills: an array of skill-name strings. Take skills ONLY from the resume's \
dedicated skills section (e.g. "Technical Skills", "Skills", "Core \
Competencies"). Do NOT harvest skill-like words from project descriptions, \
research summaries, experience bullets, or parenthetical tags — even if they \
name a tool or technique. If there is no skills section, return an empty array.
- experience: array of {{"company", "title", "start", "end", "summary"}}. \
Dates as "YYYY-MM" (or null). Use null for "end" if the role is current.
- education: array of {{"institution", "degree", "field", "end_year"}}. \
end_year is an integer or null.
- NEVER invent values. If something is absent, use null (or an empty array).

Resume text:
\"\"\"
{text}
\"\"\"
"""


class ResumeExtractor(BaseExtractor):
    source_id = "resume"

    def _build_prompt(self, text: str) -> str:
        """Prompt for the LLM. Subclasses override to retune for their source."""
        return _PROMPT.format(text=text)

    # --- Text loading --------------------------------------------------------
    def _read_text(self, source_path: str) -> str:
        """Return raw text from a PDF (pdfplumber) or .txt file. '' on failure."""
        if source_path.lower().endswith(".pdf"):
            try:
                import pdfplumber  # local import: only needed for PDFs
            except ImportError:
                logger.warning("pdfplumber not installed — cannot read PDF %s", source_path)
                return ""
            try:
                with pdfplumber.open(source_path) as pdf:
                    pages = [page.extract_text() or "" for page in pdf.pages]
                return "\n".join(pages)
            except Exception as exc:  # pdfplumber raises a variety of errors
                logger.warning("Failed to read PDF %s: %s", source_path, exc)
                return ""

        try:
            with open(source_path, "r", encoding="utf-8") as f:
                return f.read()
        except (FileNotFoundError, OSError) as exc:
            logger.warning("Could not read resume %s: %s", source_path, exc)
            return ""

    @staticmethod
    def _classify_url(url: str) -> Optional[str]:
        """Map a URL to a links key (linkedin/github/portfolio/other)."""
        u = url.lower()
        if u.startswith("mailto:") or u.startswith("tel:"):
            return None
        if "linkedin.com" in u:
            return "linkedin"
        if "github.com" in u:
            return "github"
        return "other"

    def _read_pdf_links(self, source_path: str) -> dict[str, Any]:
        """Harvest hyperlink URLs embedded in a PDF's annotations.

        Resume PDFs often render contact icons as glyphs that mangle the visible
        text (e.g. an icon shows up as ``(cid:239)``), so the LinkedIn/GitHub URL
        only survives reliably as a hyperlink annotation. This returns a links
        dict so we can backfill anything the LLM missed. '' / empty on failure.
        """
        links: dict[str, Any] = {"linkedin": None, "github": None, "portfolio": None, "other": []}
        if not source_path.lower().endswith(".pdf"):
            return links
        try:
            import pdfplumber
        except ImportError:
            return links
        try:
            with pdfplumber.open(source_path) as pdf:
                for page in pdf.pages:
                    for h in page.hyperlinks or []:
                        uri = h.get("uri")
                        if not isinstance(uri, str) or not uri.strip():
                            continue
                        key = self._classify_url(uri.strip())
                        if key is None:
                            continue
                        if key == "other":
                            if uri.strip() not in links["other"]:
                                links["other"].append(uri.strip())
                        elif links[key] is None:
                            links[key] = uri.strip()
        except Exception as exc:
            logger.warning("Failed to read PDF hyperlinks from %s: %s", source_path, exc)
        return links

    # --- LLM call ------------------------------------------------------------
    @staticmethod
    def _gemini_api_key() -> Optional[str]:
        return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

    def _request_llm(self, text: str) -> str:
        """Call Gemini and return the raw response text.

        Raises on any failure (missing key, missing package, network/timeout/API
        error). Callers that want graceful degradation catch the exception; this
        method deliberately does *not* swallow it so the failure reason survives.
        """
        api_key = self._gemini_api_key()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set")

        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError("google-genai package not installed") from exc

        model = os.environ.get("GEMINI_MODEL", LLM_MODEL)
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=model,
            contents=self._build_prompt(text),
            config={
                "temperature": 0,
                "response_mime_type": "application/json",
            },
        )
        return resp.text or ""

    def _call_llm(self, text: str) -> Optional[dict[str, Any]]:
        """Send text to Gemini and return the parsed JSON dict, or None."""
        try:
            content = self._request_llm(text)
        except Exception as exc:
            logger.warning("LLM call failed: %s — returning no LLM data", exc)
            return None
        return self._parse_json(content)

    @staticmethod
    def _parse_json(content: str) -> Optional[dict[str, Any]]:
        """Parse LLM output defensively: strip markdown fences, then json.loads."""
        text = content.strip()
        if text.startswith("```"):
            # Drop the opening fence line (``` or ```json) and trailing fence.
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            logger.warning("Could not parse LLM JSON response: %s", exc)
            return None
        if not isinstance(data, dict):
            logger.warning("LLM JSON response was not an object (got %s)", type(data).__name__)
            return None
        return data

    #: Fields the LLM is asked to return; absence => incomplete response.
    EXPECTED_FIELDS = (
        "full_name",
        "emails",
        "phones",
        "location",
        "links",
        "headline",
        "years_experience",
        "skills",
        "experience",
        "education",
    )

    # --- Robust entry point ---------------------------------------------------
    def safe_extract(self, source_path: str) -> SourceResult:
        """Extract into a SourceResult, never raising and classifying failures.

        Skips on a missing file, on text too short to be a real resume (scanned
        PDFs), and on LLM call failures. Degrades to "partial" when the LLM
        returns unparseable JSON (empty data) or a JSON object missing expected
        fields (filled with None).
        """
        if not os.path.exists(source_path):
            logger.warning("Resume source not found: %s — skipping source", source_path)
            return SourceResult.skipped(self.source_id, f"file_not_found: {source_path}")

        text = self._read_text(source_path)
        if len(text.strip()) < MIN_TEXT_CHARS:
            logger.warning(
                "Resume text from %s is empty or too short (<%d chars) — skipping source",
                source_path,
                MIN_TEXT_CHARS,
            )
            return SourceResult.skipped(self.source_id, "no_extractable_text: likely scanned PDF")

        try:
            content = self._request_llm(text)
        except Exception as exc:
            logger.warning("LLM call failed for %s: %s — skipping source", source_path, exc)
            return SourceResult.skipped(self.source_id, f"llm_call_failed: {exc}")

        data = self._parse_json(content)
        if data is None:
            logger.warning("LLM returned unparseable JSON for %s — partial result", source_path)
            return SourceResult.partial(self.source_id, {}, ["llm_returned_malformed_json"])

        warnings: list[str] = []
        missing = [k for k in self.EXPECTED_FIELDS if k not in data]
        if missing:
            logger.warning("LLM response missing fields %s for %s — filling with None", missing, source_path)
            for k in missing:
                data[k] = None
            warnings.append("llm_response_incomplete")

        profile = self._map_to_profile(data)
        self._backfill_links_from_pdf(profile, source_path)
        return (
            SourceResult.partial(self.source_id, profile, warnings)
            if warnings
            else SourceResult.ok(self.source_id, profile)
        )

    def _backfill_links_from_pdf(self, profile: dict[str, Any], source_path: str) -> None:
        """Fill in any link the LLM missed using the PDF's hyperlink annotations.

        Only fills empty slots — values the LLM already extracted win. Each
        backfilled value gets its own provenance entry (method="pdf_hyperlink").
        """
        harvested = self._read_pdf_links(source_path)
        prov: list[dict[str, Any]] = profile["provenance"]
        for k in ("linkedin", "github", "portfolio"):
            if not profile["links"].get(k) and harvested.get(k):
                profile["links"][k] = harvested[k]
                prov.append(
                    {
                        "field": f"links.{k}",
                        "source": self.source_id,
                        "method": "pdf_hyperlink",
                        "raw_value": harvested[k],
                        "confidence": LLM_CONFIDENCE,
                    }
                )
        existing_other = set(profile["links"].get("other") or [])
        for url in harvested.get("other") or []:
            if url not in existing_other:
                profile["links"]["other"].append(url)
                existing_other.add(url)
                prov.append(
                    {
                        "field": "links.other",
                        "source": self.source_id,
                        "method": "pdf_hyperlink",
                        "raw_value": url,
                        "confidence": LLM_CONFIDENCE,
                    }
                )

    # --- Mapping LLM output -> canonical shape -------------------------------
    def extract(self, source_path: str) -> dict[str, Any]:
        """Backwards-compatible dict API — delegates to ``safe_extract``."""
        return self.safe_extract(source_path).data

    def _map_to_profile(self, data: dict[str, Any]) -> dict[str, Any]:
        """Map a parsed LLM JSON object onto the canonical profile shape."""
        profile = empty_profile()
        prov: list[dict[str, Any]] = profile["provenance"]

        def record(field: str, raw_value: Any) -> None:
            prov.append(
                {
                    "field": field,
                    "source": self.source_id,
                    "method": "llm_extraction",
                    "raw_value": raw_value,
                    "confidence": LLM_CONFIDENCE,
                }
            )

        # Scalars
        if isinstance(data.get("full_name"), str) and data["full_name"].strip():
            profile["full_name"] = data["full_name"].strip()
            record("full_name", data["full_name"])

        if isinstance(data.get("headline"), str) and data["headline"].strip():
            profile["headline"] = data["headline"].strip()
            record("headline", data["headline"])

        if isinstance(data.get("years_experience"), (int, float)):
            profile["years_experience"] = data["years_experience"]
            record("years_experience", data["years_experience"])

        # Emails / phones
        for key in ("emails", "phones"):
            values = data.get(key)
            if isinstance(values, list):
                for v in values:
                    if isinstance(v, str) and v.strip():
                        idx = len(profile[key])
                        profile[key].append(v.strip())
                        record(f"{key}[{idx}]", v)

        # Location
        loc = data.get("location")
        if isinstance(loc, dict):
            for k in ("city", "region", "country"):
                v = loc.get(k)
                if isinstance(v, str) and v.strip():
                    profile["location"][k] = v.strip()
                    record(f"location.{k}", v)

        # Links
        links = data.get("links")
        if isinstance(links, dict):
            for k in ("linkedin", "github", "portfolio"):
                v = links.get(k)
                if isinstance(v, str) and v.strip():
                    profile["links"][k] = v.strip()
                    record(f"links.{k}", v)
            other = links.get("other")
            if isinstance(other, list):
                for v in other:
                    if isinstance(v, str) and v.strip():
                        profile["links"]["other"].append(v.strip())
                        record("links.other", v)

        # Skills (list of strings -> canonical skill dicts)
        skills = data.get("skills")
        if isinstance(skills, list):
            for s in skills:
                if isinstance(s, str) and s.strip():
                    name = s.strip()
                    profile["skills"].append(
                        {"name": name, "confidence": LLM_CONFIDENCE, "sources": [self.source_id]}
                    )
                    record(f"skills.{name}", s)

        # Experience
        exp = data.get("experience")
        if isinstance(exp, list):
            for i, item in enumerate(exp):
                if not isinstance(item, dict):
                    continue
                profile["experience"].append(
                    {
                        "company": item.get("company"),
                        "title": item.get("title"),
                        "start": item.get("start"),
                        "end": item.get("end"),
                        "summary": item.get("summary"),
                    }
                )
                record(f"experience[{i}]", item)

        # Education
        edu = data.get("education")
        if isinstance(edu, list):
            for i, item in enumerate(edu):
                if not isinstance(item, dict):
                    continue
                end_year = item.get("end_year")
                profile["education"].append(
                    {
                        "institution": item.get("institution"),
                        "degree": item.get("degree"),
                        "field": item.get("field"),
                        "end_year": end_year if isinstance(end_year, int) else None,
                    }
                )
                record(f"education[{i}]", item)

        return profile


if __name__ == "__main__":
    import sys
    from pprint import pprint

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_inputs/resume.txt"
    pprint(ResumeExtractor().extract(path), sort_dicts=False)
