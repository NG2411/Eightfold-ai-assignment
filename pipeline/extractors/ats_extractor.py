from __future__ import annotations

import json
import logging
import os
from typing import Any

from ..field_inference import infer_mapping
from ..source_result import SourceResult
from .base_extractor import BaseExtractor, empty_profile

logger = logging.getLogger(__name__)

_INFERENCE_METHOD = "field_inference"


class ATSExtractor(BaseExtractor):
    source_id = "ats_json"

    # --- Robust entry point ---------------------------------------------------
    def safe_extract(self, source_path: str) -> SourceResult:
        """Extract into a SourceResult, never raising and classifying failures.

        Diagnoses fatal conditions up front (missing file, malformed JSON, empty
        blob) and returns a "skipped" result for each. Otherwise it runs the
        per-field mapping — which skips and warns on any individual field that
        fails rather than aborting — and reports "partial" when nothing mapped.
        """
        profile = empty_profile()

        if not os.path.exists(source_path):
            logger.warning("ATS source not found: %s — skipping source", source_path)
            return SourceResult.skipped(self.source_id, f"file_not_found: {source_path}")

        try:
            with open(source_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except json.JSONDecodeError as exc:
            logger.warning("ATS source is not valid JSON (%s): %s — skipping source", source_path, exc)
            return SourceResult.skipped(self.source_id, "malformed_json")
        except OSError as exc:
            logger.warning("Could not read ATS source %s: %s — skipping source", source_path, exc)
            return SourceResult.skipped(self.source_id, f"file_not_found: {source_path}")

        if not isinstance(raw, dict):
            logger.warning("ATS source %s is not a JSON object (got %s) — skipping source", source_path, type(raw).__name__)
            return SourceResult.skipped(self.source_id, "malformed_json")

        if not raw:
            logger.warning("ATS source %s is an empty object — skipping source", source_path)
            return SourceResult.skipped(self.source_id, "empty_blob")

        warnings: list[str] = []
        self._map_blob(raw, profile, warnings)

        if not profile["provenance"]:
            warnings.append("no_fields_mapped")
            return SourceResult.partial(self.source_id, profile, warnings)

        status_partial = bool(warnings)
        return (
            SourceResult.partial(self.source_id, profile, warnings)
            if status_partial
            else SourceResult.ok(self.source_id, profile)
        )

    def extract(self, source_path: str) -> dict[str, Any]:
        """Backwards-compatible dict API — delegates to ``safe_extract``."""
        return self.safe_extract(source_path).data

    # --- Field mapping --------------------------------------------------------
    @staticmethod
    def _is_empty(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, str) and not value.strip():
            return True
        if isinstance(value, (list, dict)) and not value:
            return True
        return False

    def _map_blob(self, raw: dict[str, Any], profile: dict[str, Any], warnings: list[str]) -> None:
        """Map ATS field names onto the canonical profile via field inference."""
        try:
            mapping = infer_mapping(raw, self.source_id)
        except Exception as exc:
            logger.warning("ATS field inference failed: %s", exc)
            warnings.append("field_inference_failed")
            return

        for source_field, value in raw.items():
            if self._is_empty(value):
                continue
            field_map = mapping.get(source_field)
            if not field_map:
                continue
            if field_map.get("status") != "auto" or not field_map.get("canonical_field"):
                warnings.append(f"unresolved_field: {source_field}")
                continue
            try:
                self._apply_inferred(profile, field_map["canonical_field"], value, source_field)
            except Exception as exc:
                logger.warning("ATS field '%s' failed: %s — skipping field", source_field, exc)
                warnings.append(f"field_extraction_failed: {source_field}")

    def _apply_inferred(
        self,
        profile: dict[str, Any],
        canonical_field: str,
        value: Any,
        source_field: str,
    ) -> None:
        prov: list[dict[str, Any]] = profile["provenance"]

        if canonical_field == "candidate_id":
            profile["candidate_id"] = str(value)
            prov.append(self.provenance_entry("candidate_id", _INFERENCE_METHOD, value))
            return

        if canonical_field == "full_name":
            profile["full_name"] = value
            prov.append(self.provenance_entry("full_name", _INFERENCE_METHOD, value))
            return

        if canonical_field == "headline":
            profile["headline"] = value
            prov.append(self.provenance_entry("headline", _INFERENCE_METHOD, value))
            return

        if canonical_field == "years_experience":
            profile["years_experience"] = self._coerce_years(value)
            prov.append(self.provenance_entry("years_experience", _INFERENCE_METHOD, value))
            return

        if canonical_field == "emails":
            self._append_strings(profile, "emails", value, prov, "emails")
            return

        if canonical_field == "phones":
            self._append_strings(profile, "phones", value, prov, "phones")
            return

        if canonical_field.startswith("location."):
            key = canonical_field.split(".", 1)[1]
            profile["location"][key] = value
            prov.append(self.provenance_entry(f"location.{key}", _INFERENCE_METHOD, value))
            return

        if canonical_field.startswith("links."):
            key = canonical_field.split(".", 1)[1]
            profile["links"][key] = value
            prov.append(self.provenance_entry(f"links.{key}", _INFERENCE_METHOD, value))
            return

        if canonical_field == "skills":
            items = value if isinstance(value, list) else [value]
            for skill in items:
                if not isinstance(skill, str) or not skill.strip():
                    continue
                name = skill.strip()
                profile["skills"].append(
                    {"name": name, "confidence": None, "sources": [self.source_id]}
                )
                prov.append(self.provenance_entry(f"skills.{name}", _INFERENCE_METHOD, skill))
            return

        if canonical_field.startswith("experience."):
            key = canonical_field.split(".", 1)[1]
            entry = self._ensure_list_entry(profile, "experience", {
                "company": None, "title": None, "start": None, "end": None, "summary": None,
            })
            entry[key] = value
            prov.append(self.provenance_entry(f"experience[0].{key}", _INFERENCE_METHOD, value))
            return

        if canonical_field.startswith("education."):
            key = canonical_field.split(".", 1)[1]
            entry = self._ensure_list_entry(profile, "education", {
                "institution": None, "degree": None, "field": None, "end_year": None,
            })
            entry[key] = value
            prov.append(self.provenance_entry(f"education[0].{key}", _INFERENCE_METHOD, value))
            return

        raise ValueError(f"unsupported canonical field: {canonical_field} (from {source_field})")

    @staticmethod
    def _coerce_years(value: Any) -> Any:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        if isinstance(value, str) and value.strip().isdigit():
            return int(value.strip())
        return value

    @staticmethod
    def _ensure_list_entry(profile: dict[str, Any], key: str, template: dict[str, Any]) -> dict[str, Any]:
        items: list[dict[str, Any]] = profile[key]
        if not items:
            items.append(dict(template))
        return items[0]

    def _append_strings(
        self,
        profile: dict[str, Any],
        key: str,
        value: Any,
        prov: list[dict[str, Any]],
        prov_prefix: str,
    ) -> None:
        items = value if isinstance(value, list) else [value]
        for item in items:
            if not isinstance(item, str) or not item.strip():
                continue
            idx = len(profile[key])
            profile[key].append(item.strip())
            prov.append(self.provenance_entry(f"{prov_prefix}[{idx}]", _INFERENCE_METHOD, item))


if __name__ == "__main__":
    import sys
    from pprint import pprint

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_inputs/candidate_ats.json"
    pprint(ATSExtractor().extract(path), sort_dicts=False)
