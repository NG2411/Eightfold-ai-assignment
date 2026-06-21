from __future__ import annotations

import re
from typing import Any, Optional

from schema.canonical import CandidateProfile

from .canonicalize_skills import canonicalize_skill
from .normalize import normalize_phone


class ProjectionError(Exception):
    """Raised when projection/validation against the requested config fails."""


# --- Canonical-path resolution ----------------------------------------------


def resolve_path(data: Any, path: str) -> Any:
    """Resolve a canonical path against `data`.

    Supports dotted keys, indexing, and a `[]` wildcard that maps over a list:
        "full_name"        -> data["full_name"]
        "emails[0]"        -> data["emails"][0]
        "location.city"    -> data["location"]["city"]
        "skills[].name"    -> [s["name"] for s in data["skills"]]
    Returns None on any missing segment.
    """
    cur = data
    for seg in path.split("."):
        m = re.fullmatch(r"(\w+)(\[(\d*)\])?", seg)
        if not m:
            return None
        key, has_idx, idx = m.group(1), m.group(2), m.group(3)

        if isinstance(cur, list):
            cur = [(x.get(key) if isinstance(x, dict) else None) for x in cur]
        elif isinstance(cur, dict):
            cur = cur.get(key)
        else:
            return None

        if has_idx:
            if idx == "":  # wildcard: keep the list, next segment maps over it
                if cur is None:
                    cur = []
            else:
                i = int(idx)
                cur = cur[i] if isinstance(cur, list) and 0 <= i < len(cur) else None
    return cur


def _set_path(out: dict[str, Any], path: str, value: Any) -> None:
    """Set a (possibly dotted) output path."""
    parts = path.split(".")
    cur = out
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def _canonical_skill(value: str) -> str:
    """Canonicalize one skill-name string, falling back to the raw value."""
    return canonicalize_skill(value)["canonical"] or value


def _apply_normalize(value: Any, kind: str) -> Any:
    if value is None:
        return None
    if kind == "E164":
        return [normalize_phone(v) for v in value] if isinstance(value, list) else normalize_phone(value)
    if kind == "canonical":
        if isinstance(value, list):
            return [_canonical_skill(v) if isinstance(v, str) else v for v in value]
        return _canonical_skill(value) if isinstance(value, str) else value
    return value


def _is_missing(value: Any) -> bool:
    return value is None or value == "" or value == []


# --- Validation --------------------------------------------------------------


def validate_canonical(merged: dict[str, Any]) -> dict[str, Any]:
    """Validate the internal record against CandidateProfile; return a clean dict.

    Trims merge-only provenance keys (value/contributors/losers) down to the
    canonical {field, source, method, confidence} shape before validating.
    """
    clean = dict(merged)
    clean["provenance"] = [
        {
            "field": p.get("field"),
            "source": p.get("source"),
            "method": p.get("method"),
            "confidence": p.get("confidence", 0.0),
            # Preserve failure metadata when present so skipped sources and failed
            # normalizations stay traceable in the validated record.
            "status": p.get("status"),
            "reason": p.get("reason"),
            "raw_value": p.get("raw_value"),
        }
        for p in merged.get("provenance", [])
    ]
    return CandidateProfile(**clean).model_dump()


_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "object": lambda v: isinstance(v, dict),
    "string[]": lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v),
    "object[]": lambda v: isinstance(v, list) and all(isinstance(x, dict) for x in v),
}


def validate_projection(out: dict[str, Any], config: dict[str, Any]) -> None:
    """Validate projected output against the requested config schema."""
    for spec in config.get("fields", []):
        path = spec["path"]
        present = resolve_path(out, path)
        if spec.get("required") and _is_missing(present):
            raise ProjectionError(f"required field '{path}' is missing from output")
        declared = spec.get("type")
        if declared in _TYPE_CHECKS and present is not None and not _TYPE_CHECKS[declared](present):
            raise ProjectionError(
                f"field '{path}' failed type check: expected {declared}, got {type(present).__name__}"
            )


# --- Projection --------------------------------------------------------------


def _strip_confidence(value: Any) -> Any:
    """Recursively drop 'confidence' keys (used when include_confidence is off)."""
    if isinstance(value, list):
        return [_strip_confidence(v) for v in value]
    if isinstance(value, dict):
        return {k: _strip_confidence(v) for k, v in value.items() if k != "confidence"}
    return value


def build_field_confidence(canonical: dict[str, Any], config: dict[str, Any]) -> dict[str, float]:
    """Map canonical and projected field paths to per-value confidence scores."""
    fc: dict[str, float] = {}
    for entry in canonical.get("provenance", []):
        field = entry.get("field")
        conf = entry.get("confidence")
        if field and conf is not None:
            fc[field] = conf

    for spec in config.get("fields", []):
        out_path = spec["path"]
        src_path = spec.get("from", out_path)
        if src_path in fc:
            fc[out_path] = fc[src_path]
        if "[]" in src_path and out_path != src_path:
            values = resolve_path(canonical, src_path) or []
            if isinstance(values, list):
                for i, value in enumerate(values):
                    if not isinstance(value, str):
                        continue
                    for prov_field, conf in list(fc.items()):
                        if not prov_field.startswith("skills."):
                            continue
                        skill_name = prov_field.split(".", 1)[1]
                        if skill_name.casefold() == value.casefold():
                            fc[f"{out_path}[{i}]"] = conf
                            break
    return fc


def project(canonical: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Project the canonical record into the config's requested shape."""
    out: dict[str, Any] = {}
    on_missing = config.get("on_missing", "null")

    for spec in config.get("fields", []):
        path = spec["path"]
        src_path = spec.get("from", path)
        value = resolve_path(canonical, src_path)

        if spec.get("normalize"):
            value = _apply_normalize(value, spec["normalize"])

        if _is_missing(value):
            if spec.get("required"):
                raise ProjectionError(f"required field '{path}' missing (from '{src_path}')")
            if on_missing == "error":
                raise ProjectionError(f"missing value for '{path}' (from '{src_path}')")
            if on_missing == "omit":
                continue
            value = None  # on_missing == "null"

        _set_path(out, path, value)

    include_confidence = config.get("include_confidence", False)
    if not include_confidence:
        out = _strip_confidence(out)
    else:
        out["overall_confidence"] = canonical.get("overall_confidence")
        out["field_confidence"] = build_field_confidence(canonical, config)

    if config.get("include_provenance", False):
        out["provenance"] = canonical.get("provenance", [])

    return out
