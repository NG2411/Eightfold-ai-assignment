from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from rapidfuzz import fuzz, process

_ALIASES_PATH = Path(__file__).resolve().parent.parent / "data" / "skills_aliases.json"
_FUZZY_THRESHOLD = 85

FUZZY_EXCLUSIONS: list[tuple[str, str]] = [
    ("Java", "JavaScript"),
    ("C", "C++"),
    ("C", "C#"),
    ("C++", "C#"),
    ("R", "React"),
    ("Go", "Google Cloud"),
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _load_aliases(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _build_inverted_index(aliases: dict[str, list[str]]) -> dict[str, str]:
    index: dict[str, str] = {}
    for canonical, alias_list in aliases.items():
        index[_normalize(canonical)] = canonical
        for alias in alias_list:
            index[_normalize(alias)] = canonical
    return index


def _is_fuzzy_excluded(raw: str, canonical: str) -> bool:
    left, right = raw.strip(), canonical
    for a, b in FUZZY_EXCLUSIONS:
        if (left == a and right == b) or (left == b and right == a):
            return True
        if left.lower() == a.lower() and right.lower() == b.lower():
            return True
    return False


def _invalid_result(raw: Any) -> dict[str, Any]:
    return {"canonical": None, "raw": raw, "confidence": 0.0, "method": "invalid_input"}


def _layer1_alias_lookup(normalized: str) -> Optional[str]:
    return _INVERTED_INDEX.get(normalized)


def _layer2_fuzzy_match(normalized: str, raw: str) -> Optional[dict[str, Any]]:
    if not normalized:
        return None
    matches = process.extract(
        normalized,
        _FUZZY_CHOICES,
        scorer=fuzz.ratio,
        score_cutoff=_FUZZY_THRESHOLD,
        limit=len(_FUZZY_CHOICES),
    )
    for choice, score, _ in matches:
        canonical = _NORM_TO_CANONICAL[choice]
        if _is_fuzzy_excluded(raw, canonical):
            continue
        return {
            "canonical": canonical,
            "raw": raw,
            "confidence": round((score / 100) * 0.85, 3),
            "method": "fuzzy_match",
        }
    return None


def _layer3_unverified(raw: str) -> dict[str, Any]:
    return {
        "canonical": raw.strip().title(),
        "raw": raw,
        "confidence": 0.5,
        "method": "unverified",
    }


def canonicalize_skill(raw: Any) -> dict[str, Any]:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return _invalid_result(raw)
    if not isinstance(raw, str):
        raw = str(raw)
    normalized = _normalize(raw)
    canonical = _layer1_alias_lookup(normalized)
    if canonical is not None:
        return {"canonical": canonical, "raw": raw, "confidence": 1.0, "method": "alias_match"}
    fuzzy = _layer2_fuzzy_match(normalized, raw)
    if fuzzy is not None:
        return fuzzy
    return _layer3_unverified(raw)


def _pick_best(entries: list[dict[str, Any]]) -> dict[str, Any]:
    best = max(entries, key=lambda e: (e["confidence"], fuzz.ratio(e["raw"], e["canonical"])))
    return {
        "canonical": best["canonical"],
        "confidence": best["confidence"],
        "method": best["method"],
        "aliases_seen": sorted({e["raw"] for e in entries}, key=str.casefold),
    }


def canonicalize_skills_list(raw_skills: list[str]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for raw in raw_skills:
        result = canonicalize_skill(raw)
        key = result["canonical"] if result["canonical"] is not None else ""
        groups.setdefault(key, []).append(result)
    merged = [_pick_best(entries) for entries in groups.values()]
    return sorted(merged, key=lambda item: (item["canonical"] or "").casefold())


_ALIASES = _load_aliases(_ALIASES_PATH)
_INVERTED_INDEX = _build_inverted_index(_ALIASES)
_NORM_TO_CANONICAL = {_normalize(name): name for name in _ALIASES}
_FUZZY_CHOICES = list(_NORM_TO_CANONICAL.keys())
