from __future__ import annotations

from typing import Any, Iterable, Optional

#: Scalar-field priority: which source wins when values conflict.
SOURCE_PRIORITY: dict[str, int] = {
    "resume": 3,
    "ats_json": 2,
    "recruiter_notes": 1,
}

#: Base trust for a value asserted by exactly one source.
SOURCE_BASE_CONFIDENCE: dict[str, float] = {
    "resume": 0.85,
    "ats_json": 0.80,
    "recruiter_notes": 0.65,
}

#: Confidence when 2+ distinct sources agree on a value.
CONFIRMED_CONFIDENCE = 1.0

#: Fallback for a value from an unrecognized source.
UNKNOWN_SOURCE_CONFIDENCE = 0.5

#: Weights for the overall-confidence average. Keys are canonical base fields.
FIELD_WEIGHTS: dict[str, float] = {
    "full_name": 0.1,
    "emails": 0.2,
    "phones": 0.1,
    "skills": 0.2,
    "experience": 0.2,
    "education": 0.2,
}


def source_rank(source: Optional[str]) -> int:
    """Priority rank of a source (higher wins). Unknown sources rank 0."""
    return SOURCE_PRIORITY.get(source or "", 0)


def confirmed_confidence(sources: Iterable[str]) -> float:
    """Confidence for a value given the sources that asserted it.

    2+ distinct sources -> CONFIRMED_CONFIDENCE; exactly one -> that source's
    base trust; none -> 0.0.
    """
    uniq = {s for s in sources if s}
    if len(uniq) >= 2:
        return CONFIRMED_CONFIDENCE
    if len(uniq) == 1:
        return SOURCE_BASE_CONFIDENCE.get(next(iter(uniq)), UNKNOWN_SOURCE_CONFIDENCE)
    return 0.0


def _base_field(field: str) -> Optional[str]:
    """Reduce a provenance field path to its weighted base field, or None.

    "emails[0]" -> "emails", "skills.Python" -> "skills", "full_name" ->
    "full_name". Paths not in FIELD_WEIGHTS (candidate_id, location.*, ...)
    return None so they don't affect the overall score.
    """
    for sep in ("[", "."):
        idx = field.find(sep)
        if idx != -1:
            field = field[:idx]
            break
    return field if field in FIELD_WEIGHTS else None


def compute_overall(profile: dict[str, Any]) -> float:
    """Weighted average of per-field confidences, read from merge provenance.

    Each provenance entry contributes the confidence implied by its
    `contributors` (the sources backing that value). Confidences are averaged
    within a base field, then combined using FIELD_WEIGHTS. Weights are
    renormalized over the fields actually present, so an absent optional field
    (e.g. no education) neither inflates nor unfairly tanks the score.
    """
    groups: dict[str, list[float]] = {}
    for entry in profile.get("provenance", []):
        base = _base_field(entry.get("field", ""))
        if base is None:
            continue
        contributors = entry.get("contributors")
        if "confidence" in entry:
            groups.setdefault(base, []).append(entry["confidence"])
        elif contributors:
            groups.setdefault(base, []).append(confirmed_confidence(contributors))
        else:
            src = entry.get("source")
            contributors = [src] if src and src != "derived" else []
            if contributors:
                groups.setdefault(base, []).append(confirmed_confidence(contributors))

    if not groups:
        return 0.0

    total_weight = 0.0
    acc = 0.0
    for base, confs in groups.items():
        weight = FIELD_WEIGHTS[base]
        mean = sum(confs) / len(confs)
        acc += weight * mean
        total_weight += weight

    return round(acc / total_weight, 4) if total_weight else 0.0
