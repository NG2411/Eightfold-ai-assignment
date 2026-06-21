from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Canonical target fields and their cardinality.
# --------------------------------------------------------------------------- #

SCALAR = "scalar"  # field holds a single value
LIST = "list"      # field holds an array of values
BOTH = "both"      # field is canonically a list but commonly arrives as a scalar

# Ordered so that ties break deterministically toward the earlier entry.
CARDINALITY: Dict[str, str] = {
    "candidate_id": SCALAR,
    "full_name": SCALAR,
    "emails": BOTH,
    "phones": BOTH,
    "location.city": SCALAR,
    "location.region": SCALAR,
    "location.country": SCALAR,
    "links.linkedin": SCALAR,
    "links.github": SCALAR,
    "headline": SCALAR,
    "years_experience": SCALAR,
    "skills": LIST,
    "experience.title": SCALAR,
    "experience.company": SCALAR,
    "experience.start": SCALAR,
    "experience.end": SCALAR,
    "experience.summary": SCALAR,
    "education.institution": SCALAR,
    "education.degree": SCALAR,
    "education.field": SCALAR,
    "education.end_year": SCALAR,
}

CANONICAL_FIELDS: List[str] = list(CARDINALITY.keys())

MAX_SCORE = 5.0  # name(2) + value(2) + cardinality(1)
CONFIDENCE_THRESHOLD = 0.4

# --------------------------------------------------------------------------- #
# Signal 1 -- field-name keyword synonyms.
# --------------------------------------------------------------------------- #

# Each synonym maps to exactly one canonical field. Keys are lowercase.
KEYWORDS: Dict[str, str] = {}


def _register(canonical: str, *synonyms: str) -> None:
    for syn in synonyms:
        KEYWORDS[syn.lower()] = canonical


_register("candidate_id", "applicant_id", "candidate_id", "external_id", "cand_id")
_register("full_name", "name", "full_name", "fullname", "applicant_name",
          "candidate_name", "applicant", "person_name", "contact_name")
_register("emails", "email", "contact_email", "email_address", "emails",
          "e_mail", "mail", "secondary_email")
_register("phones", "phone", "mobile", "contact_number", "phone_number",
          "phones", "telephone", "cell", "mobile_number", "contact_phone")
_register("headline", "summary", "bio", "about", "headline", "tagline",
          "profile_summary", "objective")
_register("skills", "tech_stack", "technologies", "skills", "tools",
          "competencies", "skillset", "expertise", "stack")
_register("experience.company", "employer", "company", "current_company",
          "current_employer", "organization", "org", "company_name", "employer_name")
_register("experience.title", "title", "current_title", "position", "role",
          "job_title", "designation", "current_position", "current_role")
_register("years_experience", "yrs_exp", "years_experience",
          "experience_years", "total_exp", "years_of_experience", "exp_years",
          "total_experience", "total_experience_years")
_register("links.linkedin", "linkedin", "linkedin_url", "linkedin_profile",
          "linkedin_link")
_register("links.github", "github", "github_url", "github_profile",
          "github_link", "github_handle")
_register("experience.start", "start", "start_date", "started", "from",
          "employment_start", "start_year")
_register("experience.end", "end", "end_date", "ended", "to",
          "employment_end")
_register("experience.summary", "experience_summary", "role_summary",
          "job_summary", "responsibilities")
_register("location.city", "city", "location_city", "town")
_register("location.region", "region", "state", "province", "location_region")
_register("location.country", "country", "location_country", "nation")
_register("education.institution", "institution", "university", "college",
          "school", "education_institution", "alma_mater")
_register("education.degree", "degree", "qualification")
_register("education.field", "field", "field_of_study", "major",
          "specialization")
_register("education.end_year", "graduation_year", "grad_year",
          "education_end_year", "completion_year")


def _normalize(s: str) -> str:
    """Lowercase and strip spaces, underscores and hyphens."""
    return re.sub(r"[\s_\-]+", "", s.lower())


# Keyword lookup that ignores separators (e.g. "linkedinurl" -> links.linkedin).
NORMALIZED_KEYWORDS: Dict[str, str] = {
    _normalize(syn): canonical for syn, canonical in KEYWORDS.items()
}


def name_signal(field_name: str) -> Dict[str, int]:
    """Signal 1: +2 to the canonical field matched by the source field name."""
    if not field_name:
        return {}
    lowered = field_name.lower()
    if lowered in KEYWORDS:
        return {KEYWORDS[lowered]: 2}
    normalized = _normalize(field_name)
    if normalized in NORMALIZED_KEYWORDS:
        return {NORMALIZED_KEYWORDS[normalized]: 2}
    return {}


# --------------------------------------------------------------------------- #
# Signal 2 -- value content patterns.
# --------------------------------------------------------------------------- #

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
URL_RE = re.compile(r"https?://", re.IGNORECASE)
_MONTHS = (
    "jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|"
    "january|february|march|april|may|june|july|august|september|"
    "october|november|december"
)
MONTH_YEAR_RE = re.compile(rf"^({_MONTHS})\.?\s+\d{{4}}$", re.IGNORECASE)
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}(-\d{2})?")
SLASH_DATE_RE = re.compile(r"^\d{1,4}/\d{1,2}(/\d{1,4})?$")
YEAR_RE = re.compile(r"^(19|20)\d{2}$")
YEAR_RANGE_RE = re.compile(
    r"(19|20)\d{2}\s*[-–—]\s*((19|20)\d{2}|present)", re.IGNORECASE
)
CAP_WORD_RE = re.compile(r"\b[A-Z][a-z]+")
DEGREE_RE = re.compile(
    r"\b(b\.?sc|b\.?s|b\.?a|m\.?sc|m\.?s|mba|ph\.?d|bachelor|master|masters|"
    r"university|college|b\.?tech|m\.?tech|diploma|degree)\b",
    re.IGNORECASE,
)
COMPANY_SUFFIX_RE = re.compile(
    r"\b(inc|corp|corporation|ltd|llc|gmbh|company|technologies|systems|"
    r"solutions|industries)\b",
    re.IGNORECASE,
)
EDUCATION_FIELDS = ("education.institution", "education.degree", "education.field")


def is_phone_like(s: str) -> bool:
    """True for E.164 / loosely formatted phone numbers (7-15 digits)."""
    s = s.strip()
    if not s or "@" in s:
        return False
    if is_date_like(s):
        return False
    if not re.match(r"^\+?[\d\s\-().]+$", s):
        return False
    digits = re.sub(r"\D", "", s)
    return 7 <= len(digits) <= 15


def is_date_like(s: str) -> bool:
    """True for ISO dates, slash dates, "March 2021", or a bare 4-digit year."""
    s = s.strip()
    return bool(
        ISO_DATE_RE.match(s)
        or SLASH_DATE_RE.match(s)
        or MONTH_YEAR_RE.match(s)
        or YEAR_RE.match(s)
    )


def _value_signal_scalar(value: Any) -> Dict[str, int]:
    scores: Dict[str, int] = {}

    # Pure integer under 50 -> years of experience.
    int_val: Optional[int] = None
    if isinstance(value, bool):
        return scores  # booleans are not meaningful values here
    if isinstance(value, int):
        int_val = value
    elif isinstance(value, str) and re.fullmatch(r"\d{1,2}", value.strip()):
        int_val = int(value.strip())
    if int_val is not None and 0 <= int_val < 50:
        scores["years_experience"] = 2
        return scores

    if not isinstance(value, str):
        return scores
    s = value.strip()
    if not s:
        return scores

    # Strong matches (mutually exclusive, most specific first).
    if EMAIL_RE.match(s):
        scores["emails"] = 2
        return scores
    if URL_RE.match(s) and "linkedin.com" in s.lower():
        scores["links.linkedin"] = 2
        return scores
    if URL_RE.match(s) and "github.com" in s.lower():
        scores["links.github"] = 2
        return scores
    if is_phone_like(s):
        scores["phones"] = 2
        return scores

    # Date -> could be a start or an end; let the name signal disambiguate.
    if is_date_like(s):
        scores["experience.start"] = 1
        scores["experience.end"] = 1
        return scores

    # Weak hints (these can co-exist).
    if YEAR_RANGE_RE.search(s) and CAP_WORD_RE.search(s):
        scores["experience.summary"] = 1
    if DEGREE_RE.search(s):
        for f in EDUCATION_FIELDS:
            scores[f] = 1

    # Short, marker-free free text -> headline/tagline. Excludes anything with
    # digits (years, counts) or company suffixes, which read as descriptions.
    if (
        len(s) < 200
        and not re.search(r"\d", s)
        and not COMPANY_SUFFIX_RE.search(s)
        and "headline" not in scores
    ):
        scores["headline"] = 1

    return scores


def _value_signal_array(value: List[Any]) -> Dict[str, int]:
    items = [x for x in value if x is not None and x != ""]
    if not items or not all(isinstance(x, str) for x in items):
        return {}
    if all(EMAIL_RE.match(x.strip()) for x in items):
        return {"emails": 2}
    if all(is_phone_like(x) for x in items):
        return {"phones": 2}
    # Array of short one/two-word strings -> skills.
    if all(len(x.strip()) <= 30 and 1 <= len(x.split()) <= 2 for x in items):
        return {"skills": 2}
    return {}


def value_signal(value: Any, is_array: bool) -> Dict[str, int]:
    """Signal 2: profile the actual value(s) and score matching canonicals."""
    if is_array:
        return _value_signal_array(value)
    return _value_signal_scalar(value)


# --------------------------------------------------------------------------- #
# Signal 3 -- cardinality.
# --------------------------------------------------------------------------- #

def cardinality_compatible(canonical: str, is_array: bool) -> bool:
    """Whether a canonical field can accept a value of this cardinality."""
    kind = CARDINALITY[canonical]
    if kind == BOTH:
        return True
    return kind == LIST if is_array else kind == SCALAR


# --------------------------------------------------------------------------- #
# Scoring.
# --------------------------------------------------------------------------- #

def _score_field(field_name: str, value: Any) -> Dict[str, Tuple[float, Dict[str, int]]]:
    """Score one source field against every canonical field.

    Returns {canonical: (total_score, {name, value, cardinality})}.
    Cardinality acts as a confirming +1 for candidates backed by *real*
    evidence (a name match or a strong +2 value match), and as a hard
    disqualifier (total 0) when it contradicts the field's type. A lone weak
    value hint earns no cardinality point, so genuinely ambiguous free text
    stays below the resolution threshold instead of being guessed.
    """
    is_array = isinstance(value, list)
    names = name_signal(field_name)
    values = value_signal(value, is_array)

    results: Dict[str, Tuple[float, Dict[str, int]]] = {}
    for cf in CANONICAL_FIELDS:
        n = names.get(cf, 0)
        v = values.get(cf, 0)
        subtotal = n + v
        if not cardinality_compatible(cf, is_array):
            # Hard disqualify: cardinality contradicts this field's type.
            results[cf] = (0.0, {"name": 0, "value": 0, "cardinality": 0})
            continue
        strong_evidence = n > 0 or v >= 2
        card = 1 if strong_evidence else 0
        total = float(subtotal + card)
        results[cf] = (total, {"name": n, "value": v, "cardinality": card})
    return results


def _resolve_field(field_name: str, value: Any) -> Dict[str, Any]:
    """Pick the best canonical mapping for one source field."""
    scores = _score_field(field_name, value)

    best_field: Optional[str] = None
    best_total = 0.0
    best_signals = {"name": 0, "value": 0, "cardinality": 0}
    # CANONICAL_FIELDS order gives a deterministic tie-break.
    for cf in CANONICAL_FIELDS:
        total, signals = scores[cf]
        if total > best_total:
            best_total = total
            best_field = cf
            best_signals = signals

    confidence = round(best_total / MAX_SCORE, 2)
    record = {
        "source_field": field_name,
        "canonical_field": best_field,
        "confidence": confidence,
        "signals": best_signals,
    }

    if best_field is None or confidence < CONFIDENCE_THRESHOLD:
        record["status"] = "needs_review"
        if best_field is None:
            reason = "no name, value, or cardinality signal matched any field"
        else:
            reason = (
                f"best candidate '{best_field}' scored {best_total:g}/5 "
                f"(confidence {confidence:.2f}) below the "
                f"{CONFIDENCE_THRESHOLD} threshold"
            )
        # Per spec, do not guess: leave canonical_field null when unresolved.
        record["canonical_field"] = None
        logger.warning("UNRESOLVED source field '%s': %s", field_name, reason)
    else:
        record["status"] = "auto"

    return record


# --------------------------------------------------------------------------- #
# Registry persistence.
# --------------------------------------------------------------------------- #

def _registry_path(registry_dir: str, source_id: str) -> str:
    return os.path.join(registry_dir, f"{source_id}.json")


def _to_mapping(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Reduce full registry records to the public mapping shape."""
    mapping: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        mapping[rec["source_field"]] = {
            "canonical_field": rec.get("canonical_field"),
            "confidence": rec.get("confidence", 0.0),
            "status": rec.get("status", "needs_review"),
        }
    return mapping


def _load_registry_records(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        records = json.load(fh)
    if not isinstance(records, list):
        raise ValueError(f"registry {path} is malformed: expected a list")
    return records


def _load_registry(path: str) -> Dict[str, Dict[str, Any]]:
    return _to_mapping(_load_registry_records(path))


def _save_registry(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, sort_keys=True)


# --------------------------------------------------------------------------- #
# Public interface.
# --------------------------------------------------------------------------- #

def infer_mapping(
    blob: dict,
    source_id: str,
    registry_dir: str = "registry",
) -> Dict[str, Dict[str, Any]]:
    """Map each field of ``blob`` to a canonical field for ``source_id``.

    Loads ``registry/<source_id>.json`` when present and runs three-signal
    inference only for ``source_field`` keys not yet in the registry. New rows
    are appended and saved; known fields keep their cached mapping.

    Returns ``{source_field: {canonical_field, confidence, status}}`` for each
    key in ``blob``.
    """
    if not isinstance(blob, dict):
        raise TypeError("blob must be a dict")

    path = _registry_path(registry_dir, source_id)
    records: List[Dict[str, Any]] = []
    if os.path.exists(path):
        records = _load_registry_records(path)
        logger.info(
            "Loaded cached mapping for source '%s' from %s (%d fields)",
            source_id,
            path,
            len(records),
        )

    index: Dict[str, Dict[str, Any]] = {rec["source_field"]: rec for rec in records}
    new_records: List[Dict[str, Any]] = []

    for field_name, value in blob.items():
        if field_name in index:
            continue
        record = _resolve_field(field_name, value)
        index[field_name] = record
        new_records.append(record)
        canonical = record.get("canonical_field")
        if record.get("status") == "auto" and canonical:
            logger.info("Inferred new ATS field '%s' → %s", field_name, canonical)
        else:
            logger.info("Inferred new ATS field '%s' (needs_review)", field_name)

    if new_records:
        records.extend(new_records)
        _save_registry(path, records)
        logger.info(
            "Saved %d new field(s) to registry for source '%s' at %s",
            len(new_records),
            source_id,
            path,
        )

    mapping = _to_mapping(list(index.values()))
    return {field_name: mapping[field_name] for field_name in blob if field_name in mapping}


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sample = {
        "applicant_name": "Priya Sharma",
        "contact_email": "priya@company.com",
        "mobile": "+91 98765 43210",
        "current_title": "ML Engineer",
        "employer": "Zoho Corporation",
        "start_date": "March 2021",
        "tech_stack": ["Python", "SQL", "TensorFlow", "ML"],
        "yrs_exp": 5,
        "summary": "ML Engineer with expertise in NLP pipelines",
        "location_city": "Chennai",
        "location_country": "India",
        "linkedin_url": "https://linkedin.com/in/priyasharma",
        "github_url": "https://github.com/priyasharma",
        "info": "Built and deployed 3 production ML models at Zoho",
    }
    result = infer_mapping(sample, "demo_ats", registry_dir="registry")
    print(json.dumps(result, indent=2, sort_keys=True))
