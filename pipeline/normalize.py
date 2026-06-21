from __future__ import annotations

import copy
import logging
import re
from typing import Any, Optional

from .canonicalize_skills import canonicalize_skill
from .source_result import OK, PARTIAL, SourceResult, failure_provenance

logger = logging.getLogger(__name__)

#: Open-ended end-date tokens that mean "still here" -> None (never parsed).
_PRESENT_TOKENS = {"present", "current", "now", "ongoing"}


def normalize_email(raw: str) -> Optional[str]:
    """Lower-case + basic-validate an email. Returns None if clearly invalid."""
    s = raw.strip().lower()
    if "@" not in s:
        return None
    local, _, domain = s.partition("@")
    if not local or "." not in domain:
        return None
    return s


def normalize_phone(raw: str, region: str = "US") -> str:
    """Format a phone as E.164. Falls back to the trimmed input if unparseable."""
    try:
        import phonenumbers
    except ImportError:
        return raw.strip()
    try:
        num = phonenumbers.parse(raw, region)
        if phonenumbers.is_valid_number(num):
            return phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164)
    except Exception:
        pass
    logger.debug("Could not normalize phone to E.164: %r", raw)
    return raw.strip()


def normalize_country(raw: str) -> Optional[str]:
    """Resolve a country name/code to ISO-3166 alpha-2. None if unresolvable."""
    s = raw.strip()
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


def normalize_month(raw: Any) -> Optional[str]:
    """Coerce a date-ish value to YYYY-MM. 'present'/unknown -> None."""
    value, _failed = _normalize_month_checked(raw)
    return value


def _normalize_month_checked(raw: Any) -> tuple[Optional[str], bool]:
    """Coerce a date to YYYY-MM, reporting whether it was unparseable.

    Returns (value, failed). "present"/"current"/"now"/"ongoing" (any case) map
    to (None, False) — explicitly open-ended, not a failure. A genuinely
    unparseable string returns (None, True) so the caller can keep the raw value
    and warn.
    """
    if raw is None:
        return None, False
    s = str(raw).strip()
    if not s:
        return None, False
    if s.casefold() in _PRESENT_TOKENS:
        return None, False
    if re.fullmatch(r"\d{4}-\d{2}", s):
        return s, False
    try:
        from dateutil import parser as date_parser

        dt = date_parser.parse(s, default=date_parser.parse("2000-01-01"))
        return f"{dt.year:04d}-{dt.month:02d}", False
    except Exception:
        return None, True


def _phone_region_hint(profile: dict[str, Any]) -> str:
    """Default phonenumbers region from profile location, else US."""
    loc = profile.get("location") or {}
    country = loc.get("country")
    if isinstance(country, str) and country.strip():
        raw = country.strip()
        if len(raw) == 2:
            return raw.upper()
        iso = normalize_country(raw)
        if iso:
            return iso
    return "US"


def _phone_dedupe_key(value: str) -> str:
    """Digit key for de-duplicating the same number in different formats."""
    try:
        import phonenumbers
    except ImportError:
        digits = re.sub(r"\D", "", value)
        return digits[-10:] if len(digits) >= 10 else digits
    try:
        num = phonenumbers.parse(value, None if value.strip().startswith("+") else _phone_region_hint({}))
        return str(num.national_number)
    except Exception:
        digits = re.sub(r"\D", "", value)
        return digits[-10:] if len(digits) >= 10 else digits


_ISO_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _looks_like_date_not_phone(raw: str) -> bool:
    s = raw.strip()
    return bool(_ISO_DATE_ONLY_RE.match(s) or re.fullmatch(r"\d{4}-\d{2}", s))


def _normalize_phone_checked(raw: str, region: str = "US") -> tuple[Optional[str], bool]:
    """Format a phone as E.164, reporting whether parsing failed.

    Returns (value, failed). A ``phonenumbers.NumberParseException`` yields
    (None, True). A number that parses but isn't valid keeps its trimmed raw form
    (so merge can still de-dupe on digits) and is *not* treated as a failure.
    """
    s = raw.strip()
    # Resumes often mis-prefix Indian mobiles as +1XXXXXXXXXX when country is IN.
    if region == "IN":
        mistaken_us = re.fullmatch(r"\+1(\d{10})", s)
        if mistaken_us and mistaken_us.group(1)[0] in "6789":
            s = mistaken_us.group(1)
        elif s.startswith("+1") and len(re.sub(r"\D", "", s)) == 11:
            local = re.sub(r"\D", "", s)[1:]
            if len(local) == 10 and local[0] in "6789":
                s = local

    try:
        import phonenumbers
    except ImportError:
        return s, False  # can't validate without the lib — keep raw
    try:
        num = phonenumbers.parse(s, region if not s.startswith("+") else None)
    except phonenumbers.NumberParseException:
        return None, True
    if phonenumbers.is_valid_number(num):
        return phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164), False
    logger.debug("Phone parsed but not valid, keeping raw: %r", raw)
    return s, False


def _github_url(handle_or_url: str) -> str:
    s = handle_or_url.strip()
    if s.startswith("http://") or s.startswith("https://"):
        return s
    
    low = s.lower()
    if low.startswith("github.com/") or low.startswith("www.github.com/"):
        return "https://" + s.lstrip("/")
    
    return f"https://github.com/{s.lstrip('@/')}"


def _linkedin_url(url: str) -> str:
    """Ensure a LinkedIn URL has an https scheme; leave it untouched otherwise."""
    s = url.strip()
    if s.startswith("http://") or s.startswith("https://"):
        return s
    if s.lower().startswith(("linkedin.com/", "www.linkedin.com/")):
        return "https://" + s.lstrip("/")
    return s


def _source_id_of(profile: dict[str, Any]) -> str:
    """Best-effort source id for a profile, for failure provenance entries."""
    if profile.get("_source"):
        return profile["_source"]
    for entry in profile.get("provenance", []):
        if entry.get("source"):
            return entry["source"]
    return "unknown"


def normalize_profile(
    profile: dict[str, Any],
    warnings: Optional[list[str]] = None,
    source: Optional[str] = None,
) -> dict[str, Any]:
    """Return a normalized deep copy of one extracted profile dict.

    Every transform degrades gracefully and *records* what it recovered: an
    unparseable phone/date/country is kept in its raw form, a warning string is
    appended to ``warnings`` (if provided), and a failure provenance entry is
    appended to the profile's ``provenance`` so the problem is auditable. Emails
    and skills are de-duplicated case-insensitively.
    """
    p = copy.deepcopy(profile)
    sink = warnings if warnings is not None else []
    prov: list[dict[str, Any]] = p.setdefault("provenance", [])
    src = source or _source_id_of(p)

    # Emails: lower-case, validate, de-dupe case-insensitively (preserve order).
    seen_emails: set[str] = set()
    out_emails: list[str] = []
    for x in p.get("emails", []):
        if not isinstance(x, str):
            continue
        e = normalize_email(x)  # already lower-cases
        if not e or e in seen_emails:
            continue
        seen_emails.add(e)
        out_emails.append(e)
    p["emails"] = out_emails

    # Country -> ISO alpha-2 before phones so E.164 can use the right region.
    loc = p.get("location") or {}
    if isinstance(loc.get("country"), str) and loc["country"].strip():
        raw = loc["country"].strip()
        iso = normalize_country(raw)
        if iso is None:
            loc["country"] = raw
            sink.append(f"country_normalization_failed: {raw}")
            prov.append(
                failure_provenance(
                    "location.country", src, "normalization", f"country_normalization_failed: {raw}", raw
                )
            )
        else:
            loc["country"] = iso
    p["location"] = loc
    phone_region = _phone_region_hint(p)

    # Phones: E.164 using profile country; reject date-shaped values; de-dupe.
    out_phones: list[str] = []
    raw_phones: list[str] = []
    seen_phone_keys: set[str] = set()
    for x in p.get("phones", []):
        if not isinstance(x, str) or not x.strip():
            continue
        if _looks_like_date_not_phone(x):
            sink.append(f"phone_rejected_looks_like_date: {x.strip()}")
            prov.append(
                failure_provenance(
                    "phones", src, "normalization", f"phone_rejected_looks_like_date: {x.strip()}", x.strip()
                )
            )
            continue
        value, failed = _normalize_phone_checked(x, region=phone_region)
        if failed:
            raw = x.strip()
            raw_phones.append(raw)
            sink.append(f"phone_normalization_failed: {raw}")
            prov.append(
                failure_provenance("phones", src, "normalization", f"phone_normalization_failed: {raw}", raw)
            )
        elif value is not None:
            key = _phone_dedupe_key(value)
            if key in seen_phone_keys:
                continue
            seen_phone_keys.add(key)
            out_phones.append(value)
    p["phones"] = out_phones
    if raw_phones:
        p["raw_phone"] = raw_phones

    # GitHub handle -> URL; LinkedIn -> ensure scheme.
    links = p.get("links") or {}
    if isinstance(links.get("github"), str) and links["github"].strip():
        links["github"] = _github_url(links["github"])
    if isinstance(links.get("linkedin"), str) and links["linkedin"].strip():
        links["linkedin"] = _linkedin_url(links["linkedin"])
    p["links"] = links

    # Skills: trim, canonicalize the name (alias/fuzzy -> canonical form), then
    # de-dupe case-insensitively within this source. Canonicalizing *before* the
    # dedup lets alias variants (e.g. "py"/"python3") collapse to one skill here,
    # and aligns names across sources so the merge step groups them. A skill that
    # can't be canonicalized keeps its trimmed raw name — never dropped/nulled.
    seen_skills: set[str] = set()
    out_skills: list[dict[str, Any]] = []
    for s in p.get("skills", []):
        if not isinstance(s, dict):
            continue
        name = s.get("name")
        if isinstance(name, str):
            trimmed = name.strip()
            canonical = canonicalize_skill(trimmed)["canonical"]
            s["name"] = canonical if canonical is not None else trimmed
        key = s["name"].casefold() if isinstance(s.get("name"), str) else repr(s.get("name"))
        if key in seen_skills:
            continue
        seen_skills.add(key)
        out_skills.append(s)
    p["skills"] = out_skills

    # Experience dates -> YYYY-MM; unparseable kept raw with a warning.
    for item in p.get("experience", []):
        if not isinstance(item, dict):
            continue
        for fld in ("start", "end"):
            raw = item.get(fld)
            value, failed = _normalize_month_checked(raw)
            if failed:
                raw_str = str(raw).strip()
                item[fld] = raw_str  # keep the raw string rather than dropping it
                sink.append(f"date_normalization_failed: {raw_str}")
                prov.append(
                    failure_provenance(
                        f"experience.{fld}", src, "normalization", f"date_normalization_failed: {raw_str}", raw_str
                    )
                )
            else:
                item[fld] = value

    # Education end_year -> int when possible.
    for item in p.get("education", []):
        if not isinstance(item, dict):
            continue
        ey = item.get("end_year")
        if isinstance(ey, str):
            m = re.search(r"(19|20)\d{2}", ey)
            item["end_year"] = int(m.group(0)) if m else None
        elif isinstance(ey, float):
            item["end_year"] = int(ey)

    return p


def renormalize_merged_phones(profile: dict[str, Any]) -> dict[str, Any]:
    """Re-format merged phones using the merged profile's country context."""
    region = _phone_region_hint(profile)
    out_phones: list[str] = []
    seen_keys: set[str] = set()
    for x in profile.get("phones", []):
        if not isinstance(x, str) or not x.strip():
            continue
        if _looks_like_date_not_phone(x):
            continue
        value, failed = _normalize_phone_checked(x, region=region)
        if failed or value is None:
            continue
        key = _phone_dedupe_key(value)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        out_phones.append(value)
    profile["phones"] = out_phones
    return profile


def normalize_source_result(result: SourceResult) -> SourceResult:
    """Normalize a SourceResult's data in place, folding in any new warnings.

    Skipped / empty-data sources pass through untouched. A source that picks up
    a normalization warning is downgraded from "ok" to "partial" (a recovered
    problem), but never to "skipped".
    """
    if not result.data:
        return result
    new_warnings: list[str] = []
    result.data = normalize_profile(result.data, new_warnings, source=result.source_id)
    if new_warnings:
        result.warnings.extend(new_warnings)
        if result.status == OK:
            result.status = PARTIAL
    return result
