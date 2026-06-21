from __future__ import annotations

import re
from typing import Any, Callable, Optional

from .confidence import compute_overall, confirmed_confidence, source_rank
from .extractors.base_extractor import empty_profile
from .source_result import OK, PARTIAL, SKIPPED, SourceResult

#: Marker source id for skills inferred from GitHub repo languages. Skills
#: tagged with this source are additive-only in the merge (see the skill block):
#: they can add a skill to the union but never raise an existing skill's
#: confidence. Must match ``INFERRED_SKILL_SOURCE`` in the GitHub extractor.
REPO_INFERRED_SOURCE = "github_repo_inference"

# --- Identity / normalization helpers ---------------------------------------


def _email_key(value: str) -> str:
    return value.strip().casefold()


def _phone_key(value: str) -> str:
    """Normalize phones for identity/de-dupe (national number digits when possible)."""
    try:
        import phonenumbers
    except ImportError:
        return re.sub(r"[^\d+]", "", value)
    try:
        num = phonenumbers.parse(value, None if value.strip().startswith("+") else "US")
        return str(num.national_number)
    except Exception:
        digits = re.sub(r"\D", "", value)
        return digits[-10:] if len(digits) >= 10 else digits


def _norm_text(value: Any) -> Any:
    return value.strip().casefold() if isinstance(value, str) else value


def _is_empty(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _source_of(d: dict[str, Any]) -> str:
    """Best-effort source id for an extracted dict."""
    if d.get("_source"):
        return d["_source"]
    for p in d.get("provenance", []):
        if p.get("source"):
            return p["source"]
    for s in d.get("skills", []):
        for src in s.get("sources", []) or []:
            if src:
                return src
    return "unknown"


def share_identity(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True if two extracted dicts share a normalized email or phone."""
    emails_a = {_email_key(e) for e in a.get("emails", []) if isinstance(e, str)}
    emails_b = {_email_key(e) for e in b.get("emails", []) if isinstance(e, str)}
    if emails_a & emails_b:
        return True
    phones_a = {_phone_key(p) for p in a.get("phones", []) if isinstance(p, str)}
    phones_b = {_phone_key(p) for p in b.get("phones", []) if isinstance(p, str)}
    return bool(phones_a & phones_b)


# --- Generic pickers ---------------------------------------------------------


def _pick(sourced: list[tuple[str, dict]], getter: Callable[[dict], Any]):
    """Highest-priority non-empty value. Returns (value, winner, contributors, losers).

    `sourced` must be pre-sorted by priority (highest first). Values equal to the
    winner (case-insensitive for strings) are confirmations; differing values
    become losers.
    """
    winner: Any = None
    winner_src: Optional[str] = None
    contributors: list[str] = []
    losers: list[dict[str, Any]] = []
    for src, d in sourced:
        val = getter(d)
        if _is_empty(val):
            continue
        if winner is None:
            winner, winner_src = val, src
            contributors.append(src)
        elif _norm_text(val) == _norm_text(winner):
            if src not in contributors:
                contributors.append(src)
        else:
            losers.append({"source": src, "value": val})
    return winner, winner_src, contributors, losers


def _union(sourced: list[tuple[str, dict]], key: str, key_fn: Callable[[str], str]):
    """Union of a string-list field, de-duplicated by `key_fn`, priority order.

    Returns a list of {"value", "contributors"} preserving first-seen order
    (which, given priority-sorted input, prefers higher-priority value forms).
    """
    buckets: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for src, d in sourced:
        for v in d.get(key, []) or []:
            if not isinstance(v, str) or not v.strip():
                continue
            k = key_fn(v)
            if k not in buckets:
                buckets[k] = {"value": v.strip(), "contributors": []}
                order.append(k)
            if src not in buckets[k]["contributors"]:
                buckets[k]["contributors"].append(src)
    return [buckets[k] for k in order]


# --- Merge -------------------------------------------------------------------


def _coerce_result(item: Any) -> SourceResult:
    """Accept either a SourceResult or a legacy bare dict.

    A bare dict is treated as a successfully-extracted source so existing
    callers/tests that pass canonical-shaped dicts keep working unchanged.
    """
    if isinstance(item, SourceResult):
        return item
    return SourceResult(source_id=_source_of(item), status=OK, data=item)


def merge(extracted: list[Any]) -> dict[str, Any]:
    """Merge extracted sources into one canonical profile dict.

    Accepts ``SourceResult`` objects (or legacy bare dicts). Only ``ok``/
    ``partial`` sources contribute values; ``skipped`` sources are recorded in
    provenance with their errors. Always returns a complete canonical record —
    even when every source was skipped (all-null fields, confidence 0.0).
    """
    results = [_coerce_result(item) for item in extracted if item is not None]
    mergeable = [r for r in results if r.status in (OK, PARTIAL) and r.data]
    skipped = [r for r in results if r.status == SKIPPED]

    merged = empty_profile()
    prov: list[dict[str, Any]] = merged["provenance"]

    # Sort by source priority (stable) so "highest wins" is just "first seen".
    sourced = [(r.source_id, r.data) for r in mergeable]
    sourced.sort(key=lambda sd: source_rank(sd[0]), reverse=True)

    def add_prov(field, source, method, value, contributors, losers=None, confidence=None):
        prov.append(
            {
                "field": field,
                "source": source,
                "method": method,
                # Most fields derive confidence from cross-source agreement; skills
                # may pass an explicit value (see the skill-merge block below).
                "confidence": confidence if confidence is not None else confirmed_confidence(contributors),
                "value": value,
                "contributors": contributors,
                "losers": losers or [],
            }
        )

    # --- Scalar fields (priority wins) ---------------------------------------
    for key in ("full_name", "headline", "years_experience"):
        val, src, contrib, losers = _pick(sourced, lambda d, k=key: d.get(k))
        if val is not None:
            merged[key] = val
            add_prov(key, src, "priority", val, contrib, losers)

    # --- Location sub-fields --------------------------------------------------
    for sub in ("city", "region", "country"):
        val, src, contrib, losers = _pick(
            sourced, lambda d, s=sub: (d.get("location") or {}).get(s)
        )
        if val is not None:
            merged["location"][sub] = val
            add_prov(f"location.{sub}", src, "priority", val, contrib, losers)

    # --- Links ---------------------------------------------------------------
    for sub in ("linkedin", "github", "portfolio"):
        val, src, contrib, losers = _pick(
            sourced, lambda d, s=sub: (d.get("links") or {}).get(s)
        )
        if val is not None:
            merged["links"][sub] = val
            add_prov(f"links.{sub}", src, "priority", val, contrib, losers)
    others: list[str] = []
    for _, d in sourced:
        for v in (d.get("links") or {}).get("other", []) or []:
            if v and v not in others:
                others.append(v)
    merged["links"]["other"] = others

    # --- Emails / phones (union) ---------------------------------------------
    for i, b in enumerate(_union(sourced, "emails", _email_key)):
        merged["emails"].append(b["value"])
        add_prov(f"emails[{i}]", b["contributors"][0], "union", b["value"], b["contributors"])
    for i, b in enumerate(_union(sourced, "phones", _phone_key)):
        merged["phones"].append(b["value"])
        add_prov(f"phones[{i}]", b["contributors"][0], "union", b["value"], b["contributors"])

    # --- Skills (union; confidence from agreement) ---------------------------
    # Repo-inferred skills (marker source REPO_INFERRED_SOURCE) are ADDITIVE
    # ONLY: they may introduce a brand-new skill to the union but never raise the
    # confidence of a skill already asserted by resume/ATS. So each skill tracks
    # its "stated" contributors (explicit sources) separately from its
    # "inferred" ones, and the inferred side is ignored for confidence whenever a
    # stated source is present. A stated skill keeps its explicit confidence when
    # one source supplied it, else the usual cross-source-agreement score.
    skill_buckets: dict[str, dict[str, Any]] = {}
    skill_order: list[str] = []
    for src, d in sourced:
        for s in d.get("skills", []) or []:
            name = s.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            k = name.strip().casefold()
            if k not in skill_buckets:
                skill_buckets[k] = {
                    "name": name.strip(),
                    "stated": [],          # explicit-source contributor ids
                    "inferred": [],        # repo-inferred contributor ids
                    "stated_conf": [],     # explicit confidences from stated sources
                    "inferred_conf": [],   # confidences from inferred sources
                }
                skill_order.append(k)
            b = skill_buckets[k]
            listed = s.get("sources") or []
            is_inferred = REPO_INFERRED_SOURCE in listed or src == REPO_INFERRED_SOURCE
            conf = s.get("confidence")
            if is_inferred:
                for sc in listed or [src]:
                    if sc and sc not in b["inferred"]:
                        b["inferred"].append(sc)
                if isinstance(conf, (int, float)):
                    b["inferred_conf"].append(float(conf))
            else:
                for sc in listed + [src]:
                    if sc and sc not in b["stated"]:
                        b["stated"].append(sc)
                if isinstance(conf, (int, float)):
                    b["stated_conf"].append(float(conf))
    for k in skill_order:
        b = skill_buckets[k]
        if b["stated"]:
            # A skill from resume/ATS: inferred sources can confirm presence but
            # never change the confidence.
            if len(b["stated"]) >= 2:
                conf = confirmed_confidence(b["stated"])
            elif b["stated_conf"]:
                conf = max(b["stated_conf"])
            else:
                conf = confirmed_confidence(b["stated"])
            contributors = b["stated"] + [s for s in b["inferred"] if s not in b["stated"]]
            method = "union"
        else:
            # Inferred-only skill: keep GitHub's low repo-inferred confidence.
            conf = max(b["inferred_conf"]) if b["inferred_conf"] else confirmed_confidence(b["inferred"])
            contributors = list(b["inferred"])
            method = "github_repo_inference"
        merged["skills"].append(
            {"name": b["name"], "confidence": conf, "sources": contributors}
        )
        add_prov(f"skills.{b['name']}", contributors[0], method, b["name"], contributors, confidence=conf)

    # --- Experience (dedup by company+title; longest summary wins) -----------
    exp_buckets: dict[tuple, dict[str, Any]] = {}
    exp_order: list[tuple] = []
    for src, d in sourced:
        for item in d.get("experience", []) or []:
            if not isinstance(item, dict):
                continue
            k = (_norm_text(item.get("company")), _norm_text(item.get("title")))
            if k not in exp_buckets:
                exp_buckets[k] = {"items": [], "contributors": []}
                exp_order.append(k)
            exp_buckets[k]["items"].append(item)
            if src not in exp_buckets[k]["contributors"]:
                exp_buckets[k]["contributors"].append(src)
    for i, k in enumerate(exp_order):
        b = exp_buckets[k]

        def summary_len(it: dict) -> int:
            s = it.get("summary")
            return len(s) if isinstance(s, str) else 0

        base = dict(max(b["items"], key=summary_len))
        # Backfill any empty field from other items, in priority order.
        for it in b["items"]:
            for f in ("company", "title", "start", "end", "summary"):
                if _is_empty(base.get(f)) and not _is_empty(it.get(f)):
                    base[f] = it.get(f)
        merged["experience"].append(
            {f: base.get(f) for f in ("company", "title", "start", "end", "summary")}
        )
        add_prov(
            f"experience[{i}]",
            b["contributors"][0],
            "merge",
            {"company": base.get("company"), "title": base.get("title")},
            b["contributors"],
        )

    # --- Education (dedup by institution+degree; priority wins) --------------
    edu_buckets: dict[tuple, dict[str, Any]] = {}
    edu_order: list[tuple] = []
    for src, d in sourced:
        for item in d.get("education", []) or []:
            if not isinstance(item, dict):
                continue
            k = (_norm_text(item.get("institution")), _norm_text(item.get("degree")))
            if k not in edu_buckets:
                edu_buckets[k] = {"item": item, "contributors": []}
                edu_order.append(k)
            if src not in edu_buckets[k]["contributors"]:
                edu_buckets[k]["contributors"].append(src)
    for i, k in enumerate(edu_order):
        b = edu_buckets[k]
        item = b["item"]
        merged["education"].append(
            {f: item.get(f) for f in ("institution", "degree", "field", "end_year")}
        )
        add_prov(
            f"education[{i}]",
            b["contributors"][0],
            "merge",
            {"institution": item.get("institution"), "degree": item.get("degree")},
            b["contributors"],
        )

    # --- candidate_id (priority, then deterministic fallback) ----------------
    cid, csrc = None, None
    for src, d in sourced:
        if d.get("candidate_id"):
            cid, csrc = str(d["candidate_id"]), src
            break
    if not cid:
        if merged["emails"]:
            cid, csrc = "cand:" + _email_key(merged["emails"][0]), "derived"
        elif merged["phones"]:
            cid, csrc = "cand:" + _phone_key(merged["phones"][0]), "derived"
        elif merged["full_name"]:
            cid, csrc = "cand:" + _norm_text(merged["full_name"]).replace(" ", "-"), "derived"
        else:
            cid, csrc = "unknown", "derived"
    merged["candidate_id"] = cid
    add_prov(
        "candidate_id",
        csrc,
        "priority" if csrc != "derived" else "derived",
        cid,
        [csrc] if csrc and csrc != "derived" else [],
    )

    # --- Carry forward failure provenance from each source -------------------
    # Normalization failures (raw phone/date/country) recorded on a source's own
    # provenance are surfaced in the merged record so they stay auditable.
    for _, d in sourced:
        for p in d.get("provenance", []) or []:
            if p.get("status") == "failed":
                prov.append(
                    {
                        "field": p.get("field"),
                        "source": p.get("source"),
                        "method": p.get("method", "normalization"),
                        "status": "failed",
                        "reason": p.get("reason"),
                        "raw_value": p.get("raw_value"),
                        "confidence": 0.0,
                    }
                )

    # --- Record skipped sources ----------------------------------------------
    for r in skipped:
        for err in r.errors or ["skipped"]:
            prov.append(
                {
                    "field": r.source_id,
                    "source": r.source_id,
                    "method": "source",
                    "status": "skipped",
                    "reason": err,
                    "raw_value": None,
                    "confidence": 0.0,
                }
            )

    # --- Overall confidence ---------------------------------------------------
    merged["overall_confidence"] = compute_overall(merged)
    return merged
