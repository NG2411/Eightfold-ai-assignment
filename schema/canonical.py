"""Canonical internal candidate profile.

This is the single source of truth the pipeline merges *into*. It is deliberately
kept separate from the projection/output layer: extractors produce raw values,
the merge step fills this model, and the projector reshapes it per a runtime
config. Validating against this model guarantees every downstream stage works
with a consistent, typed record.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Location(BaseModel):
    """Where the candidate is based. country is ISO-3166 alpha-2 (e.g. "US")."""

    model_config = ConfigDict(extra="forbid")

    city: Optional[str] = None
    region: Optional[str] = None
    country: Optional[str] = None  # ISO-3166 alpha-2


class Links(BaseModel):
    """Canonical external links. `other` holds anything we can't classify."""

    model_config = ConfigDict(extra="forbid")

    linkedin: Optional[str] = None
    github: Optional[str] = None
    portfolio: Optional[str] = None
    other: list[str] = Field(default_factory=list)


class Skill(BaseModel):
    """A canonicalized skill, with a confidence score and the sources backing it.

    `name` is the canonical skill name (e.g. "Python", not "python3"/"py").
    `confidence` is in [0, 1]. `sources` lists the source ids that asserted it.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    confidence: float = Field(ge=0.0, le=1.0)
    sources: list[str] = Field(default_factory=list)


class ExperienceItem(BaseModel):
    """One role. start/end are YYYY-MM (or None for present/unknown)."""

    model_config = ConfigDict(extra="forbid")

    company: Optional[str] = None
    title: Optional[str] = None
    start: Optional[str] = None  # YYYY-MM
    end: Optional[str] = None  # YYYY-MM, or None for "present"/unknown
    summary: Optional[str] = None


class EducationItem(BaseModel):
    """One education entry."""

    model_config = ConfigDict(extra="forbid")

    institution: Optional[str] = None
    degree: Optional[str] = None
    field: Optional[str] = None
    end_year: Optional[int] = None


class ProvenanceEntry(BaseModel):
    """Audit trail: where a single canonical field's value came from and how.

    `field` is the canonical path (e.g. "emails", "phones[0]", "skills.Python").
    `source` is the source id (e.g. "ats", "resume"). `method` describes how the
    value was derived (e.g. "csv_column", "regex_extract", "llm_extract").
    `confidence` is trust in this value in [0, 1] (cross-source agreement boosts it).

    Failure entries (a skipped source, a field that couldn't be normalized) reuse
    this model with `status="failed"`/`"skipped"`, a human-readable `reason`, and
    the offending `raw_value` preserved for auditing. For successful values those
    three stay None.
    """

    model_config = ConfigDict(extra="forbid")

    field: str
    source: str
    method: str
    confidence: float = Field(ge=0.0, le=1.0)
    status: Optional[str] = None  # "failed" | "skipped" for problem entries
    reason: Optional[str] = None  # why it failed (e.g. "phone_normalization_failed: N/A")
    raw_value: Optional[Any] = None  # offending input, preserved for audit


class CandidateProfile(BaseModel):
    """The canonical, merged profile for one candidate.

    Every field is optional / has a safe default so that a missing or garbage
    source degrades to empty rather than crashing the run. Unknown values stay
    None — never invented.
    """

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    full_name: Optional[str] = None
    emails: list[str] = Field(default_factory=list)
    phones: list[str] = Field(default_factory=list)  # E.164
    location: Location = Field(default_factory=Location)
    links: Links = Field(default_factory=Links)
    headline: Optional[str] = None
    years_experience: Optional[float] = None
    skills: list[Skill] = Field(default_factory=list)
    experience: list[ExperienceItem] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    provenance: list[ProvenanceEntry] = Field(default_factory=list)
    overall_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
