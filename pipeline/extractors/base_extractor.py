from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


def empty_profile() -> dict[str, Any]:
    """Return a canonical-profile-shaped dict with all fields empty/None.

    Matches the shape of `CandidateProfile` so downstream stages can rely on
    every key being present even when a source supplied nothing.
    """
    return {
        "candidate_id": None,
        "full_name": None,
        "emails": [],
        "phones": [],
        "location": {"city": None, "region": None, "country": None},
        "links": {"linkedin": None, "github": None, "portfolio": None, "other": []},
        "headline": None,
        "years_experience": None,
        "skills": [],  # [{"name", "confidence", "sources"}]
        "experience": [],  # [{"company", "title", "start", "end", "summary"}]
        "education": [],  # [{"institution", "degree", "field", "end_year"}]
        "provenance": [],  # [{"field", "source", "method", "raw_value"}]
        "overall_confidence": None,
    }


class BaseExtractor(ABC):
    """Abstract source extractor.

    Subclasses set `source_id` (used in provenance) and implement `extract`.
    """

    #: Stable identifier for this source, recorded in provenance entries.
    source_id: str = "unknown"

    @abstractmethod
    def extract(self, source_path: str) -> dict[str, Any]:
        """Read `source_path` and return a canonical-shaped dict.

        Implementations must degrade gracefully: on a missing or malformed
        source, log a warning and return a (possibly empty) partial dict rather
        than raising.
        """
        raise NotImplementedError

    def provenance_entry(
        self, field: str, method: str, raw_value: Any
    ) -> dict[str, Any]:
        """Build a provenance record for one extracted field."""
        return {
            "field": field,
            "source": self.source_id,
            "method": method,
            "raw_value": raw_value,
        }
