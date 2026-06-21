from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: The only legal values for ``SourceResult.status``.
OK = "ok"
PARTIAL = "partial"
SKIPPED = "skipped"


@dataclass
class SourceResult:
    source_id: str
    status: str  # "ok" | "partial" | "skipped"
    data: dict  # extracted canonical fields, empty dict if failed
    warnings: list[str] = field(default_factory=list)  # recovered problems
    errors: list[str] = field(default_factory=list)  # fatal problems -> skipped

    # --- Convenience constructors -------------------------------------------
    @classmethod
    def ok(cls, source_id: str, data: dict, warnings: list[str] | None = None) -> "SourceResult":
        return cls(source_id, OK, data, list(warnings or []), [])

    @classmethod
    def partial(cls, source_id: str, data: dict, warnings: list[str] | None = None) -> "SourceResult":
        return cls(source_id, PARTIAL, data, list(warnings or []), [])

    @classmethod
    def skipped(cls, source_id: str, error: str, data: dict | None = None) -> "SourceResult":
        return cls(source_id, SKIPPED, data if data is not None else {}, [], [error])


def failure_provenance(
    field: str,
    source: str,
    method: str,
    reason: str,
    raw_value: Any = None,
) -> dict[str, Any]:
    """Build a provenance record for a problem (skipped source / failed field).

    Shape matches the audit contract: a ``status``/``reason``/``raw_value`` ride
    alongside the standard provenance keys so the failure is fully traceable in
    the emitted record. ``confidence`` is always 0.0 for a failure.
    """
    return {
        "field": field,
        "source": source,
        "method": method,
        "status": "failed",
        "reason": reason,
        "raw_value": raw_value,
        "confidence": 0.0,
    }
