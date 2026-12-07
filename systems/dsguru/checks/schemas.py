"""Serializable contracts shared by the experimental check modules.

These objects contain observations and hypotheses, never benchmark gold data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class FileCandidate:
    rel_path: str
    format: str
    retrieval_score: float = 0.0
    retrieval_evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class TableProfile:
    rel_path: str
    sheet: str | None
    parse_options: dict[str, Any] = field(default_factory=dict)
    columns: tuple[dict[str, Any], ...] = ()
    row_count_estimate: int | None = None
    header_candidates: tuple[dict[str, Any], ...] = ()
    grain_hypotheses: tuple[dict[str, Any], ...] = ()
    column_groups: tuple[dict[str, Any], ...] = ()
    row_alignment: tuple[dict[str, Any], ...] = ()
    units: tuple[dict[str, Any], ...] = ()
    warnings: tuple[str, ...] = ()
    raw_preview: tuple[tuple[Any, ...], ...] = ()


@dataclass(frozen=True)
class OutputContract:
    expected_kind: Literal["number", "string", "list", "object", "unknown"]
    decimals: int | None = None
    unit: str | None = None
    allowed_values: tuple[str, ...] | None = None
    evidence_span: str = ""


@dataclass(frozen=True)
class CheckFinding:
    check_id: str
    status: Literal["pass", "warn", "fail", "unknown"]
    observed: dict[str, Any]
    message: str


@dataclass(frozen=True)
class RelationEdge:
    left: tuple[str, str | None, str]
    right: tuple[str, str | None, str]
    kind: Literal["same_entity", "time_align", "spatial", "unit_convert"]
    evidence: dict[str, Any]
    confidence: float


@dataclass(frozen=True)
class RelationPlan:
    selected_files: tuple[str, ...]
    edges: tuple[RelationEdge, ...]
    transforms: tuple[dict[str, Any], ...]
    join: dict[str, Any]
    output_contract: dict[str, Any]
    assumptions: tuple[str, ...]
