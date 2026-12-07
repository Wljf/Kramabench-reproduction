"""Deterministic filename ranking for the Full input inventory."""

from __future__ import annotations

import re
from pathlib import Path

from .schemas import FileCandidate


def rank_candidates(query: str, inventory: list[str], top_k: int = 5) -> list[FileCandidate]:
    """Rank actual visible files; no benchmark reference files are consulted."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    words = set(re.findall(r"[a-z0-9]{3,}", query.casefold()))
    candidates = []
    for rel_path in inventory:
        name = Path(rel_path).name
        # Office lock/sidecar files are not analyzable source tables. They stay
        # in the Full inventory but must not consume the small profile budget.
        if name.startswith((".~", "~$")) or name in {".DS_Store"}:
            continue
        tokens = set(re.findall(r"[a-z0-9]{3,}", name.casefold()))
        shared = sorted(words & tokens)
        candidates.append(FileCandidate(
            rel_path=rel_path,
            format=Path(name).suffix.lower().lstrip("."),
            retrieval_score=float(len(shared)),
            retrieval_evidence=tuple(f"filename_token:{word}" for word in shared),
        ))
    return sorted(candidates, key=lambda item: (-item.retrieval_score, item.rel_path))[:top_k]
