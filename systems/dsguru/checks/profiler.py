"""Bounded, read-only structural profiles of CSV and Excel files.

All functions are deterministic and make no model calls. Observed row alignment is a
warning about physical rows, not a claim that columns share scientific meaning.
"""

from __future__ import annotations

import csv
import io
import re
import warnings
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import Any

from .schemas import FileCandidate, TableProfile


def _within_root(root: Path, rel_path: str) -> Path:
    root = root.resolve()
    path = (root / rel_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"candidate leaves dataset root: {rel_path}")
    return path


def _nonempty(value: Any) -> bool:
    return value is not None and str(value).strip() != ""


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _header_score(row: tuple[Any, ...], next_row: tuple[Any, ...] = ()) -> float:
    cells = [_text(x) for x in row if _nonempty(x)]
    if len(cells) < 2:
        return -1.0
    strings = sum(not _is_number(x) for x in cells) / len(cells)
    unique = len(set(x.casefold() for x in cells)) / len(cells)
    next_nonempty = sum(_nonempty(x) for x in next_row)
    looks_like_names = sum(bool(re.search(r"[A-Za-z_]", x)) for x in cells) / len(cells)
    return round(min(len(cells), 12) / 12 + strings + unique + looks_like_names +
                 min(next_nonempty, 12) / 24, 4)


def _is_number(value: Any) -> bool:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return True
    try:
        float(str(value).replace(",", ""))
        return True
    except (TypeError, ValueError):
        return False


def _header_candidates(rows: list[tuple[Any, ...]], limit: int = 2) -> list[dict[str, Any]]:
    scored = []
    for index, row in enumerate(rows[: min(len(rows), 20)]):
        following = rows[index + 1] if index + 1 < len(rows) else ()
        score = _header_score(row, following)
        if score >= 0:
            scored.append({"row": index + 1, "confidence": score,
                           "nonempty_cells": sum(map(_nonempty, row))})
    return sorted(scored, key=lambda item: (-item["confidence"], item["row"]))[:limit]


def _column_groups(header: tuple[Any, ...]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    start = None
    for index in range(len(header) + 1):
        present = index < len(header) and _nonempty(header[index])
        if present and start is None:
            start = index
        if not present and start is not None:
            names = [_text(value) for value in header[start:index]]
            groups.append({"start_col": start + 1, "end_col": index,
                           "columns": names,
                           "index_columns": [start + offset + 1 for offset, name in enumerate(names)
                                             if re.search(r"(?i)(?:age|date|year|time|sample.?id)", name)]})
            start = None
    return groups


def _row_alignment(header: tuple[Any, ...], data_rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
    names: dict[str, list[int]] = {}
    for index, value in enumerate(header):
        name = _text(value).casefold()
        if name and re.search(r"(age|date|year|time|sample.?id)", name):
            names.setdefault(name, []).append(index)
    findings = []
    for name, positions in names.items():
        if len(positions) < 2:
            continue
        for left, right in zip(positions, positions[1:]):
            pairs = [(_text(row[left] if left < len(row) else None),
                      _text(row[right] if right < len(row) else None)) for row in data_rows]
            pairs = [(a, b) for a, b in pairs if a and b]
            different = sum(a != b for a, b in pairs)
            findings.append({"column_name": name, "left_col": left + 1,
                             "right_col": right + 1, "compared_rows": len(pairs),
                             "different_rows": different,
                             "status": "different" if different else "sample_agrees" if pairs else "unknown",
                             "examples": pairs[:3]})
    return findings


def _infer_type(values: list[Any]) -> str:
    present = [value for value in values if _nonempty(value)]
    if not present:
        return "unknown"
    numeric = sum(_is_number(value) for value in present)
    if numeric == len(present):
        return "number"
    if numeric:
        return "mixed"
    return "string"


def _profile_rows(rel_path: str, sheet: str | None, rows: list[tuple[Any, ...]],
                  parse_options: dict[str, Any], row_count: int | None,
                  extra_warnings: list[str]) -> TableProfile:
    candidates = _header_candidates(rows)
    if not candidates:
        return TableProfile(rel_path, sheet, parse_options=parse_options,
                            row_count_estimate=row_count, warnings=tuple(extra_warnings + ["header_not_found"]),
                            raw_preview=tuple(rows[:5]))
    header_row = candidates[0]["row"]
    header = rows[header_row - 1]
    data_rows = rows[header_row:]
    names = [_text(value) for value in header if _nonempty(value)]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    warning_list = list(extra_warnings)
    if header_row > 1:
        warning_list.append("non_first_row_header")
    if duplicates:
        warning_list.append("duplicate_columns:" + ",".join(duplicates))
    if len(candidates) > 1 and candidates[0]["confidence"] - candidates[1]["confidence"] < 0.3:
        warning_list.append("ambiguous_header")
    columns = []
    for index, name in enumerate(header):
        if not _nonempty(name):
            continue
        values = [row[index] if index < len(row) else None for row in data_rows]
        columns.append({"index": index + 1, "name": _text(name),
                        "inferred_type": _infer_type(values),
                        "sample_values": [_text(value) for value in values[:5]],
                        "null_rate_in_sample": round(sum(not _nonempty(v) for v in values) / len(values), 3)
                        if values else None})
    groups = _column_groups(header)
    alignment = _row_alignment(header, data_rows)
    if any(item["status"] == "different" for item in alignment):
        warning_list.append("same_row_different_index_values")
    parse_options = dict(parse_options, header_row=header_row)
    return TableProfile(rel_path, sheet, parse_options=parse_options,
                        columns=tuple(columns), row_count_estimate=row_count,
                        header_candidates=tuple(candidates), column_groups=tuple(groups),
                        row_alignment=tuple(alignment), warnings=tuple(warning_list),
                        raw_preview=tuple(rows[:5]))


def _csv_rows(path: Path, row_budget: int, byte_budget: int) -> tuple[list[tuple[Any, ...]], dict[str, Any], list[str]]:
    with path.open("rb") as stream:
        raw = stream.read(byte_budget + 1)
    truncated = len(raw) > byte_budget
    raw = raw[:byte_budget]
    try:
        decoded = raw.decode("utf-8-sig")
        encoding = "utf-8-sig"
    except UnicodeDecodeError:
        decoded = raw.decode("latin-1")
        encoding = "latin-1"
    sample = "\n".join(decoded.splitlines()[: min(row_budget, 20)])
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = max(",;\t|", key=sample.count)
    rows = [tuple(row) for row in islice(csv.reader(io.StringIO(decoded), delimiter=delimiter), row_budget)]
    warnings_out = ["byte_budget_truncated"] if truncated else []
    return rows, {"encoding": encoding, "delimiter": delimiter}, warnings_out


def profile_file(candidate: FileCandidate, dataset_root: Path,
                 row_budget: int = 24, byte_budget: int = 131072) -> list[TableProfile]:
    """Return bounded profiles; never mutate the source or assume a successful parse.

    The default limits inspect only a small prefix. They are configuration parameters,
    not evidence that the remainder of a file has identical structure.
    """
    if row_budget < 2 or byte_budget < 1024:
        raise ValueError("row_budget must be >=2 and byte_budget >=1024")
    path = _within_root(dataset_root, candidate.rel_path)
    if not path.is_file():
        return [TableProfile(candidate.rel_path, None, warnings=("missing_file",))]
    suffix = path.suffix.lower()
    if suffix == ".csv":
        try:
            rows, options, notes = _csv_rows(path, row_budget, byte_budget)
            return [_profile_rows(candidate.rel_path, None, rows, options, None, notes)]
        except (OSError, UnicodeError, csv.Error) as exc:
            return [TableProfile(candidate.rel_path, None, warnings=(f"parse_failed:{type(exc).__name__}",))]
    if suffix in {".xlsx", ".xlsm"}:
        try:
            import openpyxl
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
            profiles = []
            try:
                for sheet in workbook.worksheets:
                    rows = [tuple(row) for row in islice(sheet.iter_rows(values_only=True), row_budget)]
                    notes = ["hidden_sheet"] if sheet.sheet_state != "visible" else []
                    if re.search(r"(?i)readme|notes?|instructions?", sheet.title):
                        notes.append("documentation_sheet")
                    profiles.append(_profile_rows(candidate.rel_path, sheet.title, rows,
                                                  {"sheet_state": sheet.sheet_state},
                                                  sheet.max_row, notes))
            finally:
                workbook.close()
            return profiles
        except Exception as exc:
            return [TableProfile(candidate.rel_path, None,
                                 warnings=(f"parse_failed:{type(exc).__name__}",))]
    return [TableProfile(candidate.rel_path, None, warnings=("unsupported_format",))]
