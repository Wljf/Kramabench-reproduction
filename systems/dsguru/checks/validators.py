"""Pure, evidence-based checks of DS-Guru's plan and answer contracts."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .schemas import CheckFinding, OutputContract

_WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4,
                 "five": 5, "six": 6, "seven": 7, "eight": 8}


def _finding(check_id: str, status: str, observed: dict[str, Any], message: str) -> CheckFinding:
    return CheckFinding(check_id, status, observed, message)


def derive_contract(query: str) -> OutputContract:
    """Infer only explicit answer-shape evidence from the question text.

    Unknown is preferable to importing the benchmark answer type or guessing.
    """
    lower = query.lower()
    decimal_match = re.search(r"(?:round(?:ed)?\s+(?:the\s+\w+\s+)?(?:result\s+)?to|to)\s+"
                              r"(\d+|one|two|three|four|five|six|seven|eight)\s+decimal places?", lower)
    decimals = None
    if decimal_match:
        token = decimal_match.group(1)
        decimals = int(token) if token.isdigit() else _WORD_NUMBERS[token]
    kind = "unknown"
    evidence = ""
    allowed = None
    only_match = re.search(r"answer\s+(?:with\s+)?(?:\*\*)?only(?:\*\*)?\s+"
                           r"['\"]([^'\"]+)['\"]\s+or\s+['\"]([^'\"]+)['\"]", query, re.I)
    if only_match:
        kind, evidence = "string", only_match.group(0)
        allowed = (only_match.group(1), only_match.group(2))
    else:
        patterns = (
            ("list", r"(?:answer|report|return|give|provide)\s+(?:in|as)\s+a\s+list|"
                     r"(?:list\s+of|(?:which|what)\s+(?:years|states|files|values)\b|"
                     r"what\s+(?:are|were)\s+the\s+(?:years|states|files|values|histological grades)\b|"
                     r"(?:a\s+)?pair\s+of\s+numbers)"),
            ("number", r"(?:correlation coefficient|what is the correlation|how many|"
                       r"what is the (?:ratio|percentage|proportion|mean|median|maximum|minimum|average)\b)"),
            ("string", r"(?:which\s+(?:region|state|city|file|category)|"
                       r"what\s+(?:region|state|city|file|category)|answer\s+with\s+only)"),
        )
        for candidate_kind, pattern in patterns:
            match = re.search(pattern, lower)
            if match:
                kind, evidence = candidate_kind, match.group(0)
                break
    unit = "%" if re.search(r"percent|percentage|%", lower) else None
    return OutputContract(kind, decimals, unit, allowed, evidence)


def validate_plan_json(plan_text: str) -> list[CheckFinding]:
    """Validate the JSON array DS-Guru expects before process_response."""
    try:
        value = json.loads(plan_text)
    except (json.JSONDecodeError, TypeError) as exc:
        return [_finding("plan_json", "fail", {"error": str(exc)}, "Plan is not valid JSON")]
    if not isinstance(value, list) or not value:
        return [_finding("plan_shape", "fail", {"type": type(value).__name__},
                         "Plan must be a nonempty array of step objects")]
    if not all(isinstance(item, dict) for item in value):
        return [_finding("plan_items", "fail", {"types": [type(item).__name__ for item in value]},
                         "Every plan step must be an object")]
    ids = [item.get("id") for item in value]
    if ids.count("main-task") != 1 or len(ids) != len(set(ids)):
        return [_finding("plan_ids", "fail", {"ids": ids},
                         "Plan must contain exactly one main-task and unique step IDs")]
    return [_finding("plan_json", "pass", {"step_ids": ids}, "Plan structure is valid")]


def validate_stdout(stdout: str, contract: OutputContract) -> list[CheckFinding]:
    """Require a single JSON object with main-task; no answer is inferred from prose."""
    try:
        value = json.loads(stdout)
    except (json.JSONDecodeError, TypeError) as exc:
        return [_finding("stdout_json", "fail", {"error": str(exc), "prefix": str(stdout)[:120]},
                         "Stdout must be one JSON value without leading warnings or prose")]
    if not isinstance(value, dict):
        return [_finding("stdout_shape", "fail", {"type": type(value).__name__},
                         "Stdout must be a JSON object")]
    if "main-task" not in value:
        return [_finding("stdout_main_task", "fail", {"keys": list(value)[:20]},
                         "Stdout is missing main-task")]
    return [_finding("stdout_json", "pass", {"keys": list(value)[:20]}, "Stdout structure is valid"),
            *validate_answer(value["main-task"], contract)]


def validate_answer(answer: object, contract: OutputContract) -> list[CheckFinding]:
    """Check shape and explicit constraints, not factual correctness."""
    kind = contract.expected_kind
    if kind == "unknown":
        return [_finding("answer_type", "unknown", {"observed_type": type(answer).__name__},
                         "Question does not establish a unique output type")]
    matches = {
        "number": isinstance(answer, (int, float)) and not isinstance(answer, bool),
        "string": isinstance(answer, str),
        "list": isinstance(answer, list),
        "object": isinstance(answer, dict),
    }
    if not matches[kind]:
        return [_finding("answer_type", "fail", {"expected": kind,
                                                   "observed_type": type(answer).__name__},
                         f"Expected {kind} answer")]
    findings = [_finding("answer_type", "pass", {"kind": kind}, "Answer type matches the question")]
    if kind == "number" and not math.isfinite(answer):
        findings.append(_finding("answer_finite", "fail", {"value": str(answer)},
                                 "Numeric answer must be finite"))
    if kind == "string" and contract.allowed_values is not None:
        if answer.strip() not in contract.allowed_values:
            findings.append(_finding("answer_allowed", "fail", {"allowed": contract.allowed_values,
                                                                  "observed": answer[:100]},
                                     "Answer is outside the explicitly permitted values"))
    if kind == "number" and contract.decimals is not None and math.isfinite(answer):
        rounded = round(answer, contract.decimals)
        if not math.isclose(answer, rounded, rel_tol=0, abs_tol=10 ** (-contract.decimals - 8)):
            findings.append(_finding("answer_decimals", "warn", {"requested": contract.decimals,
                                                                   "observed": answer},
                                     "Answer may not be rounded to the requested places"))
    return findings
