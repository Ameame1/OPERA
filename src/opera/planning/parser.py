"""Validate the structure and dependencies of a JSON plan."""

import json
import re

_REF = re.compile(
    r"\[\s*[^\s\[\]](?:[^\[\]\r\n]*?)\s+from\s+step\s+([1-9][0-9]*)\s*\]",
    re.IGNORECASE,
)
_FENCE = re.compile(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", re.IGNORECASE | re.DOTALL)


def _unique(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key")
        result[key] = value
    return result


def _invalid_constant(_: str) -> None:
    raise ValueError("Invalid JSON number")


def _decode(text: str) -> object:
    if not isinstance(text, str):
        return None
    text = text.strip()
    fence = _FENCE.fullmatch(text)
    if fence:
        text = fence.group(1)
    try:
        return json.loads(
            text, object_pairs_hook=_unique, parse_constant=_invalid_constant
        )
    except (ValueError, RecursionError):
        return None


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _valid_plan(plan: object) -> bool:
    if not isinstance(plan, list) or not plan:
        return False
    for pos, step in enumerate(plan, start=1):
        if not isinstance(step, dict):
            return False
        step_id = step.get("subgoal_id")
        goal = step.get("subgoal")
        deps = step.get("dependencies")
        if type(step_id) is not int or step_id != pos or not _nonempty(goal):
            return False
        if not isinstance(deps, list) or any(
            type(dep) is not int or not 1 <= dep < pos for dep in deps
        ):
            return False
        if len(deps) != len(set(deps)):
            return False
        if set(_REF.findall(goal)) != {str(dep) for dep in deps}:
            return False
        if re.search(r"[\[\]]", _REF.sub("", goal)):
            return False
    return True


def parse_plan(text: str) -> list[dict]:
    """Return a validated one-based plan or an empty list."""
    plan = _decode(text)
    return plan if _valid_plan(plan) else []
