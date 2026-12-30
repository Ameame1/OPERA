"""Conservatively recover a missing birthplace from the final hop's evidence."""

from __future__ import annotations

import json
import re
import unicodedata

_NOT_FOUND = {"", "not found", "not found in retrieved documents"}
_TARGETS = (
    r"where was (.+?) born",
    r"what (?:is|was) the (?:place of birth|birthplace) of (.+)",
    r"what (?:is|was) (.+?)(?:'s|’s) (?:place of birth|birthplace)",
)


def _key(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", normalized))


def _target(question: str) -> str:
    for pattern in _TARGETS:
        match = re.fullmatch(
            pattern, question.strip().rstrip("?. "), flags=re.IGNORECASE
        )
        if match:
            return _key(match.group(1))
    return ""


def _linked(title: str, target: str, question: str) -> bool:
    if _key(title) == target:
        return True
    # For shortened royal titles require the territory or other named qualifier
    # to be present in the original question, not just a shared ordinal.
    short, sep, suffix = title.partition(",")
    if not sep or _key(short) != target:
        return False
    territory = re.search(r"\bof\s+(.+)$", suffix, flags=re.IGNORECASE)
    return bool(
        territory
        and len(_key(territory.group(1))) >= 4
        and f" {_key(territory.group(1))} " in f" {_key(question)} "
    )


def _why(line: str, target: str, answer: str) -> str:
    key = _key(line)
    location = _key(answer)
    surname = target.split()[-1]
    if key.startswith(f"a native of {location} ") and surname in key.split()[:15]:
        return "birth_native"
    # A lifetime's first half must explicitly identify the proposed place.
    # Disallow places mentioned elsewhere, including the death date half.
    for match in re.finditer(r"\(([^()]{3,150})\)", line[:300]):
        intro = _key(line[: match.start()]).split()
        if not set(target.split()).issubset(intro):
            continue
        half = re.split(r"[–—]|\s+-\s+", match.group(1), maxsplit=1)
        if len(half) != 2 or not re.search(r"\b\d{3,4}\b", half[1]):
            continue
        birthplace = re.search(r"\b\d{3,4}\s*,\s*([^,]+)", half[0])
        if birthplace and _key(birthplace.group(1)) == location:
            return "birth_chronology"
    return ""


def recover(trace: dict) -> tuple[str, str, str] | None:
    """Return answer, evidence type and document ID only for explicit abstentions."""
    if _key(str(trace.get("final_answer") or "")) not in _NOT_FOUND:
        return None
    question = trace.get("question") or ""
    steps = trace.get("steps") or []
    if not steps or not _target(question):
        return None
    last = steps[-1]
    target = _target(last.get("filled_subgoal", ""))
    if not target or not last.get("attempts") or last.get("final_answer"):
        return None
    answers = []
    proofs = set()
    for attempt in last["attempts"]:
        analysis = attempt.get("analysis") or {}
        try:
            raw = json.loads(analysis.get("raw_response") or "")
        except (TypeError, ValueError):
            return None
        if not isinstance(raw, dict) or raw.get("status") != "yes":
            return None
        answer = raw.get("answer")
        if not isinstance(answer, str) or _key(answer) in _NOT_FOUND:
            return None
        answers.append(answer.strip())
        for doc in attempt.get("documents") or []:
            if not doc.get("doc_id") or not _linked(doc["title"], target, question):
                continue
            for line in doc["content"].splitlines():
                why = _why(line, target, answer)
                if why:
                    proofs.add((why, str(doc["doc_id"])))
    if len(answers) < 2 or len({_key(a) for a in answers}) != 1 or not proofs:
        return None
    return answers[0], *min(proofs)
