"""Restore explicitly stated ordinal titles or patronymics on parent answers."""

from __future__ import annotations

import re

_REL = re.compile(r"(?:father|mother|parent)\s+of\s+([^?]+)", re.IGNORECASE)
_TITLE = (
    r",\s+\d+(?:st|nd|rd|th)\s+"
    r"(?:Baronet|(?:Duke|Duchess|Earl|Prince|Princess|Count|Countess|Marquess|"
    r"Marquis|Baron|Baroness|Viscount|Viscountess)"
    r"(?:\s+(?:of|di|de|du|von))?\s+[A-ZÀ-Þ][^,;.!?()\n]*?)"
)
_PATRONYMIC = r"\s+(?:mac|Mac|ua|Ua|ibn|bin|bint)\s+[A-ZÀ-Þ][\w’'-]+"
_BOUNDARY = r"(?=\s*(?:$|[,;.!?()\n]|\band\b|\bwho\b))"


def _normalize(text: str) -> str:
    return " ".join(text.strip(" ?").casefold().split())


def recover(trace: dict, lookup):
    """Use an unambiguous full form in a completed parent's own evidence."""
    question = trace["question"]
    pred = (trace.get("final_answer") or "").strip()
    if not re.match(r"^who\b", question.strip(), re.IGNORECASE) or not re.search(
        r"\b(?:grand)?(?:father|mother|parent)\b", question, re.IGNORECASE
    ):
        return None
    if not 2 <= len(pred.split()) <= 5 or "," in pred or not pred[0].isupper():
        return None
    pattern = re.compile(
        r"\b(?:son|daughter|child)\s+of\s+("
        + re.escape(pred)
        + r"(?:"
        + _TITLE
        + r"|"
        + _PATRONYMIC
        + r"))"
        + _BOUNDARY
    )
    candidates = {}
    steps = trace.get("steps") or []
    if not steps:
        return None
    step = steps[-1]
    if step.get("status") != "completed" or not step.get("attempts"):
        return None
    if _normalize(step.get("final_answer") or "") != _normalize(pred):
        return None
    target = _REL.search(step.get("filled_subgoal") or "")
    if not target:
        return None
    for doc in step["attempts"][-1].get("documents") or []:
        if _normalize(doc.get("title") or "") != _normalize(target[1]):
            continue
        passage = re.sub(r"-\s+", "-", doc.get("content") or "")
        for m in pattern.finditer(passage):
            value = m[1].strip()
            if len(value.split()) - len(pred.split()) <= 8:
                candidates[value] = doc["doc_id"]
    if len(candidates) != 1:
        return None
    value, source = candidates.popitem()
    # Use an attested English title only when the source name and ordinal agree.
    english = re.sub(r" (?:di|de|du|von) ", " of ", value)
    titles = {
        item["title"]: item["doc_id"]
        for key in sorted({value, english})
        for item in lookup(key)
        if _normalize(item["title"]) == _normalize(key)
    }
    if len(titles) == 1:
        full, page = titles.popitem()
        return full, "full_parent_name", [source, page]
    return None
