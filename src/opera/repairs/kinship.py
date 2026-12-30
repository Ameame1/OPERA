"""Conservative parent repair using the final trace and optional title lookup.

No labels or question-specific rules. The title lookup is only used to
obtain an exact page for a two-relation path anchored in the original question.
"""

from __future__ import annotations

import re
from collections import defaultdict
from opera.repairs.date_compare import _key
from opera.utils import extract_json

_ROLE = r"(?:(?:paternal|maternal) grand)?(?:father|mother)(?:-in-law)?"
_SUBJECT = re.compile(r"^who (?:is|was) (?:the )?(" + _ROLE + r") of (.+?)\??$", re.I)
_REVERSE = re.compile(r"^who (?:is|was) (.+?)['’]s (" + _ROLE + r")\??$", re.I)
_BIRTH = re.compile(r"\b(?:sons?|daughter|child|children)(?: and heir)? of\s+", re.I)
_MALE = re.compile(
    r"\b(duke|lord|marquess|king|emperor|count|prince|baron|sir|earl|"
    r"baronet|archduke|viscount|margrave|knight|father)\b",
    re.I,
)
_FEMALE = re.compile(
    r"\b(duchess|lady|marchioness|queen|empress|countess|princess|baroness|"
    r"archduchess|viscountess|margravine|mother)\b",
    re.I,
)
_FRAGMENT = re.compile(
    r"^(?:he|she|it|his|her|they|this|that) (?:is|was|were|became)(?: the| a)?$", re.I
)


def _parse(text):
    text = text.strip().split("?", 1)[0]
    if m := _SUBJECT.fullmatch(text):
        return m[1].lower(), m[2]
    if m := _REVERSE.fullmatch(text):
        return m[2].lower(), m[1]
    return "", ""


def _candidates(step):
    for attempt in step.get("attempts", []):
        result = attempt.get("analysis") or {}
        try:
            response = extract_json(result.get("raw_response") or "")
        except (ValueError, TypeError):
            continue
        if not isinstance(response, dict) or response.get("status") != "yes":
            continue
        val = response.get("answer")
        if not isinstance(val, str) or not val or len(val) > 120:
            continue
        yield val.strip(), result, attempt.get("documents", [])


def _source(d):
    return [d["doc_id"]] + list((d.get("metadata") or {}).get("same_title_ids", []))


def _normalize_page(d):
    return d["content"].replace("- ", "-").replace("’", "'")


def _extract(text):
    """Read a biographical name, keeping titles but dropping relative clauses."""
    text = re.sub(r"^(?:the former |the heiress |née )", "", text.strip())
    text = re.split(
        r"\s*(?:\(|\bwho\b|\bwith whom\b|\bfrom her\b|\bby his\b|"
        r"\bby her\b|\band\b|,\s+(?=[a-z]))",
        text,
        maxsplit=1,
    )[0].strip(" ,.;")
    if not text or not text[0].isupper() or len(text) > 100:
        return ""
    if _FRAGMENT.match(text) or re.search(
        r"\b(?:who|he|she|him|her|his|daughter|son|sister|brother|was|"
        r"is|married|became|born|died|previous|later)\b",
        text,
        re.I,
    ):
        return ""
    return text


def _parents(d, role):
    """Read a child-of clause using explicit family or title cues."""
    name = _key(d["title"])
    for raw in re.split(r"[.!?;]\s+|\n+", _normalize_page(d)):
        raw = re.sub(r"\([^()]*?\)", " ", raw)
        m = _BIRTH.search(raw)
        if not m:
            continue
        before = _key(raw[: m.start()])
        if re.search(
            r"\b(?:wife|marriage|married|husband|sibling|uncle|"
            r"aunt|brother|sister|his father|her father|his mother|"
            r"her mother|grandson|granddaughter|their)\b",
            before,
        ):
            continue
        if not re.search(r"\b(?:was|is)\b", before):
            continue
        if not (
            re.match(r"^(?:he|she|was|is|born|\d+|the)\b", before)
            or set(before.split()) & set(name.split()) - {"of", "and", "the"}
        ):
            continue
        # Separate a spouse from other subordinate clauses in the same sentence.
        tail = raw[m.end() :]
        first = _extract(tail)
        if not first or _key(first) == name or _FEMALE.search(first):
            continue
        wife = re.search(r"\b(?:by|and) his (?:\w+ )?wife,?\s+", tail, re.I)
        pair = re.search(r"\s+and\s+", tail)
        second = _extract(
            tail[wife.end() :] if wife else tail[pair.end() :] if pair else ""
        )
        marked = bool(wife or _MALE.search(first) or _FEMALE.search(second))
        if role == "father" and marked:
            yield first
        elif role == "mother" and second and marked and not _MALE.search(second):
            yield second


def _edge(docs, role):
    names = {}
    for d in docs:
        for parent in _parents(d, role):
            names.setdefault(_key(parent), (parent, _source(d)))
    if len(names) == 1:
        return next(iter(names.values()))
    return None


def _direct(steps, who, role):
    """Recover a rejected proposal by a directed parent statement."""
    found = {}
    last = steps[-1]
    k = _key(who)
    # A single given name cannot bind a parent. Require a longer article
    # title explicitly mentioned in the preceding attempt.
    if len(k.split()) == 1:
        mentions = {
            _key(d["title"])
            for a in last["attempts"]
            for d in a["documents"]
            if _key(d["title"]).startswith(k + " ")
        }
        earlier = [
            " " + _key(d["content"]) + " "
            for s in steps[:-1]
            for a in s["attempts"]
            for d in a["documents"]
        ]
        options = {m for m in mentions if any(" " + m + " " in e for e in earlier)}
        if len(options) != 1:
            return None
        k = next(iter(options))
    pronoun = "she" if role == "mother" else "he"
    for answer, result, docs in _candidates(last):
        if not _key(answer) or _key(answer) == k:
            continue
        if result.get("status") == "yes" and answer == result.get("answer"):
            continue
        for d in docs:
            if _key(d["title"]) != _key(answer):
                continue
            for sentence in re.split(r"[.!?;]\s+|\n+", _normalize_page(d)):
                test = _key(sentence)
                pattern = (
                    rf"^(?:{pronoun}|{re.escape(_key(answer))}) "
                    rf"(?:is|was) (?:the )?{role} of {re.escape(k)}\b"
                )
                if re.match(pattern + r"(?:$| (?:who|and|the|in|born|an|a)\b)", test):
                    found.setdefault(_key(answer), (answer, _source(d)))
    if len(found) == 1:
        return next(iter(found.values()))
    return None


def _two_edges(kind, target, lookup):
    if not kind.startswith(("maternal", "paternal")):
        return None

    def documents(name):
        return [d for d in lookup(name) if _key(d["title"]) == _key(name)]

    first_role = "mother" if kind.startswith("maternal") else "father"
    role = "mother" if "mother" in kind else "father"
    start = _edge(documents(target), first_role)
    if not start:
        return None
    bridge, first_docs = start
    if _key(bridge) == _key(target):
        return None
    end = _edge(documents(bridge), role)
    if not end:
        return None
    answer, last_docs = end
    if _key(answer) in {_key(bridge), _key(target)}:
        return None
    return answer, bridge, first_docs + last_docs


def solve_family(question, lookup):
    """Resolve two explicit grandparent edges from article titles alone."""
    result = _two_edges(*_parse(question), lookup)
    if result:
        answer, bridge, docs = result
        return answer, f"Two explicit parent relations via {bridge}", docs
    return None


def recover(trace, lookup=None):
    """Return (answer, explanation, source IDs), or None when unsupported."""
    steps = trace.get("steps", [])
    if not 1 <= len(steps) <= 2:
        return None
    kind, target = _parse(trace["question"])
    if not kind or not target:
        return None
    role = "mother" if "mother" in kind else "father"
    last = steps[-1]
    baseline = trace.get("final_answer", "")
    if not isinstance(baseline, str):
        return None
    uncertain = (
        last.get("status") == "failed"
        or _FRAGMENT.fullmatch(last.get("final_answer") or "")
        or _FRAGMENT.fullmatch(baseline)
    )
    last_kind, child = _parse(last.get("filled_subgoal", ""))
    compound = kind.startswith(("maternal", "paternal")) or kind.endswith("-in-law")
    linked = (
        len(steps) == 2
        and _key(child) == _key(steps[0].get("final_answer") or "")
        and _key(child) != _key(target)
    )
    if (
        uncertain
        and last_kind == role
        and child
        and "[" not in child
        and (not compound or linked)
    ):
        direct = _direct(steps, child, role)
        if direct and _key(direct[0]) != _key(baseline):
            return (
                direct[0],
                "Rejected parent supported by the parent's biography",
                direct[1],
            )
    if not kind.startswith(("maternal", "paternal")) or len(steps) != 2:
        return None
    first = steps[0]
    raw_bridge = first.get("final_answer", "")
    available = defaultdict(list)
    for step in steps:
        for a in step.get("attempts", []):
            for d in a.get("documents", []):
                available[_key(d["title"])].append(d)

    def documents(name):
        key = _key(name)
        rows = list(available.get(key, ()))
        if lookup is not None:
            rows += lookup(name)
        return rows

    # The original question anchors both edges, even if the generated plan
    # skipped or added a generation. Never use the bridge as a final answer.
    checked = _two_edges(kind, target, documents)
    if not checked:
        return None
    answer, bridge, sources = checked
    if _key(answer) == _key(baseline):
        return None
    # Keep successful existing answers that differ only in specificity.
    if (
        _key(baseline)
        and (
            _key(answer).startswith(_key(baseline) + " ")
            or _key(baseline).startswith(_key(answer) + " ")
        )
        and not uncertain
    ):
        return None
    overlap = _key(raw_bridge)
    if (
        not uncertain
        and overlap
        and not (
            overlap == _key(target)
            or overlap == _key(bridge)
            or _key(bridge).startswith(overlap + " ")
            or last_kind != role
            or _FRAGMENT.fullmatch(raw_bridge)
        )
    ):
        return None
    return (answer, f"Two explicit parent relations via {bridge}", sources)
