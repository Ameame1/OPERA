"""Recover blocked two-hop questions using two explicit, already retrieved facts."""

from __future__ import annotations

import json
import re
import unicodedata

_EMPTY = {"", "not found", "not found in retrieved documents"}
_UNIVERSITY = (
    r"(?:University of [A-Z]\w*(?: (?!School|College|Department)[A-Z]\w*){0,4}"
    r"|[A-Z]\w*(?: [A-Z]\w*){0,4} University)"
)


def _key(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", text))


def _has(text: str, key: str) -> bool:
    return bool(key) and f" {key} " in f" {_key(text)} "


def _base(title: str) -> str:
    return _key(re.sub(r"\s*\([^()]*\)\s*$", "", title))


def _attribute(line: str, question: str) -> tuple[str, str] | None:
    """Extract only direct statements of the requested relation."""
    university = f"(?P<univ>{_UNIVERSITY})"
    if re.search(r"\b(university|college|educated|studied)\b", question):
        match = re.search(
            r"\b(?:studied(?: [a-z-]+){0,5} at|attended|educated at|major at|"
            r"graduated from|student at) (?:the )?" + university,
            line,
        )
        if match:
            return match["univ"], "education"
    if re.match(r"who employs\b|where (?:does|did) .+ work\b", question):
        match = re.search(
            r"\b(?:is|was) (?:the )?(?:[Pp]rofessor|[Dd]irector|[Rr]esearcher)"
            r"[^.;]{0,80}? at (?:the )?" + university,
            line,
        )
        if match:
            return match["univ"], "employer"
    if re.search(r"\b(nationality|citizen)\b", question):
        match = re.search(
            r"\b(?:is|was) an? ([A-Z][a-z]+(?:ese|an|ish|ic|i)) "
            r"(?:writer|author|composer|novelist|musician|poet|playwright)\b",
            line,
        )
        if match:
            return match[1], "nationality"
    if re.match(r"where did .+ die$|.+ place of death of ", question):
        match = re.search(
            r"\bdied\b[^.;]{0,90}?\bin (?:the )?"
            r"([A-Z][\w-]*(?: (?:of )?[A-Z][\w-]*){0,4}(?: (?:islands|archipelago|province|district|region|county))?)"
            r"(?= (?:on|in) \d|[.,;]|$)",
            line,
        )
        if match:
            return match[1], "death_place"
    return None


def _work(doc: dict, question: str, candidate: str) -> bool:
    title = _base(doc["title"])
    if not _has(question, title) or candidate == title:
        return False
    name = re.escape(candidate)
    if re.search(r"\b(author|wrote|written)\b", question):
        credit = r"(?:novel|book|play|written|authored|story|poem|series)"
    elif re.search(r"\b(composer|composed)\b", question):
        credit = r"(?:musical score|music|composed|score)"
    else:
        return False
    return any(
        re.search(rf"\b{credit} by {name}\b", _key(s))
        for s in doc["content"].splitlines()
    )


def _places(docs: list[dict], question: str, guess: str):
    """Check both the population and independent named location constraint."""
    if not re.match(r"(what|which) (\w+ ){0,3}(city|town)\b", question):
        return
    key = _key(guess)
    for place in docs:
        if _key(place["title"].partition(",")[0]) != key:
            continue
        for pop in re.findall(
            r"\bpopulation (?:was|of|is) (\d[\d,]+)", place["content"]
        ):
            if not _has(question, _key(pop)):
                continue
            for other in docs:
                title = _base(other["title"].partition(",")[0])
                if title == key or not _has(question, title):
                    continue
                pattern = rf"\b{re.escape(title)}\b.{{0,100}}\bin (?:the (?:city|town) of )?{re.escape(key)}\b"
                if re.search(pattern, _key(other["content"])):
                    yield guess, "population_location", place["doc_id"], other["doc_id"]


def recover(trace: dict) -> tuple[str, str, str] | None:
    """Require repeated agreement and two distinct documents in the first hop."""
    if _key(trace.get("final_answer") or "") not in _EMPTY:
        return None
    steps = trace.get("steps") or []
    if len(steps) != 2 or steps[1].get("attempts") or steps[0].get("final_answer"):
        return None
    if steps[0].get("step_id") not in steps[1].get("dependencies", []):
        return None
    question = _key(trace["question"])
    attempts = steps[0].get("attempts") or []
    if len(attempts) < 2:
        return None
    answers = []
    docs = {}
    for a in attempts:
        try:
            raw = json.loads(a.get("analysis", {}).get("raw_response"))
        except (TypeError, ValueError):
            return None
        if not isinstance(raw, dict) or raw.get("status") != "yes":
            return None
        answer = raw.get("answer")
        if not isinstance(answer, str) or _key(answer) in _EMPTY:
            return None
        answers.append(answer.strip())
        for doc in a["documents"]:
            docs[doc["doc_id"]] = doc
    if len({_key(x) for x in answers}) != 1:
        return None
    candidate = _key(answers[0])
    evidence = list(docs.values())
    proofs = set(_places(evidence, question, answers[0]))
    for work in evidence:
        if not _work(work, question, candidate):
            continue
        for bio in evidence:
            if _base(bio["title"]) != candidate:
                continue
            for line in bio["content"].splitlines():
                attr = _attribute(line, question)
                if attr:
                    proofs.add((*attr, work["doc_id"], bio["doc_id"]))
    if len({_key(a) for a, _, _, _ in proofs}) != 1:
        return None
    answer, reason, left, right = min(proofs)
    if left == right:
        return None
    return answer, reason, f"{left},{right}"
