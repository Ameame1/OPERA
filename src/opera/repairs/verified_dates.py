"""Compare dates only after linking each option to an unambiguous biography."""

from __future__ import annotations

import re
from datetime import date

from .date_compare import _base, _key, _operation

_MONTHS = (
    "january february march april may june july august september october november december"
).split()
_MONTH = r"(?:" + "|".join(_MONTHS) + ")"
_CALENDAR = re.compile(
    rf"(?:(\d{{1,2}}) ({_MONTH})|({_MONTH}) (\d{{1,2}})),? ([12]\d{{3}})\b", re.I
)
_CREDIT = re.compile(
    r"\bdirected(?:(?:,? (?:and )?)(?:written|produced|distributed|edited)){0,3}"
    r" by (?:and starring )?(?:the (?:pioneer|filmmaker) )?([^,;:()\n]+)",
    re.I,
)
_STOP = re.compile(
    r"\s+(?:starring|about|based|from|in|featuring|which|who|with|and|for|"
    r"on|as|that|while|co-written)\b|(?<=[a-z])\.\s",
)


def _credit_name(text: str) -> str:
    hit = _CREDIT.search(text)
    if not hit:
        return ""
    raw = _STOP.split(hit[1], maxsplit=1)[0].strip(' .\t"')
    suffix = hit[1][len(raw) :].strip().lower()
    if re.match(
        r"and (?!starring|featuring|written|produced|released|distributed|adapted|edited)",
        suffix,
    ):
        return ""
    if not 2 <= len(raw.split()) <= 7 or not raw[:1].isupper():
        return ""
    return raw


def _credit_for(work: str, lookup):
    rows = lookup(work)
    exact = [d for d in rows if _key(d["title"]) == _key(work)]
    if not exact and _key(work) == _base(work):
        exact = [d for d in rows if re.search(r"\([^)]*film\)$", d["title"], re.I)]
    if len({d["title"] for d in exact}) != 1:
        return None
    seen = {}
    for doc in exact:
        name = _credit_name(doc["content"])
        if name:
            seen[_key(name)] = (name, doc["doc_id"])
    if len(seen) == 1:
        return next(iter(seen.values()))
    return None


def _calendar(part: str):
    # Some corpus fragments glue the first year to the next day of the month.
    part = re.sub(
        rf"\b([12]\d{{3}})(\d{{1,2}} {_MONTH}\b)", r"\1 – \2", part, flags=re.I
    )
    if re.search(r"\b(?:or|circa|reign|active|floruit|approx)\b", part, re.I):
        return []
    points = []
    for m in _CALENDAR.finditer(part):
        try:
            points.append(
                date(
                    int(m[5]),
                    _MONTHS.index((m[2] or m[3]).lower()) + 1,
                    int(m[1] or m[4]),
                )
            )
        except ValueError:
            return []
    if len(points) != len(re.findall(r"\b[12]\d{3}\b", part)):
        return []
    if len(points) == 2 and 0 < (points[1] - points[0]).days < 126 * 366:
        return points
    if len(points) == 1 and not re.search(r"\b(?:died|death)\b", part, re.I):
        return points
    return []


def _biography(name: str, kind: str, film: bool, lookup):
    facts = {}
    title = _key(name)
    for doc in lookup(name):
        if _key(doc["title"]) != title and _key(name) != _base(name):
            continue
        if (
            film
            and _key(doc["title"]) != title
            and not re.search(
                r"\((?:film |television )?(?:director|producer|filmmaker)\)$",
                doc["title"],
                re.I,
            )
        ):
            continue
        text = doc["content"]
        for match in re.finditer(r"\(([^()]{4,148})\)", text[:300]):
            lead = text[: match.start()]
            # The dates must introduce this page's subject, not a relative,
            # film title or another person mentioned later in the article.
            if len(lead) > 120 or not re.match(
                r"\s*,?\s*(?:is|was|were|became)\b", text[match.end() :], re.I
            ):
                continue
            words = _key(lead).split()
            tokens = _base(name).split()
            if (
                not tokens
                or not words
                or tokens[-1] not in words
                or not (tokens[0] in words or words[0][0] == tokens[0][0])
            ):
                continue
            if re.search(
                r"\b(?:married|wife|husband|son|daughter|played|portrayed|children)\b",
                lead,
                re.I,
            ):
                continue
            if film and not re.search(
                r"\b(?:film|director|directors|filmmaker|cinema|actor)\b", text, re.I
            ):
                continue
            dates = _calendar(match[1])
            if not dates or (kind != "birth" and len(dates) != 2):
                continue
            value = dates[0] if kind == "birth" else dates[-1]
            if kind == "life":
                value = (dates[1] - dates[0]).days
            facts[value] = doc["doc_id"]
    return next(iter(facts.items())) if len(facts) == 1 else None


def recover(trace: dict, lookup):
    """Verify the two dates from exact page lookups and return one whole option."""
    prefix, comma, tail = trace["question"].strip().removesuffix("?").partition(",")
    if not comma or not re.match(r"^(?:who|which|what)\b", prefix, re.I):
        return None
    choices = [v.strip().strip('"“”') for v in re.split(r"\s+or\s+", tail, flags=re.I)]
    if len(choices) != 2 or not all(choices) or _base(choices[0]) == _base(choices[1]):
        return None
    op = _operation(prefix)
    film = bool(re.search(r"\b(?:film|movie)\b", prefix, re.I))
    if not op or (film and not re.search(r"\bdirector\b", prefix, re.I)):
        return None
    if not film and not re.match(r"^who\b", prefix, re.I):
        return None
    if re.search(
        r"\b(?:parent|spouse|mother|father|wife|husband|brother|sister|son|daughter)\b",
        prefix,
        re.I,
    ):
        return None
    dates, ids = [], []
    kind, direction = op
    for name in choices:
        if film:
            credit = _credit_for(name, lookup)
            if not credit:
                return None
            name, doc = credit
            ids.append(doc)
        point = _biography(name, kind, film, lookup)
        if point is None:
            return None
        dates.append(point[0])
        ids.append(point[1])
    if dates[0] == dates[1]:
        return None
    answer = choices[int((dates[1] > dates[0]) == (direction == 1))]
    if _key(answer) == _key(trace["final_answer"]):
        return None
    return answer, "verified_" + kind, ids
