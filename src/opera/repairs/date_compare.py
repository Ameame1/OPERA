"""Resolve binary date comparisons from title-bound evidence in OPERA traces."""

from __future__ import annotations

import re
import unicodedata


def _key(name: str) -> str:
    name = unicodedata.normalize("NFKC", name).casefold()
    return " ".join(re.findall(r"\w+", name.replace("’", "").replace("'", "")))


def _base(name: str) -> str:
    return _key(re.sub(r"\s*\([^()]+\)\s*$", "", name))


def _contains(text: str, key: str) -> bool:
    return bool(key) and f" {key} " in f" {_key(text)} "


def _matches(title: str, name: str) -> bool:
    if _key(title) == _key(name):
        return True
    if _key(name) != _base(name) and _key(title) != _base(title):
        return False
    return bool(_base(name)) and _base(title) == _base(name)


def _operation(prefix: str) -> tuple[str, int] | None:
    """An increasing order selects the later year or longer lifespan."""
    s = _key(prefix)
    birth = bool(re.search(r"\b(birth|born|younger|older)\b", s))
    death = bool(re.search(r"\b(death|died)\b", s))
    life = bool(re.search(r"\blived longer\b", s))
    if sum((birth, death, life)) != 1:
        return None
    if life:
        return "life", 1
    early = bool(re.search(r"\b(earlier|first|older)\b", s))
    late = bool(re.search(r"\b(later|younger)\b", s))
    if early == late:
        return None
    return ("birth" if birth else "death", 1 if late else -1)


def _years(text: str, kind: str) -> set[int]:
    """Use lead biographical parentheses, never the first year in free prose."""
    results = set()
    for match in re.finditer(r"\(([^()]{3,148})\)", text[:220]):
        prefix = text[: match.start()]
        if re.search(
            r"\b(?:wife|father|husband|mother|son|daughter|brother|sister|married|portrayed|played|served|appointed)\b",
            prefix,
            re.I,
        ):
            break
        part = match[1]
        if re.search(r"\b(active|floruit|reign|term|circa|approx|or)\b", part, re.I):
            continue
        years = list(re.finditer(r"\b[12]\d{3}\b", part))
        if len(years) == 1 and kind == "birth" and re.search(r"\bborn\b", part, re.I):
            results.add(int(years[0].group()))
        if len(years) != 2:
            continue
        start, end = years
        if not re.search(r"[‐‑–—−-]", part[start.end() : end.start()]):
            continue
        b, d = int(start.group()), int(end.group())
        if 0 < d - b <= 125:
            results.add({"birth": b, "death": d, "life": d - b}[kind])
    return results


def _credit(role: str, name: str, text: str) -> bool:
    """Distinguish an explicit credit from a cast member in the same article."""
    if not _base(name):
        return False
    job = {
        "director": "directed",
        "producer": "produced",
        "composer": "composed",
        "author": "written|authored",
        "writer": "written",
    }[role]
    person = re.escape(_base(name))
    extra = (
        r"(?: (?:and |co )?(?:written|produced|directed|enacted|edited|composed)){0,3}"
    )
    title = rf"{role}(?: and (?:cinematographer|writer|producer|editor))?"
    return bool(
        re.search(
            rf"\b(?:(?:{job}){extra} by|{title}(?: was| is)?) {person}\b", _key(text)
        )
    )


def _ambiguous_work(choice: str, docs: list[dict]) -> bool:
    if _key(choice) != _base(choice):
        return False
    titles = {
        _key(d["title"])
        for d in docs
        if _matches(d["title"], choice)
        and re.search(r"\(.*film.*\)$", d["title"], re.I)
    }
    if any(_key(d["title"]) == _key(choice) for d in docs):
        titles.add(_key(choice))
    return len(titles) > 1


def _subject(
    choice: str, other: str, role: str, steps: list[dict], docs: list[dict]
) -> str:
    """Link an option to a resolved person, requiring support in that work's page."""
    role_patterns = {
        "director": r"direct(?:or|ed)",
        "author": r"author(?:ed)?|wrote|written",
        "writer": r"writer|wrote|written",
        "producer": r"produc(?:er|ed)",
        "composer": r"compos(?:er|ed)",
    }
    pattern = rf"\b(?:{role_patterns[role]})\b"
    if _ambiguous_work(choice, docs):
        return ""
    names = {}
    for s in steps:
        if s.get("status", "completed") != "completed":
            continue
        sub = (s.get("subgoal") or s.get("filled_subgoal") or "").split("?")[0]
        answer = (s.get("final_answer") or "").strip()
        if (
            not answer
            or not re.search(pattern, sub, re.I)
            or not _contains(sub, _base(choice))
            or _contains(sub, _base(other))
        ):
            continue
        if any(
            _matches(d["title"], choice) and _credit(role, answer, d["content"])
            for d in docs
        ):
            names[_key(answer)] = answer
    return next(iter(names.values())) if len(names) == 1 else ""


def correct_dates(question: str, trace: dict) -> str:
    """Return the supported original option, or an empty string to abstain."""
    prefix, comma, targets = question.strip().removesuffix("?").partition(",")
    if not comma or not re.match(r"^(who|what|which)\b", prefix, re.I):
        return ""
    op = _operation(prefix)
    choices = [
        x.strip().strip('"“”') for x in re.split(r"\s+or\s+", targets, flags=re.I)
    ]
    if not op or len(choices) != 2 or not all(map(_base, choices)):
        return ""
    if _base(choices[0]) == _base(choices[1]):
        return ""
    kind, direction = op
    steps = trace.get("steps") or []
    docs = [
        doc
        for step in steps
        for attempt in (step.get("attempts") or [])
        for doc in (attempt.get("documents") or [])
        if doc.get("title") and doc.get("content")
    ]
    roles = set(
        re.findall(r"\b(director|author|writer|producer|composer)\b", prefix.lower())
    )
    if len(roles) > 1 or re.search(
        r"\b(?:mother|father|son|daughter|spouse|wife|husband|parent|brother|sister)\b",
        prefix,
        re.I,
    ):
        return ""
    people = choices
    if roles:
        role = next(iter(roles))
        people = [
            _subject(c, choices[1 - i], role, steps, docs)
            for i, c in enumerate(choices)
        ]
    if not all(people) or _base(people[0]) == _base(people[1]):
        return ""
    values = []
    for name in people:
        ys = set()
        for doc in docs:
            if _matches(doc["title"], name):
                ys.update(_years(doc["content"], kind))
        if len(ys) != 1:
            return ""
        values.append(next(iter(ys)))
    # Durations calculated from years alone have an uncertainty of up to a year each.
    if abs(values[0] - values[1]) <= (1 if kind == "life" else 0):
        return ""
    return choices[int(direction * values[1] > direction * values[0])]
