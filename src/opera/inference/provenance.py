"""Check explicitly required publishers against a complete, closed source catalog."""

from __future__ import annotations

from dataclasses import dataclass
import re
import calendar
import unicodedata

# Match attributed reporting, not arbitrary named entities in subjects or locations.
_NAME = r"[A-Z][\w.&-]*(?:[ \t]+[A-Z][\w.&-]*){0,7}"
_QUOTES = r"""["'“”‘’]*"""
_PRE = re.compile(
    r"\b(?i:(?:reports?|reporting|reported|articles?|coverage|pieces?|stories|story|publications?|news)\s+(?:by|from|in))\s+"
    r"(?:(?:both|either)\s+)?(?:an?\s+|the\s+)?"
    + _QUOTES
    + rf"(?P<name>{_NAME})"
    + _QUOTES
    + r"(?:\s+(?:and|or)\s+(?:(?:an?|the)\s+)?"
    + _QUOTES
    + rf"(?P<other>{_NAME}))?"
)
_POST = re.compile(
    r"\b(?:(?:an?|the)\s+)?"
    + _QUOTES
    + rf"(?P<name>{_NAME})"
    + _QUOTES
    + r"(?:['’]?s)?\s+(?i:articles?|report|reports|coverage|reporting|pieces?|news story|publication|stories|story)\b"
)


def key(text):
    s = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[^a-z0-9]", "", re.sub(r"^(?:the|an?)\s+", "", s))


def requested(question):
    q = question.replace("’s", "'s")
    candidates = []
    for pat in (_PRE, _POST):
        for m in pat.finditer(q):
            for name in m.groupdict().values():
                if not name:
                    continue
                name = re.sub(
                    r"^(?:What|Did|Does|Is|Was|Have|Has|Do|Which|Can|How|Are|Were|In|According|From|Considering|The)\s+",
                    "",
                    name,
                ).rstrip(".")
                if name in calendar.month_name or name in calendar.day_name:
                    continue
                if (
                    m.string[m.end("name") : m.end("name") + 1] in ("'", '"')
                    and m.string[m.start("name") - 1 : m.start("name")]
                    not in ("'", '"')
                    and not m.string[m.end("name") :].startswith("'s")
                ):
                    continue
                if not name or key(name) in {
                    "",
                    "both",
                    "did",
                    "does",
                    "what",
                    "which",
                    "when",
                    "where",
                    "was",
                    "is",
                    "have",
                    "has",
                    "this",
                    "these",
                    "one",
                    "two",
                    "according",
                    "in",
                    "on",
                    "news",
                    "other",
                    "considering",
                    "are",
                    "were",
                    "from",
                    "can",
                    "how",
                    "who",
                    "its",
                    "as",
                    "and",
                    "a",
                    "an",
                    "the",
                }:
                    continue
                candidates.append(name)
    return tuple(dict.fromkeys(candidates))


@dataclass(frozen=True)
class PublisherIndex:
    keys: frozenset[str]

    @classmethod
    def from_catalog(cls, records, *, expected_size):
        names = set()
        total = 0
        for r in records:
            publisher = r.get("source")
            if not isinstance(publisher, str) or not key(publisher):
                raise ValueError("Need a publisher for every document")
            total += 1
            names.add(key(publisher))
            names.add(key(re.split(r"\s+[|–-]\s+", publisher)[0]))
        if not total or total != expected_size:
            raise ValueError("Incomplete publisher catalog")
        return cls(frozenset(names))

    def missing(self, question):
        return [p for p in requested(question) if not self.has(p)]

    def has(self, publisher):
        candidate = key(publisher)
        return any(
            candidate == k
            or (min(len(candidate), len(k)) >= 3 and (candidate in k or k in candidate))
            for k in self.keys
        )


def check_sources(question, *, index, fallback):
    """Use only when an explicitly named publisher is required in a closed corpus."""
    absent = index.missing(question)
    return dict(
        final_answer="Insufficient information." if absent else fallback, missing=absent
    )
