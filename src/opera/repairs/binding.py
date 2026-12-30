"""Keep a supported answer when a mention is resolved by the article title.

A Wikipedia sentence can use a pronoun, a given name or a regnal title. Each
exception below requires the model to have proposed a nonempty answer and the
same evidence unit to contain that answer and the requested relation.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from opera.pipeline import OperaPipeline

PARENT = re.compile(r"\b(father|mother|parent)\s+of\s+(.+)", re.I)
WORK = re.compile(
    r"\b(?:wrote|authored|composed|(?:writer|author|composer|songwriter) of)\s+(?:the )?(?:(?:song|book|novel|film|movie) )?(.+)",
    re.I,
)
MARRIAGE = re.compile(r"\b(?:wife|husband|spouse) of (.+)", re.I)
WRITTEN = re.compile(
    r"\b(?:wrote|written|writer|author|composer|songwriter|composed|penned)\b"
)
MARRIED = re.compile(r"\b(?:married|wife|husband|spouse|widow|widower)\b")


@lru_cache(maxsize=16384)
def norm(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text.casefold())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", plain))


def main_question(text: str) -> str:
    return text.split("?", 1)[0].split("\n", 1)[0].strip()


def target_and_relation(subgoal: str):
    q = main_question(subgoal)
    if OperaPipeline._is_parent_relation_question(q) and (m := PARENT.search(q)):
        return norm(m[2]), m[1].casefold()
    if OperaPipeline._is_birthplace_question(q):
        return norm(OperaPipeline._extract_birth_subject(q)), "birthplace"
    if OperaPipeline._is_writer_question(q) and (m := WORK.search(q)):
        return norm(m[1]), "writer"
    if m := MARRIAGE.search(q):
        return norm(m[1]), "spouse"
    return "", ""
