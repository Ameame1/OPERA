"""Keep a supported answer when a mention is resolved by the article title.

A Wikipedia sentence can use a pronoun, a given name or a regnal title. Each
exception below requires the model to have proposed a nonempty answer and the
same evidence unit to contain that answer and the requested relation.
"""

from __future__ import annotations

import re
from dataclasses import replace

from ..pipeline import OperaPipeline

from .binding import MARRIED, WRITTEN, norm, target_and_relation

BORN = re.compile(r"\b(?:born|birth)\b|\b\d{3,4}\s+(?:in|at)\b", re.I)
KIN = re.compile(
    r"\b(?:son|child|daughter)\s+of\b|\bborn\s+(?:to|of)\b|\bparents?\b|\b(?:his|her)\s+(?:father|mother)\b"
)


def contains(text: str, sequence: str) -> bool:
    return bool(sequence) and f" {sequence} " in f" {text} "


def birthplace_supported_doc(subgoal: str, answer: str, docs):
    """Return a supporting document only when the birthplace is unambiguous and bound to the subject."""
    who, relation = target_and_relation(subgoal)
    obj = norm(answer)
    if relation != "birthplace" or not who or obj in ("", who, "unknown", "yes", "no"):
        return None
    if not OperaPipeline._place_candidate(answer):
        return None
    subject = OperaPipeline._extract_birth_subject(subgoal)
    if not subject.strip():
        return None
    tiers = {2: [], 1: [], 0: []}
    for doc in docs:
        tier = OperaPipeline._birth_title_tier(doc.title, subject)
        for sentence in OperaPipeline._split_birth_sentences(doc.content):
            for place in OperaPipeline._extract_sentence_birthplaces(
                sentence,
                subject,
                title_matched=(tier > 0),
                allow_pronoun=(tier > 0),
            ):
                tiers[tier].append((doc, place))
    doc_places = tiers[2] or tiers[1] or tiers[0]
    all_places = [place for _, place in doc_places]
    if not all_places or OperaPipeline._birth_places_conflict(all_places):
        return None
    for doc, place in doc_places:
        if contains(norm(place), obj):
            return doc
    return None


def supportive_doc(subgoal: str, answer: str, docs):
    who, relation = target_and_relation(subgoal)
    obj = norm(answer)
    if not who or obj in ("", who, "unknown", "yes", "no") or not relation:
        return None
    if relation == "birthplace":
        return birthplace_supported_doc(subgoal, answer, docs)
    for doc in docs:
        # Preserve all disambiguators including commas and parenthetical years.
        title = norm(doc.title)
        text = norm(doc.content)
        if not contains(text, obj):
            continue
        if title != who:
            continue
        if relation in ("father", "mother", "parent"):
            pos = text.find(obj)
            before = text[:pos].strip()
            if relation in ("father", "mother"):
                contrary = "mother" if relation == "father" else "father"
                if re.search(r"\b" + contrary + r"(?: was| is)?(?: the)?$", before):
                    continue
            if KIN.search(before[-160:]) or re.search(
                rf"\b{relation}\s+of\b", text[pos + len(obj) :][:55]
            ):
                return doc
        elif relation == "writer" and WRITTEN.search(text):
            return doc
        elif relation == "spouse" and MARRIED.search(text):
            return doc
    return None


class Repaired(OperaPipeline):
    def _validate_analysis_result(self, subgoal, documents, result):
        original = super()._validate_analysis_result(subgoal, documents, result)
        if not result.is_sufficient() or (
            original.is_sufficient() and original.answer == result.answer
        ):
            return original
        source = supportive_doc(subgoal, result.answer, documents)
        if source is None:
            return original
        return replace(
            result,
            analysis=(
                result.analysis + " [Title and relation support: " + source.doc_id + "]"
            ).strip(),
        )
