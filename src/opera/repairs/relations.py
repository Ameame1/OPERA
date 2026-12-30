"""Restrict restoration of a rejected bridge answer to local relation evidence."""

from __future__ import annotations

import re
from dataclasses import replace

from opera.pipeline import OperaPipeline
from . import binding, guard

_CHILD = re.compile(
    r"\b(?:(?:sons?|daughters?|child|children)(?: and heir)? of|born (?:to|of)|parents? (?:are|were))\b"
)
_BREAK = re.compile(r"[.!?;]\s+|\n+")
_COMPETING = re.compile(
    r"\b(husband|wife|sibling|uncle|aunt|sister|brother|grandfather|grandmother|nephew|niece)\b"
)


def supports_relation(relation, candidate, text):
    """Keep the model's choice only when the same sentence supports the relation."""
    for s in _BREAK.split(text):
        sentence = binding.norm(s)
        for m in re.finditer(r"\b" + re.escape(candidate) + r"\b", sentence):
            left = sentence[: m.start()].strip()
            right = sentence[m.end() :].strip()
            if relation in ("father", "mother", "parent"):
                if re.search(
                    rf"\b(?:his|her|their) {relation}(?: is| was)?$", left
                ) or re.match(rf"^(?:is |was )?(?:his|her|their) {relation}\b", right):
                    return True
                matches = list(_CHILD.finditer(left))
                if not matches:
                    continue
                span = left[matches[-1].end() :].strip()
                if (
                    len(span) > 150
                    or _COMPETING.search(span)
                    and not (
                        relation == "mother" and re.search(r"(?:his )?wife$", span)
                    )
                ):
                    continue
                if relation == "father" and re.search(
                    r"\b(mother|queen|duchess|princess|lady|empress)\b(?: was| is)?$",
                    span,
                ):
                    continue
                if relation == "mother" and re.search(
                    r"\b(father|king|duke|prince|lord|emperor)\b(?: was| is)?$", span
                ):
                    continue
                return True
            if relation == "writer" and (
                binding.WRITTEN.search(sentence) or re.search(r"\bmusic by$", left)
            ):
                return True
            if relation == "spouse" and (
                binding.MARRIED.search(sentence)
                or re.search(r"\bmarriage to(?: the)?$", left)
            ):
                return True
            if (
                relation == "birthplace"
                and not re.search(r"\d", candidate)
                and re.search(r"\b(?:born|birth|\d{3,4})\b.{0,70}\b(?:in|at)$", left)
            ):
                return True
    return False


def source_for(subgoal, answer, docs):
    who, relation = binding.target_and_relation(subgoal)
    candidate = binding.norm(answer)
    if (
        not who
        or not relation
        or candidate in ("", who, "yes", "no", "unknown")
        or OperaPipeline._is_not_found_answer(answer)
    ):
        return None
    for d in docs:
        if who == binding.norm(d.title) and supports_relation(
            relation, candidate, d.content
        ):
            return d
    return None


class Repaired(guard.GuardMixin, OperaPipeline):
    def _validate_analysis_result(self, subgoal, documents, result):
        original = super()._validate_analysis_result(subgoal, documents, result)
        if not result.is_sufficient() or (
            original.is_sufficient() and original.answer == result.answer
        ):
            return original
        if self._numeric_answer_validation_failure(
            subgoal, result.answer
        ) or self._descriptor_constraint_validation_failure(
            subgoal, result.answer, documents
        ):
            return original
        source = source_for(subgoal, result.answer, documents)
        if source is None:
            return original
        return replace(
            result,
            analysis=(
                result.analysis + " [Title and relation support: " + source.doc_id + "]"
            ).strip(),
        )
