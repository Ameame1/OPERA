"""Conservative guards for OPERA's numeric, birthplace and date heuristics."""

from __future__ import annotations

import re

from opera.schema import Document
from . import binding


# A noble title in apposition to a name, e.g., "Person X, Count of Region Y".
_COUNT_TITLE = re.compile(r"(?<=\w),\s*Count\s+[Oo]f(?=\s+[^\W\d_])")
_KIN = re.compile(
    r"\b(uncle|aunt|nephew|niece|cousin|brother|sister|grandfather|grandmother)"
    r"\s+of\s+(.+)",
    re.I,
)
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\.?"
)
_DAY = r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?"
_MONTH_DAY = re.compile(rf"(?:{_MONTH}\s+{_DAY}|{_DAY}\s+{_MONTH})", re.I)


def _has_day(text: str) -> bool:
    # The upstream parser also maps a bare year to January 1.
    match = re.search(r"\b(\d{1,2}\s+[A-Za-z]+|[A-Za-z]+\s+\d{1,2},)\s*\d{3,4}\b", text)
    return bool(match and _MONTH_DAY.fullmatch(match[1].rstrip(",")))


class GuardMixin:
    @classmethod
    def _numeric_answer_validation_failure(cls, subgoal: str, answer: str) -> str:
        text = _COUNT_TITLE.sub(", noble of", subgoal)
        return super()._numeric_answer_validation_failure(text, answer)

    @classmethod
    def _descriptor_constraint_validation_failure(
        cls, subgoal: str, answer: str, documents: list[Document]
    ) -> str:
        reason = super()._descriptor_constraint_validation_failure(
            subgoal, answer, documents
        )
        # Unmasking titles should not admit a relative from another biography.
        question = binding.main_question(subgoal)
        kin = _KIN.search(question)
        if reason or not kin or not _COUNT_TITLE.search(kin[2]):
            return reason
        role, subject = binding.norm(kin[1]), binding.norm(kin[2])
        name = re.escape(binding.norm(answer))
        relation = re.compile(
            rf"\b(?:{role}(?: was| is)? {name}|{name} (?:was |is )?"
            rf"(?:his |her |the )?{role})\b"
        )
        for doc in documents:
            if binding.norm(doc.title) != subject:
                continue
            if relation.search(binding.norm(doc.content)):
                return ""
        return f"missing evidence for the requested {role} in the subject's biography"

    @classmethod
    def _birthplace_correction(cls, subgoal: str, documents: list[Document]) -> str:
        correction = super()._birthplace_correction(subgoal, documents)
        if _MONTH_DAY.fullmatch(correction.strip(" \t\n.,;:–-")):
            return ""
        return correction

    @classmethod
    def _postprocess_candidate_comparison(
        cls, question: str, final_answer: str, executed_steps: list[dict]
    ) -> str:
        parent = super()._postprocess_candidate_comparison
        choice = parent(question, final_answer, executed_steps)
        if not choice:
            return ""
        options = cls._extract_or_candidates(question)
        keys = [cls._normalize_for_match(opt) for opt in options]
        dates = {}
        non_dates = []
        ambiguous = False
        for step in executed_steps:
            answer = str(step.get("answer") or "")
            date = cls._parse_date(answer)
            if not date:
                non_dates.append(step)
                continue
            text = step.get("filled_subgoal") or step.get("subgoal") or ""
            query = cls._normalize_for_match(text)
            hits = [key for key in keys if key in query]
            if len(hits) > 1:
                # A dependency appended as context can mention the other option.
                ambiguous = True
            elif hits:
                dates[hits[0]] = date, _has_day(answer)
        if len(dates) == 2:
            (a, exact_a), (b, exact_b) = dates.values()
            if a == b or (a[0] == b[0] and not (exact_a and exact_b)):
                ambiguous = True
        if ambiguous:
            # Retain independent mappings from a person to the corresponding work.
            return parent(question, final_answer, non_dates)
        return choice
