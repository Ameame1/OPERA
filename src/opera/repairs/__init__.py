"""Optional inference checks. The original execution path remains the default."""

from __future__ import annotations

from ..pipeline import OperaPipeline
from . import relations
from .date_compare import correct_dates


def finalize(trace: dict) -> dict:
    """Return a new trace when the date comparison changes the final answer."""
    original = trace["final_answer"]
    candidate = correct_dates(trace["question"], trace)
    if not candidate or candidate == original:
        return trace
    return {
        **trace,
        "final_answer": candidate,
        "date_comparison": {"before": original, "after": candidate},
    }


class DateStep:
    def run(self, question, *, question_id=None):
        original = super().run(question, question_id=question_id)
        return finalize(original)


class DatePipeline(DateStep, OperaPipeline):
    """Only change the last decision, with no extra LLM or retrieval calls."""


class Repaired(DateStep, relations.Repaired):
    """Also check local relations, dates, titles, and ambiguous comparisons."""


def pipeline_class(mode: str) -> type[OperaPipeline]:
    """Select a pipeline without replacing any global classes."""
    choices = {
        "original": OperaPipeline,
        "dates": DatePipeline,
        "relations": relations.Repaired,
        "combined": Repaired,
    }
    if mode in ("verified", "pages-verified"):
        from .verified_pipeline import Verified, PagesVerified

        return Verified if mode == "verified" else PagesVerified
    if mode not in choices:
        raise ValueError(f"Unknown repair mode: {mode}")
    return choices[mode]
