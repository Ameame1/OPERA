"""JSON plan execution and evidence selection."""

from typing import Any

from opera.pipeline import PipelineConfig

from .recovery import enhance, settings
from .guard import run_guard, POLICIES
from .query_conversion import compile_steps, convert
from .controller import PlanningPipeline, PLAN_PROMPT


class _PlanningCall:
    def __init__(self, llm: Any, question: str):
        self.llm = llm
        self.question = question

    def generate(self, messages, **params):
        prompt = PLAN_PROMPT.replace("{question}", self.question)
        return self.llm.generate([dict(role="user", content=prompt)], **params).strip()


class QueryPlanner(PlanningPipeline):
    def _parse_plan(self, raw, question):
        original = super()._parse_plan(raw, question)
        self.original_steps = [s.to_dict() for s in original[: self.config.max_steps]]
        return compile_steps(original)


def run(
    question: str,
    *,
    planner_llm,
    analysis_llm,
    rewrite_llm,
    retriever,
    page_index,
    policy="agreement",
):
    """Use the caller's JSON Planner, reader, and Rewrite client for one request."""
    if policy not in POLICIES and policy != "baseline":
        raise ValueError(f"Unknown policy {policy}")
    services = dict(
        analysis_llm=analysis_llm,
        rewrite_llm=rewrite_llm,
        retriever=retriever,
        page_index=page_index,
    )
    pipeline = QueryPlanner(
        arm="route",
        verifier_llm=None,
        planner_llm=_PlanningCall(planner_llm, question),
        config=PipelineConfig(**settings()["config"]),
        **services,
    )
    trace = pipeline.run(question)
    repair = enhance(trace, policy="safe_bridge", **services)
    guard = None
    answer = repair["final_answer"]
    if policy != "baseline":
        guard = run_guard(trace, repair, policy=policy, **services)
        answer = guard["answers"][policy]
    return dict(
        final_answer=answer,
        original_steps=pipeline.original_steps,
        policy=policy,
        guard=guard,
        trace=trace,
        repair=repair,
    )


__all__ = ["run", "convert", "compile_steps", "run_guard", "POLICIES"]
