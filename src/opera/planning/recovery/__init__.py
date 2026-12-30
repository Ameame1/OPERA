"""Repair unresolved answers using retrieved evidence."""

import json
from pathlib import Path

from opera.pipeline import PipelineConfig
from .reader import Reader, EMPTY
from .rescue import diagnose, attempt
from .policy import choose

DEFAULT_POLICY = "safe_bridge"


def settings():
    """Read the inference settings."""
    return json.loads(Path(__file__).with_name("settings.json").read_bytes())


class CounterClient:
    def __init__(self, service):
        self.service = service
        self.calls = 0

    def generate(self, *args, **kwargs):
        self.calls += 1
        return self.service.generate(*args, **kwargs)

    def search(self, *args, **kwargs):
        self.calls += 1
        return self.service.search(*args, **kwargs)


def enhance(
    trace, *, analysis_llm, rewrite_llm, retriever, page_index, policy=DEFAULT_POLICY
):
    """Return the final prediction and evidence log, preserving the input trace."""
    if policy not in {
        p + "_" + m
        for p in ("safe", "guard", "explore")
        for m in ("relation", "bridge", "depth", "depth_bridge")
    } | {"safe_cascade"}:
        raise ValueError("Unknown rescue policy")
    which, variant = policy.split("_", 1)
    initial = trace["final_answer"]
    out = dict(
        final_answer=initial,
        original_answer=initial,
        policy=policy,
        attempts=[],
        extra_calls=dict(search=0, analysis=0, rewrite=0),
    )
    if which == "safe" and initial != EMPTY:
        return out
    pivots = diagnose(trace)
    llm = CounterClient(analysis_llm)
    rw = CounterClient(rewrite_llm)
    search = CounterClient(retriever)
    reader = Reader(
        planner_llm=None,
        analysis_llm=llm,
        rewrite_llm=rw,
        retriever=search,
        page_index=page_index,
        config=PipelineConfig(**settings()["config"]),
    )
    stages = ["bridge", "relation"] if variant == "cascade" else [variant]
    for stage in stages:
        at = pivots[int(stage.endswith("bridge"))]
        record = attempt(
            reader, trace, at, "depth" if stage.startswith("depth") else stage
        )
        out["attempts"].append(record)
        out["final_answer"] = choose(initial, record, which)
        if out["final_answer"] != EMPTY:
            break
    out["extra_calls"] = dict(search=search.calls, analysis=llm.calls, rewrite=rw.calls)
    return out
