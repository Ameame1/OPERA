"""Regression tests for protecting answers and repairing a broken dependency."""

import copy
import json
import unittest
from unittest.mock import patch

from opera.schema import Document
from opera.planning.guard import (
    EMPTY,
    assess,
    materialize,
    run_guard,
    select,
    select_pivot,
)


class Service:
    def __init__(self, supported=True):
        self.queries = []
        self.supported = supported

    def lookup(self, name):
        return []

    def extend(self, docs, *args, **kwargs):
        return docs

    def generate(self, messages, **kwargs):
        if "Rewrite Agent" in messages[0]["content"]:
            return json.dumps(dict(rewritten_query="Example Work author", keywords=[]))
        author = "Sub-question: Who wrote Example Work?" in messages[-1]["content"]
        return json.dumps(
            dict(
                status="yes",
                answer="Alex" if author else "London",
                analysis="Supported by the passage.",
            )
        )

    def search(self, query, *, top_k):
        self.queries.append(query)
        return [
            Document(
                "doc_7",
                "Example Work",
                "Example Work was written by Alex. Alex was born in London."
                if self.supported
                else "A book.",
                4.0,
                1,
                dict(retrieval_query=query, rerank_logit=4.0),
            )
        ]


def broken():
    goal = "Who wrote Example Work?"
    first = dict(
        step_id=1,
        subgoal=goal,
        filled_subgoal=goal,
        dependencies=[],
        status="failed",
        final_answer="",
        attempts=[dict(top_k=5, documents=[])],
    )
    second = dict(
        step_id=2,
        subgoal="Where was [entity from step 1] born?",
        filled_subgoal="Where was [Answer1] born?",
        dependencies=[1],
        status="failed",
        final_answer="",
        attempts=[],
    )
    return dict(
        question="Where was the author of Example Work born?",
        steps=[first, second],
        final_answer=EMPTY,
        gate_audit=[dict(action="unresolved", candidate="", bound_direct=False)],
    )


def run_case(t, service, policy="all", existing=None):
    initial = t["final_answer"]
    prior = dict(
        policy="safe_bridge",
        original_answer=initial,
        final_answer=existing if existing is not None else initial,
    )
    return run_guard(
        t,
        prior,
        analysis_llm=service,
        rewrite_llm=service,
        retriever=service,
        page_index=service,
        policy=policy,
    )


class GuardTest(unittest.TestCase):
    def test_repair(self):
        case = broken()
        start = copy.deepcopy(case)
        m = Service()
        out = run_case(case, m)
        self.assertEqual(case, start)
        self.assertEqual(out["answers"]["strict"], "London")
        self.assertIn("Where was Alex born?", m.queries)
        self.assertTrue(
            all("[entity" not in q and "[Answer" not in q for q in m.queries)
        )

    def test_unsupported(self):
        out = run_case(broken(), Service(False))
        self.assertEqual(set(out["answers"].values()), {EMPTY})

    def test_no_repair_if_already_rescued(self):
        m = Service()
        out = run_case(broken(), m, existing="Paris")
        self.assertEqual(set(out["answers"].values()), {"Paris"})
        self.assertFalse(m.queries)

    def test_strict_fallback(self):
        m = Service()
        out = run_case(dict(broken(), final_answer="Alex"), m, policy="strict")
        self.assertEqual(out["answers"]["strict"], "Alex")
        self.assertFalse(m.queries)

    def test_early_failure_does_not_change_strict(self):
        out = run_case(dict(broken(), final_answer="Alex"), Service())
        self.assertEqual(out["answers"]["strict"], "Alex")
        self.assertEqual(out["answers"]["failed"], "London")

    def test_lock_strong_and_relation(self):
        for link, prior in [(True, 0.2), (False, 0.7), (False, 0.9)]:
            p = dict(j=0, reason="backup", link=link, prior=prior)
            with patch("opera.planning.guard.diagnose", return_value=(p, p)):
                self.assertIsNone(select_pivot(broken()))

    def test_no_change_if_chain_broken(self):
        case = dict(broken(), final_answer="Lisbon")
        out = dict(status="broken_path")
        self.assertEqual(select(case, "Lisbon", out, "evidence"), "Lisbon")

    def test_duplicate_probes_not_independent(self):
        p = dict(old="Tokyo", prior=0.2, reason="low_support")
        r = dict(
            answer="Oslo",
            support=["doc_4"],
            echo=False,
            accepted=True,
            link=False,
            prob=0.26,
            best=2,
            query="City of birth?",
            new_docs=[],
            coverage=0.6,
        )
        self.assertFalse(assess([r, r], p)["accepted"])
        self.assertTrue(assess([r, dict(r, query="Where born?")], p)["accepted"])

    def test_two_parents_and_missing_parent(self):
        step = dict(
            subgoal="How did [author from step 1] meet [Answer2]?", dependencies=[1, 2]
        )
        self.assertEqual(materialize(step, {1: "Jane"}), "")
        self.assertEqual(
            materialize(step, {1: "Jane", 2: "Paul"}), "How did Jane meet Paul?"
        )

    def test_no_unsupported_answer_even_with_agreement(self):
        out = assess(
            [dict(answer="Paris", support=[], echo=False)] * 2, dict(old="London")
        )
        self.assertFalse(out["accepted"])


if __name__ == "__main__":
    unittest.main()
