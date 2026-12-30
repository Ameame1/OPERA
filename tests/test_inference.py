"""Check routing, evidence and clients."""

import json
import unittest
from unittest.mock import Mock

from test_adapter import Planner, Service
from opera.planning import run as original
from opera.inference import run
from opera.inference.client import PlannerClient
from opera.inference.engine import supported, confirmed_quotes, preserve
from opera.inference.evidence import extract, polar, pick, expand_text
from opera.inference.routing import gate

QUESTION = "Where was the author of Example Work born?"
FACTS = [
    ("a", "The Archive", "The manuscript appeared first in May."),
    ("b", "Museum", "The museum had a copy in June."),
]


class Route(Planner):
    def __init__(self, digit):
        super().__init__()
        self.digit = digit
        self.n = 0

    def generate(self, messages, **kwargs):
        if kwargs.get("structured_outputs"):
            self.n += 1
            return self.digit
        return super().generate(messages, **kwargs)


class Reader(Service):
    def __init__(self, answer):
        super().__init__()
        self.answer = answer

    def generate(self, messages, **kwargs):
        if messages[0]["content"].startswith("Answer the original question independently"):
            return json.dumps(dict(answer="London", support="Alex Reed was born in London."))
        if messages[0]["content"].startswith(
            "Answer the original question from these sources"
        ):
            if "Resolved steps (may be incomplete):\n[]" in messages[-1]["content"]:
                return json.dumps(dict(answer=self.answer, support="Alex Reed was born in London."))
            return "malformed"
        return super().generate(messages, **kwargs)


def setup(digit, answer):
    s = Reader(answer)
    return dict(
        planner_llm=Route(digit),
        analysis_llm=s,
        rewrite_llm=s,
        retriever=s,
        page_index=s,
    )


class Fixed(unittest.TestCase):
    def test_evidence(self):
        for a in ("in May", "MANUSCRIPT"):
            self.assertTrue(supported(a, FACTS))
        for a in (
            "The Archive",
            "script",
            "May The",
            "in June The",
            "yes",
            "no",
            "",
            "unknown",
            "London",
            "Insufficient information",
        ):
            self.assertFalse(supported(a, FACTS))

    def test_polar_and_options(self):
        self.assertTrue(polar("Was the film released before the book?"))
        self.assertFalse(polar("Which album was released first, Blue or Red?"))
        self.assertEqual(
            preserve("Which came first, Blue or Red?", "Blue", "Blue"), "option"
        )
        self.assertEqual(
            preserve("When did the door open?", "Friday", "Monday"), "corrected"
        )
        self.assertFalse(
            preserve("Was the film released before the book?", "Paris", "Berlin")
        )

    def test_quotes(self):
        def answer(i=2, second=FACTS[1][2], hits=FACTS):
            v = dict(
                answer="no",
                quotes=[
                    dict(source=1, quote=FACTS[0][2]),
                    dict(source=i, quote=second),
                ],
            )
            return confirmed_quotes(json.dumps(v), hits)

        self.assertEqual(answer(), "No")
        self.assertFalse(answer(i=1))
        self.assertFalse(answer(second="The museum had some copies"))
        self.assertFalse(answer(second="copy in June."))
        self.assertFalse(answer(hits=[FACTS[0], ("b", FACTS[0][1], FACTS[1][2])]))
        self.assertFalse(answer(i=0))
        self.assertFalse(confirmed_quotes('{"quotes":42}', FACTS))

    def test_json_and_documents(self):
        self.assertEqual(extract('{"answer":true}'), "Yes")
        self.assertEqual(extract('{"answer":0}'), "0")
        self.assertEqual(extract('{"answer":["Paris", "Rome"]}'), "Paris, Rome")
        self.assertEqual(extract("invalid"), "")
        docs = [dict(doc_id=i, title=t, content=c, metadata={}) for i, t, c in FACTS]
        items = [dict(attempts=[docs, docs], answer="")]
        self.assertEqual(pick("Where?", items), FACTS)
        d = dict(docs[0], content="The man...")
        self.assertEqual(expand_text(d, lambda i: FACTS[0][1:]), FACTS[0][2])
        with self.assertRaises(ValueError):
            expand_text(d, lambda i: FACTS[1][1:])

    def test_true_early_exit(self):
        opts = setup("1", "London")
        out = run(QUESTION, **opts)
        self.assertEqual(out["source"], "first")
        self.assertEqual(out["final_answer"], "London")
        self.assertEqual(out["audit"]["stage"], "early_exit")
        self.assertEqual(out["audit"]["rules_triggered"], [])
        self.assertFalse(out["audit"]["changed_by_post_chain"])
        self.assertNotIn("trace", out)
        self.assertEqual(opts["planner_llm"].n, 2)
        self.assertNotIn("Where was Alex Reed born?", opts["retriever"].requests)
        pair = run(QUESTION, compare=True, **setup("1", "London"))
        self.assertEqual(pair["answers"]["adaptive"], out["final_answer"])
        self.assertEqual(pair["audit"]["stage"], "full_chain")
        self.assertIn("trace", pair)

    def test_audit_records_rule_and_recovery_overrides(self):
        from opera.inference.engine import _build_audit

        trace = {
            "final_synthesis": {"answer": "Initial"},
            "final_postprocess": {"type": "date_compare"},
            "verification": {"before": "Post", "after": "Verified", "reason": "verified_birth"},
            "final_answer": "Verified",
        }
        repair = {"original_answer": "Verified", "final_answer": "Verified"}
        guard = {"baseline": "Verified", "answers": {"agreement": "Guarded"}}
        audit = _build_audit(
            stage="full_chain",
            source="corrected",
            final_answer="Guarded",
            trace=trace,
            repair=repair,
            guard=guard,
            kept="corrected",
            joint_read=False,
        )
        self.assertTrue(audit["changed_by_rules"])
        self.assertTrue(audit["changed_by_post_chain"])
        self.assertEqual(audit["initial_synthesis"], "Initial")
        self.assertEqual(audit["final_answer"], "Guarded")
        self.assertEqual(
            audit["rules_triggered"],
            [
                "postprocess:date_compare",
                "verify:verified_birth",
                "guard:agreement",
                "preserve:corrected",
            ],
        )

        # Standalone DateStep override without final_postprocess or verification.
        date_trace = {
            "final_synthesis": {"answer": "Film A"},
            "date_comparison": {"before": "Film A", "after": "Film B"},
            "verification": {"before": "Film B", "after": "Film B"},
            "final_answer": "Film B",
        }
        date_audit = _build_audit(
            stage="full_chain",
            source="corrected",
            final_answer="Film B",
            trace=date_trace,
            repair={"original_answer": "Film B", "final_answer": "Film B"},
            guard={"baseline": "Film B", "answers": {"agreement": "Film B"}},
            kept="corrected",
            joint_read=False,
        )
        self.assertTrue(date_audit["changed_by_rules"])
        self.assertTrue(date_audit["changed_by_post_chain"])
        self.assertEqual(
            date_audit["rules_triggered"], ["date_comparison", "preserve:corrected"]
        )

        # In-step validation rewrite must set changed_by_rules even when final synthesis echoes it.
        step_trace = {
            "steps": [
                {
                    "attempts": [
                        {
                            "analysis": {
                                "analysis": "Validation rejected the proposed answer: bad type."
                            }
                        },
                        {
                            "analysis": {
                                "analysis": "Supported. Validation corrected the parent answer from 'A' to 'B'."
                            }
                        },
                    ]
                }
            ],
            "final_synthesis": {"answer": "B"},
            "verification": {"before": "B", "after": "B"},
            "final_answer": "B",
        }
        step_audit = _build_audit(
            stage="full_chain",
            source="base",
            final_answer="B",
            trace=step_trace,
            repair={"original_answer": "B", "final_answer": "B"},
            guard={"baseline": "B", "answers": {"agreement": "B"}},
            kept="",
            joint_read=False,
        )
        self.assertTrue(step_audit["changed_by_rules"])
        self.assertFalse(step_audit["changed_by_post_chain"])
        self.assertEqual(step_audit["step_rules_corrected"], ["step_validate:parent"])
        self.assertEqual(step_audit["step_rules_rejected"], 1)
        self.assertIn("step_validate:parent", step_audit["rules_triggered"])

        # keep_first after low-score retry must preserve rewrite auditing (and not false-positive when unrewritten).
        keep_rewritten_trace = {
            "steps": [
                {
                    "attempts": [
                        {
                            "analysis": {
                                "status": "no",
                                "answer": "",
                                "analysis": "Low direct retrieval score. Unverified candidate: B",
                            }
                        },
                        {
                            "analysis": {
                                "status": "yes",
                                "answer": "B",
                                "analysis": "Kept initial candidate after inconclusive retries. Validation corrected the parent answer from 'A' to 'B'.",
                                "raw_response": '{"status":"no","answer":""}',
                            }
                        },
                    ]
                }
            ],
            "gate_audit": [
                {"action": "retry", "initial_response": "A", "candidate": "B"},
                {"action": "keep_first", "initial_response": "", "candidate": ""},
            ],
            "final_synthesis": {"answer": "B"},
            "verification": {"before": "B", "after": "B"},
            "final_answer": "B",
        }
        keep_rewritten_audit = _build_audit(
            stage="full_chain",
            source="base",
            final_answer="B",
            trace=keep_rewritten_trace,
            repair={"original_answer": "B", "final_answer": "B"},
            guard={"baseline": "B", "answers": {"agreement": "B"}},
        )
        self.assertTrue(keep_rewritten_audit["changed_by_rules"])
        self.assertEqual(
            keep_rewritten_audit["step_rules_corrected"], ["step_validate:parent"]
        )

        # Even if analysis text were stripped, gate_audit initial_response != candidate catches the rewrite.
        keep_stripped_trace = {
            **keep_rewritten_trace,
            "steps": [
                {
                    "attempts": [
                        {
                            "analysis": {
                                "status": "yes",
                                "answer": "B",
                                "analysis": "Kept initial candidate after inconclusive retries.",
                                "raw_response": '{"status":"no","answer":""}',
                            }
                        }
                    ]
                }
            ],
        }
        keep_stripped_audit = _build_audit(
            stage="full_chain",
            source="base",
            final_answer="B",
            trace=keep_stripped_trace,
            repair={"original_answer": "B", "final_answer": "B"},
            guard={"baseline": "B", "answers": {"agreement": "B"}},
        )
        self.assertTrue(keep_stripped_audit["changed_by_rules"])
        self.assertEqual(
            keep_stripped_audit["step_rules_corrected"], ["step_validate:rewritten"]
        )

        # Normal keep_first without any rule rewrite must NOT false-positive.
        keep_clean_trace = {
            "steps": [
                {
                    "attempts": [
                        {
                            "analysis": {
                                "status": "yes",
                                "answer": "A",
                                "analysis": "Kept initial candidate after inconclusive retries.",
                                "raw_response": '{"status":"yes","answer":"C"}',
                            }
                        }
                    ]
                }
            ],
            "gate_audit": [
                {"action": "retry", "initial_response": "A", "candidate": "A"},
                {"action": "keep_first", "initial_response": "C", "candidate": "C"},
            ],
            "final_synthesis": {"answer": "A"},
            "verification": {"before": "A", "after": "A"},
            "final_answer": "A",
        }
        keep_clean_audit = _build_audit(
            stage="full_chain",
            source="base",
            final_answer="A",
            trace=keep_clean_trace,
            repair={"original_answer": "A", "final_answer": "A"},
            guard={"baseline": "A", "answers": {"agreement": "A"}},
        )
        self.assertFalse(keep_clean_audit["changed_by_rules"])
        self.assertEqual(keep_clean_audit["step_rules_corrected"], [])

    def test_reader_and_original(self):
        before = original(QUESTION, **setup("2", ""))
        reader = setup("1", "London")
        out = run(QUESTION, mode="reader", **reader)
        self.assertEqual(reader["planner_llm"].n, 0)
        self.assertEqual(out["final_answer"], before["final_answer"])
        for digit in ("1", "2", "bad"):
            opts = setup(digit, "Paris")
            pair = run(QUESTION, compare=True, **opts)
            self.assertEqual(pair["answers"]["base"], before["final_answer"])
            self.assertEqual(pair["final_answer"], before["final_answer"])
            self.assertNotEqual(pair["source"], "first")
            self.assertIn("Where was Alex Reed born?", opts["retriever"].requests)
            self.assertEqual(pair["trace"]["plan"], before["trace"]["plan"])
        with self.assertRaises(ValueError):
            run(QUESTION, mode="unrecognized", **reader)

    def test_client(self):
        c = PlannerClient("http://localhost", "opera-plan")
        c.session = Mock()
        c.session.post.return_value.json.return_value = dict(
            choices=[dict(message=dict(content="1"))]
        )
        args = gate(QUESTION)
        args.pop("model")
        self.assertEqual(c.generate(**args), "1")
        self.assertEqual(c.session.post.call_args.kwargs["json"], gate(QUESTION))
        c.generate(messages=[], max_tokens=7, temperature=0)
        self.assertNotIn("structured_outputs", c.session.post.call_args.kwargs["json"])


if __name__ == "__main__":
    unittest.main()
