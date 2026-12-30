"""Test plan execution with local fixtures."""

import json
import unittest

from opera.schema import Document
from opera.planning import run


class Planner:
    def __init__(self):
        self.prompts = []

    def generate(self, messages, **kwargs):
        self.prompts.append(messages)
        return json.dumps(
            [
                dict(
                    subgoal_id=1,
                    subgoal="Identify the author of Example Work.",
                    dependencies=[],
                ),
                dict(
                    subgoal_id=2,
                    subgoal="Determine the birthplace of the author identified in [entity from step 1].",
                    dependencies=[1],
                ),
            ]
        )


class Service:
    def __init__(self):
        self.requests = []

    def info(self):
        return {}

    def lookup(self, name):
        return []

    def extend(self, docs, *args, **kwargs):
        return docs

    def search(self, query, *, top_k):
        self.requests.append(query)
        return [
            Document(
                "doc_7",
                "Example Work",
                "Example Work was written by Alex Reed. Alex Reed was born in London.",
                4.0,
                1,
                dict(retrieval_query=query, rerank_logit=4.0),
            ),
        ]

    def generate(self, messages, **kwargs):
        content = messages[-1]["content"]
        if "Rewrite Agent" in messages[0]["content"]:
            return json.dumps(
                dict(rewritten_query="Example Work author birthplace", keywords=[])
            )
        first = "Sub-question: Identify the author of Example Work." in content
        return json.dumps(
            dict(
                status="yes",
                answer="Alex Reed" if first else "London",
                analysis="Supported by [1].",
            )
        )


class Integration(unittest.TestCase):
    def test_live_prompt_and_protection(self):
        planner = Planner()
        service = Service()
        question = "Where was the author of Example Work born?"
        out = run(
            question,
            planner_llm=planner,
            analysis_llm=service,
            rewrite_llm=service,
            retriever=service,
            page_index=service,
        )
        self.assertEqual(len(planner.prompts), 1)
        self.assertIn(question, planner.prompts[0][0]["content"])
        self.assertEqual(planner.prompts[0][0]["role"], "user")
        self.assertIn("identified in", out["original_steps"][1]["subgoal"])
        self.assertIn("Where was Alex Reed born?", service.requests)
        self.assertEqual(out["final_answer"], "London")
        self.assertEqual(out["policy"], "agreement")
        self.assertEqual(out["guard"]["answers"]["agreement"], out["final_answer"])
        self.assertEqual(out["repair"]["policy"], "safe_bridge")
        self.assertEqual(sum(out["repair"]["extra_calls"].values()), 0)
        self.assertEqual(out["repair"]["attempts"], [])


if __name__ == "__main__":
    unittest.main()
