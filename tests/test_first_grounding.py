"""The first reader cannot supply its candidate to the independent check."""

import json
import unittest
from unittest.mock import Mock

from opera.inference.engine import run, supported
from opera.inference.grounding import CHECK, check_first
from test_inference import QUESTION, setup

FACT = "Alex Reed was born in London."
HITS = [("item", "Example Work", FACT)]
GOAL = "Determine the birthplace of the author."


def candidate(answer="London", support=FACT):
    return dict(answer=answer, raw=json.dumps(dict(answer=answer, support=support)))


class FirstGrounding(unittest.TestCase):
    def setUp(self):
        self.planner = Mock()
        self.planner.generate.return_value = "1"

    def test_bad_mention(self):
        for text in (
            "The city is not Madrid.",
            "Not Madrid.",
            "No connection to Madrid.",
            "It was London rather than Madrid.",
            "The record gives a city.",
        ):
            self.assertFalse(supported("Madrid", [("key", "Madrid", text)]))
        self.assertTrue(supported("Paris", [("key", "A", "They arrived in Paris.")]))

    def test_missing_or_unreliable_explanation(self):
        reader = Mock()
        for raw in (
            "{}", "not JSON", "[]", '{"support":123}',
            '{"support":"The author is named Alex."}',
            '{"support":"He was not born in London."}',
        ):
            result = dict(answer="London", raw=raw)
            check = check_first(QUESTION, result, HITS, reader, GOAL, self.planner)
            self.assertNotEqual(check["reason"], "verified")
        reader.generate.assert_not_called()

    def test_source_only(self):
        reader = Mock()
        reader.generate.return_value = candidate()["raw"]
        result = candidate(support="A paraphrase identifying London as his birthplace.")
        check = check_first(QUESTION, result, HITS, reader, GOAL, self.planner)
        self.assertEqual(check["reason"], "verified")
        messages = reader.generate.call_args.args[0]
        self.assertEqual(messages[0]["content"], CHECK)
        self.assertEqual(
            json.loads(messages[1]["content"]),
            dict(question=QUESTION, final_goal=GOAL, title="Example Work", source=FACT),
        )
        self.assertEqual(check["document"], "item")

    def test_fenced_json_articles_punctuation_and_affirmative_idioms(self):
        # Fenced JSON in both initial response and independent verification.
        fenced_first = dict(
            answer="the United Kingdom",
            raw="```json\n"
            + json.dumps(
                dict(
                    answer="the United Kingdom",
                    support="The song reached No. 1 in the United Kingdom.",
                )
            )
            + "\n```",
        )
        hits = [
            (
                "uk",
                "Example Single",
                "The song reached No. 1 in “United Kingdom” charts, not only in sales but also airplay.",
            )
        ]
        reader = Mock()
        reader.generate.return_value = (
            "```json\n"
            + json.dumps(
                dict(
                    answer="United Kingdom",
                    support='The song reached No. 1 in "United Kingdom" charts',
                )
            )
            + "\n```"
        )
        check = check_first(
            "Where did the song reach No. 1?",
            fenced_first,
            hits,
            reader,
            "Find the country.",
            self.planner,
        )
        self.assertEqual(check["reason"], "verified")

        # Affirmative "not only" must not be misclassified as negation.
        idiom_hit = [
            (
                "item2",
                "Alex Reed",
                "Alex Reed was not only born in London, but also studied there.",
            )
        ]
        self.assertTrue(supported("London", idiom_hit))
        reader.generate.return_value = json.dumps(
            dict(
                answer="London",
                support="Alex Reed was not only born in London",
            )
        )
        first = candidate(
            answer="London",
            support="Alex Reed was not only born in London.",
        )
        check2 = check_first(QUESTION, first, idiom_hit, reader, GOAL, self.planner)
        self.assertEqual(check2["reason"], "verified")

    def test_quote_without_relation(self):
        reader = Mock()
        reader.generate.return_value = candidate()["raw"]
        for digit in ("2", "", "unexpected"):
            self.planner.generate.return_value = digit
            check = check_first(QUESTION, candidate(), HITS, reader, GOAL, self.planner)
            self.assertEqual(check["reason"], "relation_rejected")

    def test_disagreement_and_false_quote(self):
        reader = Mock()
        for reply in (
            "bad", "{}", '{"answer":"London"}',
            candidate("Alex Reed")["raw"],
            candidate(support="London")["raw"],
            candidate(support="Alex Reed was definitely born in London.")["raw"],
            candidate(support="Alex Reed does not live in London.")["raw"],
        ):
            reader.generate.return_value = reply
            check = check_first(QUESTION, candidate(), HITS, reader, GOAL, self.planner)
            self.assertNotEqual(check["reason"], "verified")

        self.planner.generate.assert_not_called()

    def test_rejection_applies_to_all_answer_paths(self):
        for compare in (True, False):
            for mode in ("conditional", "adaptive", "quotes"):
                opts = setup("1", "Alex Reed")
                result = run(QUESTION, mode=mode, compare=compare, **opts)
                self.assertNotEqual(result["source"], "first")
                self.assertFalse(result["probes"]["first"]["supported"])
                self.assertEqual(result["final_answer"], "London")
                self.assertIn("trace", result)
                self.assertIn("Where was Alex Reed born?", opts["retriever"].requests)
