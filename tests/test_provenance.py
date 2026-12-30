"""Test an optional publisher check that requires complete source metadata."""
import unittest

from opera.inference.provenance import PublisherIndex, check_sources, requested


class PublicationCheck(unittest.TestCase):
    def setUp(self):
        self.docs = [
            {"source": "The Daily Chronicle"},
            {"source": "Village Mail - Business"},
        ]
        self.idx = PublisherIndex.from_catalog(self.docs, expected_size=2)

    def test_closed_catalog(self):
        for items in ([], self.docs[:1], self.docs + [{}], [{}, {}]):
            with self.assertRaises(ValueError):
                PublisherIndex.from_catalog(items, expected_size=2)

    def test_explicit_attribution(self):
        q = "Was the ship launched as reported by Village Mail and Morning Sun?"
        self.assertEqual(requested(q), ("Village Mail", "Morning Sun"))
        result = check_sources(q, index=self.idx, fallback="Yes")
        self.assertEqual(result["missing"], ["Morning Sun"])
        self.assertEqual(result["final_answer"], "Insufficient information.")

    def test_preserve(self):
        for q in (
            "What did the Daily Chronicle article say?",
            "Did the article from November 3 mention a delay?",
            "When was the ship launched?",
            "Which event, according to Maria Smith, took place first?",
        ):
            result = check_sources(q, index=self.idx, fallback="Sunday")
            self.assertEqual(result["missing"], [])
            self.assertEqual(result["final_answer"], "Sunday")
