"""Regression tests for subject binding and birthplace abstention."""
import unittest

from opera.inference.engine import Adaptive
from opera.pipeline import OperaPipeline
from opera.planning.controller import relation_doc
from opera.schema import AnalysisResult, Document


QUESTION = "Where was Alex Reed born?"


def doc(text, title="Alex Reed"):
    return Document("item", title, text, 4.0, 1)


class PlaceGuard(unittest.TestCase):
    def setUp(self):
        self.engine = OperaPipeline.__new__(OperaPipeline)

    def check(self, docs, answer):
        value = AnalysisResult("yes", answer, raw_response="original")
        return self.engine._validate_analysis_result(QUESTION, docs, value)

    def test_other_biography(self):
        docs = [
            doc("Sam Reed (May 12, 1910 – 1981) was the son of Alex Reed.", "Sam Reed"),
            doc("Alex Reed (April 17, 1885 – 1948) was a writer."),
        ]
        self.assertEqual(self.engine._birthplace_correction(QUESTION, docs), "")
        for answer in ("May 12", "April 17", "London"):
            checked = self.check(docs, answer)
            self.assertEqual(checked.status, "no")
            self.assertEqual(checked.answer, "")
            self.assertEqual(checked.raw_response, "original")

    def test_supported_place(self):
        for text in [
            "Alex Reed was born in London on 19 April 1885.",
            "Reed was born in London, England.",
            "Alex Reed (London, 1885 – 1948) was a writer.",
            "Wrote this work. Alex Reed was born in London, England.",
            "Alex Reed (born 15 March 1961 in London) is a historian.",
            "Alex Reed (born in London, England) is a director.",
            "Alex Reed (born 26 July 1975) in London, England is an athlete.",
            "Alex Reed (born July 3, 1953, London, England) is a musician.",
            "Alex Morgan Reed (20 April 1940 in London – 19 October 1997 in Paris) was a director.",
            'Alex Reed (born in 1982 as "A. R." in London, England) is a writer.',
            "Reed was born in 1725, most likely in what is now London, England.",
        ]:
            self.assertEqual(self.check([doc(text)], "London").answer, "London")
        # Dotted place abbreviations (St. Louis, Washington, D.C., etc.) in prose and chronology.
        for text, expected in [
            ("Alex Reed was born in St. Louis, Missouri. He moved away.", "St. Louis"),
            ("Alex Reed (born 15 March 1961 in St. Petersburg) is a historian.", "St. Petersburg"),
            ("Alex Reed was born in Washington, D.C. on 19 April 1960.", "Washington, D.C."),
            ("Alex Reed (15 March 1961 in St. Louis – 10 June 2020 in Paris) was a writer.", "St. Louis"),
            ("Alex Reed (Washington, D.C., 1885 – 1948) was a writer.", "Washington, D.C."),
            ("Alex D. Reed Jr. (born 1952 in Ft. Lauderdale, Florida) is a judge.", "Ft. Lauderdale"),
        ]:
            self.assertEqual(self.check([doc(text)], expected).answer, expected)
        # Stage-name / alias lead sentence on the person's own biography.
        alias_doc = doc(
            "Jordan Smith (born October 17, 1972 in St. Joseph, Missouri), known professionally as Alex Reed, is a singer.",
            title="Alex Reed",
        )
        self.assertEqual(self.check([alias_doc], "St. Joseph").answer, "St. Joseph")
        # Parenthetical title disambiguator, exact-title priority, and homonymous unrelated biographies.
        disambig = doc(
            "Alex Reed (born January 26, 1940 in London, England) is a director.",
            title="Alex Reed (filmmaker)",
        )
        exact = doc("Alex Reed was born in Braintree (now Quincy), Massachusetts.", title="Alex Reed")
        other_composer = doc(
            "Alex Reed (born 1947 in Worcester, Massachusetts) is a composer.",
            title="Alex Reed (composer)",
        )
        # Exact title outranks disambiguated homonym without false conflict, and supports "(now ...)" place aliases.
        self.assertEqual(self.check([exact, other_composer], "Quincy").answer, "Quincy")
        self.assertEqual(self.check([other_composer, exact], "Braintree").answer, "Braintree")
        other_homonym = doc(
            "Alex Thomas Reed was born in Paris, France.",
            title="Alex Thomas Reed",
        )
        other_prefix = doc(
            "Alex Reed Pye was born in Berlin, Germany.",
            title="Alex Reed Pye",
        )
        other_suffix = doc(
            "Reed Taylor was born in Rome, Italy.",
            title="Reed Taylor",
        )
        self.assertEqual(
            self.check([disambig, other_homonym], "London").answer, "London"
        )
        self.assertEqual(self.check([other_homonym], "Paris").status, "no")
        self.assertEqual(self.check([other_prefix], "Berlin").status, "no")
        # Longer subject name must not match a shorter-named different person's biography.
        long_q = "Where was Johann Reed Taylor born?"
        val = AnalysisResult("yes", "Rome", raw_response="original")
        self.assertEqual(
            self.engine._validate_analysis_result(long_q, [other_suffix], val).status,
            "no",
        )

    def test_other_person_and_conflict(self):
        one = doc("Jordan Reed was born in Paris. His brother was Alex Reed.")
        self.assertEqual(self.check([one], "Paris").status, "no")
        two = doc("Alex Reed was born in London.")
        self.assertEqual(self.check([one, two], "London").answer, "London")
        self.assertEqual(self.check([two], "Paris").status, "no")
        three = doc("Alex Reed was born in Paris.")
        for docs in ([two, three], [three, two]):
            self.assertEqual(self.check(docs, "London").status, "no")

    def test_moved_to_and_negated_place(self):
        moved = doc("Alex Reed was born in London and later moved to Madrid.")
        self.assertEqual(self.check([moved], "Madrid").status, "no")
        self.assertEqual(self.check([moved], "London").answer, "London")
        negated = doc("Alex Reed was born in London, not Madrid.")
        self.assertEqual(self.check([negated], "Madrid").status, "no")
        self.assertEqual(self.check([negated], "London").answer, "London")
        denied = doc("Alex Reed was not born in London.")
        self.assertEqual(self.check([denied], "London").status, "no")
        kin = doc("Alex Reed's son was born in Paris.")
        self.assertEqual(self.check([kin], "Paris").status, "no")
        compound = doc("Alex Reed was born in Trinidad and Tobago.")
        self.assertEqual(
            self.check([compound], "Trinidad and Tobago").answer,
            "Trinidad and Tobago",
        )

    def test_final_fallback(self):
        missing = "Not found in retrieved documents"
        for goal, candidate, expected in [
            (QUESTION, "May 12", missing),
            ("Who is the writer?", "Alex Reed", missing),
            (QUESTION, "London", "London"),
        ]:
            result, _ = self.engine._postprocess_final_answer(
                QUESTION, missing, [{"filled_subgoal": goal, "answer": candidate}],
                pipeline_success=True,
            )
            self.assertEqual(result, expected)


class AdaptivePlaceGuard(PlaceGuard):
    """Run all birthplace checks through the deployed Adaptive pipeline class."""

    def setUp(self):
        self.engine = Adaptive.__new__(Adaptive)

    def test_pronoun_title_binding_and_controller_relation(self):
        pronoun = doc("He was born in London on 19 April 1885.")
        self.assertEqual(self.check([pronoun], "London").answer, "London")
        self.assertIsNotNone(relation_doc(QUESTION, "London", [pronoun]))

        other = doc("Jordan Reed was born in Paris. His brother was Alex Reed.")
        self.assertIsNone(relation_doc(QUESTION, "Paris", [other]))

        moved = doc("Alex Reed was born in London and later moved to Madrid.")
        self.assertIsNone(relation_doc(QUESTION, "Madrid", [moved]))

        negated = doc("Alex Reed was born in London, not Madrid.")
        self.assertIsNone(relation_doc(QUESTION, "Madrid", [negated]))

        pronoun_a = doc("He was born in London.")
        pronoun_b = doc("He was born in Paris.")
        self.assertEqual(self.check([pronoun_a, pronoun_b], "London").status, "no")
        self.assertIsNone(relation_doc(QUESTION, "London", [pronoun_a, pronoun_b]))
