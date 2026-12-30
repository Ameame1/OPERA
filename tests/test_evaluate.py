"""Offline checks for blinded inputs, strict alignment and the scoring function."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluate  # noqa: E402


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.source = self.directory / "source.jsonl"
        self.questions = self.directory / "questions.jsonl"
        self.references = self.directory / "references.jsonl"
        self.predictions = self.directory / "predictions.jsonl"
        self.details = self.directory / "details.jsonl"
        self.gold = [
            dict(
                uid=1,
                question="Which harbor?",
                references=["North", "The Port of Érin"],
                dataset="first",
                evidence="private",
            ),
            dict(
                id="1",
                question="Which river?",
                references=["Long River"],
                dataset="second",
            ),
        ]
        self.answers = [
            dict(
                id="1", question="Which river?", answer="short river", source="reader"
            ),
            dict(
                id=1, question="Which harbor?", answer="Port of Érin.", source="first"
            ),
        ]
        self.write(self.source, self.gold)
        self.write(self.predictions, self.answers)

    @staticmethod
    def write(path, items):
        path.write_text("".join(json.dumps(x) + "\n" for x in items), encoding="utf-8")

    def cli(self, *args):
        output = subprocess.check_output(
            [sys.executable, "-B", "-I", str(ROOT / "evaluate.py"), *args],
            cwd=self.directory,
            text=True,
        )
        return json.loads(output)

    def test_full_cli(self):
        self.assertEqual(
            self.cli("prepare", self.source, self.questions, self.references), {"n": 2}
        )
        self.assertEqual(
            list(map(json.loads, self.questions.read_bytes().splitlines())),
            [
                {"id": row["id"], "question": row["question"]}
                for row in reversed(self.answers)
            ],
        )
        self.assertNotIn("private", self.references.read_text(encoding="utf-8"))
        summary = self.cli(
            "score", self.predictions, self.references, "--details", self.details
        )
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["EM"], 50)
        self.assertEqual(summary["F1"], 75)
        self.assertEqual(summary["by_dataset"]["first"]["EM"], 100)
        self.assertEqual(summary["by_dataset"]["second"]["F1"], 50)
        self.assertEqual(
            [x["id"] for x in map(json.loads, self.details.read_bytes().splitlines())],
            [1, "1"],
        )
        self.assertEqual(
            summary,
            evaluate.score(
                self.predictions, self.references, sha256=summary["predictions_sha256"]
            ),
        )
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            evaluate.score(self.predictions, self.references, sha256="0" * 64)

    def test_invalid_predictions(self):
        first, second = self.answers
        missing = {k: v for k, v in first.items() if k != "answer"}
        for case in (
            [],
            [first],
            [first, first],
            [first, second, dict(first, id="extra")],
            [dict(first, id="unrelated"), second],
            [dict(first, question="Changed?"), second],
            [dict(first, id=True), second],
            [dict(first, id=" "), second],
            [missing, second],
            [dict(first, answer=None), second],
            [dict(first, uid=2), second],
            [dict(first, dataset="first"), dict(second, dataset="first")],
        ):
            with self.subTest(case=case):
                self.write(self.predictions, case)
                with self.assertRaises(ValueError):
                    evaluate.score(self.predictions, self.source, details=self.details)
                self.assertFalse(self.details.exists())

    def test_strict_references(self):
        row = self.gold[0]
        for case in (
            [],
            [row, row],
            [dict(row, references=[])],
            [dict(row, references="North")],
            [dict(row, references=["", "North"])],
            [dict(row, question=None)],
            [dict(row, references=[None])],
            [dict(row, dataset=None)],
        ):
            with self.subTest(case=case):
                self.write(self.source, case)
                with self.assertRaises(ValueError):
                    evaluate.prepare(self.source, self.questions, self.references)
                self.assertFalse(self.questions.exists())
                self.assertFalse(self.references.exists())

    def test_duplicate_json_keys_fail(self):
        self.source.write_text('{"id":1,"id":2,"question":"q","references":["x"]}\n')
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            evaluate.prepare(self.source, self.questions, self.references)

    def test_no_overwrite(self):
        with self.assertRaises(NotADirectoryError):
            evaluate.prepare(
                self.source, self.directory / "absent" / "q.jsonl", self.references
            )
        self.assertFalse(self.references.exists())
        with self.assertRaises(ValueError):
            evaluate.prepare(self.source, self.questions, self.questions)
        with self.assertRaises(FileExistsError):
            evaluate.prepare(self.source, self.questions, self.predictions)
        self.assertFalse(self.questions.exists())
        with self.assertRaises(FileExistsError):
            evaluate.score(self.predictions, self.source, details=self.source)

    def test_edge_cases(self):
        for answer, reference, expected in (
            ("", "river", (0, 0)),
            ("yes", "yes river", (0, 0)),
            ("No!", "no", (1, 1)),
            ("", "the", (0, 0)),
            ("12", "2012", (0, 0)),
            ("lake lake bay", "lake lake lake", (0, 2 / 3)),
        ):
            with self.subTest(answer=answer, reference=reference):
                self.assertEqual(evaluate.metric(answer, reference), expected)


if __name__ == "__main__":
    unittest.main()
