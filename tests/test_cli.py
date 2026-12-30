"""Smoke test the packaged web client entry point without remote services."""

import contextlib
import io
import json
import unittest
from unittest.mock import patch
from opera.inference.__main__ import main
from test_inference import Route, Reader


class CLITest(unittest.TestCase):
    def test_stdin(self):
        services = Reader("London")
        services.events = []
        with (
            patch("opera.inference.__main__.connect", return_value=({}, services)),
            patch("opera.inference.__main__.QuestionClient", return_value=services),
            patch(
                "opera.inference.__main__.Call",
                side_effect=[Route("1"), services, services],
            ),
            patch(
                "sys.stdin", io.StringIO("Where was the author of Example Work born?\n")
            ),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            main(["--corpus", "multihoprag", "--retriever-url", "http://localhost"])
        r = json.loads(out.getvalue())
        self.assertEqual(r["answer"], "London")
        self.assertEqual(r["source"], "first")
