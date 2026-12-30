"""Check the conditional evidence reader."""

import inspect
import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from opera.inference import run
from opera.inference.__main__ import check_models
from opera.inference.evidence import expand_text
from opera.inference.pages import NQPageIndex
from opera.planning.recovery import settings
from test_inference import QUESTION, setup

ROOT = Path(__file__).resolve().parents[1]


class InferenceConfig(unittest.TestCase):
    def test_active_configuration(self):
        data = json.loads((ROOT / "configs/checkpoints.json").read_bytes())
        self.assertEqual(data["entrypoint"], "opera.inference.run")
        self.assertEqual(
            inspect.signature(run).parameters["mode"].default, data["mode"]
        )
        self.assertEqual(data["mode"], "conditional")
        for role, entry in data["models"].items():
            self.assertEqual(settings()["checkpoints"][role], entry["path"])

    def exercise(self, stage=None, locked=False, compare=False):
        def touch(services, position):
            if position == stage:
                services["rewrite_llm"].generate(
                    [{"role": "user", "content": "Rewrite Agent"}]
                )

        def repair(trace, **opts):
            touch(opts, "repair")
            return {}

        def guard(trace, repaired, **opts):
            touch(opts, "guard")
            base = "Correction" if locked else trace["final_synthesis"]["answer"]
            return {"answers": {"agreement": base}}

        with (
            patch("opera.inference.engine.enhance", side_effect=repair),
            patch("opera.inference.engine.run_guard", side_effect=guard),
            patch("opera.inference.engine.read", return_value={"answer": "Reread"}) as read,
        ):
            out = run(QUESTION, **setup("2", ""), compare=compare)
        self.assertEqual(out["rewrite_calls"], int(stage is not None))
        self.assertEqual(read.call_count, int(stage is not None and not locked))
        self.assertEqual(out["joint_read"], bool(read.call_count))
        return out

    def test_skip_without_rewrite(self):
        for compare in (False, True):
            result = self.exercise(compare=compare)
            self.assertEqual(result["final_answer"], result["answers"]["base"])
            self.assertNotIn("joint", result["probes"])

    def test_guard_and_repair_alone_can_trigger(self):
        for stage in ("repair", "guard"):
            self.assertEqual(self.exercise(stage)["final_answer"], "Reread")
            self.assertEqual(
                self.exercise(stage, locked=True)["final_answer"], "Correction"
            )

    def test_early_exit(self):
        result = run(QUESTION, **setup("1", "London"))
        self.assertEqual(result["rewrite_calls"], 0)
        self.assertFalse(result["joint_read"])
        self.assertEqual(result["source"], "first")

    def test_reconstruct_natural_ellipsis(self):
        records = [("1", "Page", "Intro"), ("2", "Page", "A passage...")]
        idx = NQPageIndex(records.__getitem__, count=2)
        d = dict(
            doc_id="doc_nq_0",
            title="Page",
            content="Intro\nA passage...",
            metadata={"same_title_ids": ["doc_nq_1"]},
        )
        lookup = {"doc_nq_0": ("Page", "Intro")}.get
        self.assertEqual(expand_text(d, lookup, idx), d["content"])
        with self.assertRaises(ValueError):
            expand_text(dict(d, content="Intro\nA change..."), lookup, idx)

    def test_refuse_wrong_served_checkpoint(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict("os.environ", {"OPERA_WEIGHTS_DIR": d}),
            patch("requests.get") as get,
        ):
            (Path(d) / "plan").mkdir()
            record = {"id": "opera-plan", "root": str(Path(d) / "plan")}
            get.return_value.json.return_value = {"data": [record]}
            check_models({"plan": "http://localhost"})
            record["root"] = str(Path(d) / "rewrite")
            with self.assertRaises(RuntimeError):
                check_models({"plan": "http://localhost"})
