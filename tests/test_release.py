"""Check the public CLI end to end using tiny local HTTP fixtures."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from opera.inference.__main__ import preset, questions
from test_inference import QUESTION, Reader, Route

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTest(unittest.TestCase):
    def test_label_and_duplicate_rejection(self):
        for line in (
            '{"id":0,"question":"Q","references":["a"]}',
            '{"id":0,"question":"Q","answer":"a"}',
            '{"id":0,"id":1,"question":"Q"}',
            '{"id":0,"question":" "}',
            '{"id":true,"question":"Q"}',
            '{"id":1,"question":"Q"}\n{"id":1,"question":"P"}',
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                list(questions(StringIO(line), jsonl=True))

    def test_dry_run_and_missing_assets(self):
        with tempfile.TemporaryDirectory() as temp:
            env = dict(
                os.environ,
                PYTHON=sys.executable,
                OPERA_WEIGHTS_DIR=temp,
                OPERA_DATA_DIR=temp,
            )
            out = subprocess.run(
                [ROOT / "run.sh", "--dry-run"],
                cwd=temp,
                env=env,
                capture_output=True,
                check=True,
                timeout=15,
            )
            self.assertEqual(json.loads(out.stdout)["preset"], preset())
            check = subprocess.run(
                [sys.executable, ROOT / "verify.py"],
                cwd=temp,
                env=env,
                capture_output=True,
                timeout=15,
            )
            self.assertNotEqual(check.returncode, 0)
            self.assertIn(b"Missing file", check.stderr)

    def test_verify_self_built_ood_corpus(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("opera_verify", ROOT / "verify.py")
        verify = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verify)
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            weights, data = base / "weights", base / "data"
            # Populate minimal fake retriever weights matching manifest lengths/digests?
            # Instead test OOD corpus entries via patched weights manifest so only corpora are checked.
            news = data / "multihoprag"
            news.mkdir(parents=True)
            (news / "faiss_index.bin").write_bytes(b"custom-faiss")
            (news / "passages_metadata.jsonl").write_text('{"doc_id":"0"}\n', encoding="utf-8")
            (news / "index_config.json").write_text(
                json.dumps({"encoder_model": "BAAI/bge-m3"}), encoding="utf-8"
            )
            orig_read = verify.read
            verify.read = lambda name: {} if name == "weights.json" else orig_read(name)
            try:
                files, hashed = verify.check("news", weights, data, full=False, strict_ood=False)
                self.assertEqual((files, hashed), (3, 0))
                with self.assertRaises(ValueError):
                    verify.check("news", weights, data, full=False, strict_ood=True)
                (news / "index_config.json").write_text(
                    json.dumps({"encoder_model": "other/model"}), encoding="utf-8"
                )
                with self.assertRaises(ValueError):
                    verify.check("news", weights, data, full=False, strict_ood=False)
            finally:
                verify.read = orig_read

    def test_build_ood_index_metadata_schema(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "build_ood_index", ROOT / "scripts/build_ood_index.py"
        )
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            src = base / "news.json"
            src.write_text(
                json.dumps([{"title": "T0", "body": "Body zero"}, {"title": "T1", "body": "Body one"}]),
                encoding="utf-8",
            )
            out_news = base / "multihoprag"
            count, texts = builder.write_metadata(
                "multihoprag", builder.iter_multihoprag(src), out_news, source_path=src
            )
            self.assertEqual(count, 2)
            self.assertEqual(texts[0], "T0. Body zero")
            # Refusing identical input and output metadata path protects the source file.
            same_path = out_news / "passages_metadata.jsonl"
            before = same_path.read_bytes()
            with self.assertRaises(ValueError):
                builder.write_metadata("multihoprag", [], out_news, source_path=same_path)
            self.assertEqual(same_path.read_bytes(), before)
            rows = [json.loads(x) for x in (out_news / "passages_metadata.jsonl").read_text().splitlines()]
            self.assertEqual([r["doc_id"] for r in rows], ["multihop_rag_doc_0", "multihop_rag_doc_1"])
            self.assertEqual(json.loads((out_news / "index_config.json").read_text())["encoder_model"], "BAAI/bge-m3")

            tsv = base / "psgs.tsv"
            tsv.write_text("id\ttext\ttitle\n1\tFirst passage\tAaron\n2\tSecond passage\tBeta\n", encoding="utf-8")
            out_nq = base / "nq"
            count_nq, _ = builder.write_metadata("nq", builder.iter_nq(tsv), out_nq)
            self.assertEqual(count_nq, 2)
            cfg = json.loads((out_nq / "index_config.json").read_text())
            self.assertEqual(cfg["index_params"]["nprobe"], 32)
            self.assertTrue((out_nq / "meta_offsets.npy").is_file())

    def test_loopback_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            self._run_batch(Path(temp))

    def _run_batch(self, work):
        recorder = []
        models = preset()["models"]
        for role in models:
            (work / role).mkdir()
        planner, reader = Route("1"), Reader("London")

        class Server(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, obj):
                payload = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                role = self.path.split("/")[1]
                if self.path == f"/{role}/v1/models":
                    self.reply(
                        {
                            "data": [
                                {
                                    "id": models[role]["served_as"],
                                    "root": str(work / role),
                                }
                            ]
                        }
                    )
                elif self.path == "/multihoprag/health":
                    self.reply(
                        dict(
                            status="ok",
                            dataset="multihoprag",
                            dense_model="bge-m3",
                            index_size=609,
                            dense_dtype="float32",
                            corpus_revision="multihoprag-news-609",
                            index_type="IndexFlatIP",
                            rerank_model="bge-reranker-v2-m3",
                            rerank_candidates=120,
                            max_top_k=15,
                        )
                    )
                else:
                    self.send_error(404)

            def do_POST(self):
                role = self.path.split("/")[1]
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                recorder.append(body)
                if self.path == "/multihoprag/search":
                    docs = reader.search(body["query"], top_k=body["top_k"])
                    hits = []
                    for j in range(body["top_k"]):
                        d = docs[0].to_dict()
                        d.update(doc_id=f"doc_{j}", rank=j + 1)
                        d["metadata"].update(
                            dataset=body["dataset"], rerank_candidates=120
                        )
                        hits.append(d)
                    self.reply({**body, "documents": hits})
                elif self.path == f"/{role}/v1/chat/completions":
                    agent = planner if role == "plan" else reader
                    content = agent.generate(**body)
                    self.reply(
                        {
                            "model": body["model"],
                            "choices": [{"message": {"content": content}}],
                        }
                    )
                else:
                    self.send_error(404)

        env = dict(
            os.environ,
            PYTHON=sys.executable,
            OPERA_WEIGHTS_DIR=str(work),
            OPERA_DATA_DIR=str(work),
        )

        def command(*args, data=None):
            result = subprocess.run(
                args, env=env, cwd=work, input=data, capture_output=True, timeout=20
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            return result.stdout

        source = dict(
            id="held-out-275",
            question=QUESTION,
            references=["London", "private-alias-275"],
        )
        (work / "input.jsonl").write_text(json.dumps(source) + "\n", encoding="utf-8")
        command(
            sys.executable,
            ROOT / "evaluate.py",
            "prepare",
            "input.jsonl",
            "questions.jsonl",
            "gold.jsonl",
        )
        query = (work / "questions.jsonl").read_bytes()
        self.assertEqual(set(json.loads(query)), {"id", "question"})
        with ThreadingHTTPServer(("127.0.0.1", 0), Server) as httpd:
            host = f"http://127.0.0.1:{httpd.server_port}"
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                flags = [
                    s for role in models for s in (f"--{role}-url", f"{host}/{role}")
                ]
                output = command(
                    ROOT / "run.sh",
                    "--corpus",
                    "multihoprag",
                    "--jsonl",
                    "--events",
                    "--retriever-url",
                    host,
                    *flags,
                    data=query,
                )
            finally:
                httpd.shutdown()
                thread.join()
        parsed = json.loads(output)
        self.assertEqual(parsed["answer"], "London")
        self.assertEqual(parsed["events"][0]["role"], "plan")
        self.assertEqual(parsed["audit"]["stage"], "early_exit")
        self.assertFalse(parsed["audit"]["changed_by_post_chain"])
        self.assertGreater(planner.n, 0)
        self.assertTrue(reader.requests)
        self.assertNotIn("private-alias-275", json.dumps(recorder))
        self.assertNotIn("held-out-275", json.dumps(recorder))
        (work / "predictions.jsonl").write_bytes(output)
        result = json.loads(
            command(
                sys.executable,
                ROOT / "evaluate.py",
                "score",
                "predictions.jsonl",
                "gold.jsonl",
            )
        )
        self.assertEqual((result["n"], result["EM"], result["F1"]), (1, 100, 100))

    def test_question_local_cache(self):
        from unittest.mock import Mock
        from opera.inference.transport import QuestionClient

        session = Mock()
        session.post.return_value.json.return_value = {
            "model": "opera-analysis",
            "choices": [{}],
        }
        urls = {"analysis": "http://localhost"}
        body = {"model": "opera-analysis", "messages": [{"content": "evidence"}]}
        first = QuestionClient(urls, "opera", session)
        for depth in (5, 5, 10):
            first.depth = depth
            first.call("analysis", body)
        self.assertEqual([e["cached"] for e in first.events], [False, True, False])
        second = QuestionClient(urls, "opera", session)
        second.depth = 5
        second.call("analysis", body)
        self.assertFalse(second.events[0]["cached"])
        self.assertEqual(session.post.call_count, 3)
