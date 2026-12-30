"""Run the OPERA conditional policy on one question or a batch from stdin."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import requests
from opera.planning.recovery import settings

from .transport import Call, QuestionClient, CORPORA
from .engine import run
from .pages import load_index

ROOT = Path(__file__).resolve().parents[3]


def preset() -> dict:
    return json.loads((ROOT / "configs/checkpoints.json").read_bytes())


def check_models(servers: dict[str, str]) -> None:
    """Check each served alias and the resolved model directory on the same host."""
    models = preset()["models"]
    weights = Path(os.environ.get("OPERA_WEIGHTS_DIR", ROOT / "weights"))
    for role, address in servers.items():
        response = requests.get(address.rstrip("/") + "/v1/models", timeout=15)
        response.raise_for_status()
        data = response.json()["data"]
        spec = models[role]
        expected = weights / Path(spec["path"]).relative_to("weights")
        if (
            len(data) != 1
            or data[0].get("id") != spec["served_as"]
            or not data[0].get("root")
            or Path(data[0]["root"]).resolve() != expected.resolve()
            or not expected.is_dir()
        ):
            raise RuntimeError(f"Unexpected checkpoint for {role}. Expected {expected}")


def _obj(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Repeated JSON field")
    return obj


def questions(stream, *, jsonl=False):
    """Exclude all fields except the external ID and the question."""
    seen = set()
    for i, line in enumerate(stream, 1):
        if jsonl:
            try:
                item = json.loads(line, object_pairs_hook=_obj)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON at line {i}") from exc
            if not isinstance(item, dict) or set(item) != {"id", "question"}:
                raise ValueError(f"Line {i} must contain only id and question")
            uid = item["id"]
            if type(uid) is not int and not (isinstance(uid, str) and uid.strip()):
                raise ValueError(f"Invalid ID at line {i}")
            if uid in seen:
                raise ValueError(f"Repeated ID at line {i}")
            seen.add(uid)
            if not isinstance(item["question"], str) or not item["question"].strip():
                raise ValueError(f"Empty or invalid question at line {i}")
            yield item
        else:
            if line.strip():
                yield {"question": line.rstrip("\r\n")}


def connect(args):
    info = preset()
    config = info["retrieval"]
    data = Path(os.environ.get("OPERA_DATA_DIR", ROOT / "data"))
    metadata = {
        "opera": data / "opera/opera_corpus.meta",
        "nq": data / "nq/passages_metadata.jsonl",
    }.get(args.corpus)
    offsets = data / "nq/meta_offsets.npy" if args.corpus == "nq" else None
    servers = {
        "plan": args.plan_url,
        "analysis": args.analysis_url,
        "rewrite": args.rewrite_url,
    }
    check_models(servers)
    endpoints = {
        info["models"][k]["served_as"].removeprefix("opera-"): v
        for k, v in servers.items()
    }
    endpoints["search"] = args.retriever_url
    url = args.retriever_url.rstrip("/") + "/" + args.corpus + "/health"
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    health = response.json()
    size, revision, kind = CORPORA[args.corpus]
    if size != config["corpus_sizes"][args.corpus]:
        raise RuntimeError("Inconsistent corpus size in retrieval configuration")
    expected = dict(
        dataset=args.corpus,
        status="ok",
        dense_model="bge-m3",
        dense_dtype="float32",
        rerank_model=config["reranker"],
        rerank_candidates=config["candidates"],
        max_top_k=15,
        index_size=size,
        corpus_revision=revision,
        index_type=kind,
    )
    mismatches = [key for key, value in expected.items() if health.get(key) != value]
    if mismatches:
        raise RuntimeError(
            f"Check {args.corpus} retriever health. Unexpected {', '.join(mismatches)}"
        )
    return endpoints, load_index(args.corpus, metadata, offsets)


def answer(question, corpus, endpoints, index):
    """Do not pass a record ID or reference answers to any inference service."""
    with requests.Session() as session:
        session.trust_env = False
        api = QuestionClient(endpoints, corpus, session)
        result = run(
            question,
            planner_llm=Call(api, "plan"),
            analysis_llm=Call(api, "analysis"),
            rewrite_llm=Call(api, "rewrite"),
            retriever=api,
            page_index=index,
            mark=lambda phase: setattr(api, "phase", phase),
        )
        return result, api.events


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--corpus", choices=("opera", "nq", "multihoprag"), default="opera"
    )
    parser.add_argument("--plan-url", default="http://127.0.0.1:26711")
    parser.add_argument("--analysis-url", default="http://127.0.0.1:26712")
    parser.add_argument("--rewrite-url", default="http://127.0.0.1:26716")
    parser.add_argument(
        "--retriever-url",
        default="http://127.0.0.1:26920",
        help="Server URL without corpus suffix",
    )
    parser.add_argument(
        "--jsonl",
        action="store_true",
        help="Read objects containing only id and question from stdin",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print configuration without loading models or contacting services",
    )
    parser.add_argument(
        "--events",
        action="store_true",
        help="Include request hashes, cache hits, phases, token usage, and post-chain audit metadata in the output.",
    )
    parser.add_argument("question", nargs="?")
    a = parser.parse_args(argv)
    if a.dry_run:
        print(
            json.dumps(
                dict(preset=preset(), generation=settings()["config"], corpus=a.corpus),
                indent=2,
            )
        )
        return
    if a.jsonl and a.question is not None:
        parser.error("--jsonl reads stdin and does not take a question argument")
    stream = [a.question] if a.question is not None else sys.stdin
    clients = None
    for row in questions(stream, jsonl=a.jsonl):
        if clients is None:
            clients = connect(a)
        result, events = answer(row["question"], a.corpus, *clients)
        if a.events:
            row["events"] = events
            row["audit"] = result["audit"]
        row.update(answer=result["final_answer"], source=result["source"])
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if clients is None:
        parser.error("Supply at least one nonempty question")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        sys.exit(f"OPERA failed. {exc}")
