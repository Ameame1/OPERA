"""BGE-M3 plus bge-reranker-v2-m3. Fixed 120 candidates and up to 15 output documents.

Only the query is embedded. Each incoming request runs one FAISS search.
OPERA and news use exact inner product. NQ uses its released IVF parameters.
The model, indices and metadata are supplied explicitly by the caller.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import pickle
import queue
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import faiss
import numpy as np

K = 15
POOL = 120
PAIR_CHAR_LIMIT = 1200
RERANKER_SHA = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"
DIM = 1024
SIZES = {"opera": 1_780_294, "nq": 21_015_324, "multihoprag": 609}
REVS = {
    "opera": "87bd2c38f7e90019332fcf448b895a19c29dc00e",
    "nq": "nq-wiki-21015324",
    "multihoprag": "multihoprag-news-609",
}
INDEX_SHA = "0a2ea20f40ee4654c2a7ab8e94084467e411629b300cd33ab6e71237aad07cc3"
META_SHA = "947da7c872a7f453ebf36bf407db7a8117d711a0566745126665dda8aca43faa"
BGE_SHA = "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
NQ_META_BYTES = 14_291_130_152


def check_digest(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch for {path.name}")


class DataOnly(pickle.Unpickler):
    """Only read plain containers in the pinned OPERA metadata."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError("Unexpected object in OPERA metadata")


def opera_metadata(path: Path):
    check_digest(path, META_SHA)
    with path.open("rb") as stream:
        docs = DataOnly(stream).load()
    if len(docs) != SIZES["opera"] or any(
        d["id"] != f"doc_{i}" for i, d in enumerate(docs)
    ):
        raise ValueError("OPERA document ID mismatch")

    def fetch(i):
        doc = docs[i]
        return doc["id"], doc["title"], doc["content"]

    return fetch


def load_index(path: Path, name: str, mapped: bool = False):
    if name == "opera":
        check_digest(path, INDEX_SHA)
    else:
        cfg = json.loads((path.parent / "index_config.json").read_bytes())
        if cfg.get("encoder_model") != "BAAI/bge-m3":
            raise ValueError(f"Unexpected {name} corpus or encoder")
    print("Reading", name, path.name, flush=True)
    flags = (
        faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY if mapped and name == "nq" else 0
    )
    idx = faiss.read_index(str(path), flags)
    if not (
        idx.d == DIM
        and idx.is_trained
        and idx.ntotal == SIZES[name]
        and idx.metric_type == faiss.METRIC_INNER_PRODUCT
    ):
        raise ValueError(f"Unexpected {name} FAISS header")
    if name == "nq":
        if (
            not isinstance(idx, faiss.IndexIVFFlat)
            or idx.nlist != 4096
            or cfg["index_params"]["nprobe"] != 32
        ):
            raise ValueError("Expected NQ IndexIVFFlat with nlist=4096, nprobe=32")
        idx.nprobe = 32
    elif not isinstance(idx, faiss.IndexFlatIP):
        raise ValueError(f"Expected {name} IndexFlatIP")
    print("FAISS ready", name, idx.ntotal, flush=True)
    return idx


def load_wiki(path: Path, offsets: Path, mapped: bool):
    meta_bytes = path.stat().st_size
    if meta_bytes <= 0:
        raise ValueError("Empty Wikipedia metadata file")
    offsets = np.load(offsets, allow_pickle=False)
    if (
        offsets.dtype != np.int64
        or offsets.shape != (SIZES["nq"],)
        or offsets[0] != 0
        or offsets[-1] >= meta_bytes
        or not np.all(offsets[:-1] < offsets[1:])
    ):
        raise ValueError("Wikipedia offsets mismatch")
    ends = np.append(offsets, meta_bytes)
    if mapped:
        with path.open("rb") as f:
            raw = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    else:
        raw = path.read_bytes()

    def fetch(i):
        row = json.loads(raw[ends[i] : ends[i + 1]])
        if row["id"] != str(i + 1):
            raise ValueError(f"Wikipedia metadata ID mismatch at {i}")
        return row["id"], row["title"], row["text"]

    if fetch(0)[1] != "Aaron" or fetch(SIZES["nq"] - 1)[1] != "Limelight centre":
        raise ValueError("Wrong Wikipedia dump")
    print("Wikipedia metadata ready", flush=True)
    return fetch


def load_news(path: Path):
    with path.open("rb") as stream:
        news = [json.loads(x) for x in stream]
    if len(news) != SIZES["multihoprag"] or any(
        r["doc_id"] != f"multihop_rag_doc_{i}" or not r["contents"].strip()
        for i, r in enumerate(news)
    ):
        raise ValueError("News metadata mismatch")

    def fetch(i):
        row = news[i]
        return row["doc_id"], row["title"], row["contents"]

    return fetch


class Encoder:
    def __init__(self, args):
        import torch
        from transformers import AutoModel, AutoTokenizer

        check_digest(args.bge / "pytorch_model.bin", BGE_SHA)
        self.torch = torch
        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = args.device
        self.tokenizer = AutoTokenizer.from_pretrained(args.bge, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(
                args.bge,
                local_files_only=True,
                torch_dtype=torch.float32,
                use_safetensors=False,
            )
            .eval()
            .to(args.device)
        )
        print("BGE-M3 ready", self.device, flush=True)

    def __call__(self, queries):
        with self.torch.inference_mode():
            inputs = self.tokenizer(
                queries,
                padding=True,
                truncation=True,
                max_length=8192,
                return_tensors="pt",
            )
            step = max(1, 8192 // inputs.input_ids.shape[1])
            vectors = []
            for i in range(0, len(queries), step):
                subset = {k: v[i : i + step].to(self.device) for k, v in inputs.items()}
                cls = self.model(**subset).last_hidden_state[:, 0].float()
                vectors.append(
                    self.torch.nn.functional.normalize(cls, dim=-1).cpu().numpy()
                )
            return np.concatenate(vectors)


class Batcher:
    """Combine concurrent requests without caching or skipping duplicate queries."""

    def __init__(self, compute, batch_size, wait_ms):
        self.compute = compute
        self.batch_size = batch_size
        self.wait = wait_ms / 1000
        self.jobs = queue.Queue()
        self.lock = threading.Lock()
        self.calls = self.failures = self.computed = 0
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def get(self, key):
        job = Future()
        with self.lock:
            self.calls += 1
        self.jobs.put((key, job))
        return job.result(timeout=1200)

    def stats(self):
        with self.lock:
            return dict(
                requests=self.calls,
                computed=self.computed,
                cached=0,
                waiting=self.jobs.qsize(),
                failures=self.failures,
            )

    def run(self):
        while True:
            jobs = [self.jobs.get()]
            end = time.monotonic() + self.wait
            while len(jobs) < self.batch_size:
                try:
                    jobs.append(self.jobs.get(timeout=max(0, end - time.monotonic())))
                except queue.Empty:
                    break
            try:
                result = self.compute([key for key, _ in jobs])
                if len(result) != len(jobs) or any(x is None for x in result):
                    raise RuntimeError("Incomplete retrieval batch")
            except Exception as exc:
                traceback.print_exc()
                with self.lock:
                    self.failures += len(jobs)
                for _, job in jobs:
                    job.set_exception(exc)
            else:
                with self.lock:
                    self.computed += len(jobs)
                for (_, job), hits in zip(jobs, result):
                    job.set_result(hits)


def pack_pair(query, passage):
    """Use XLM-R pair delimiters with a 384-token query cap and 512-token total."""
    q = query[:384]
    return [0, *q, 2, 2, *passage[: 508 - len(q)], 2]


class Reranker:
    def __init__(self, args):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = args.rerank_device
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.budget = args.rerank_tokens if self.device.startswith("cuda") else 2048
        check_digest(args.reranker / "model.safetensors", RERANKER_SHA)
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.reranker, local_files_only=True
        )
        tok = self.tokenizer
        if (tok.bos_token_id, tok.pad_token_id, tok.eos_token_id) != (0, 1, 2):
            raise ValueError("Expected XLM-R tokens")
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                args.reranker,
                local_files_only=True,
                use_safetensors=True,
                torch_dtype=self.dtype,
            )
            .eval()
            .to(self.device)
        )
        print("Loaded bge-reranker-v2-m3", self.device, self.dtype, flush=True)

    def __call__(self, requests):
        torch = self.torch
        if not requests or any(len(pool) != POOL for _, pool in requests):
            raise ValueError("Reranking requires exactly 120 candidates")
        queries = self.tokenizer(
            [query for query, _ in requests],
            truncation=True,
            add_special_tokens=False,
            max_length=384,
        )["input_ids"]
        docs = self.tokenizer(
            [text for _, pool in requests for text in pool],
            truncation=True,
            add_special_tokens=False,
            max_length=512,
        )["input_ids"]
        pairs = [pack_pair(queries[i // POOL], p) for i, p in enumerate(docs)]
        order = sorted(range(len(pairs)), key=lambda i: -len(pairs[i]))
        offset = 0
        parts = []
        with torch.inference_mode():
            while offset < len(order):
                pad_length = 8 * ((len(pairs[order[offset]]) + 7) // 8)
                n = min(256, max(1, self.budget // pad_length))
                ids = order[offset : offset + n]
                packed = self.tokenizer.pad(
                    {"input_ids": [pairs[i] for i in ids]},
                    padding=True,
                    pad_to_multiple_of=8,
                    return_tensors="pt",
                    return_attention_mask=True,
                ).to(self.device)
                parts.append(self.model(**packed).logits.flatten().float())
                offset += len(ids)
            logits = torch.cat(parts).cpu().numpy()
        if logits.size != len(order) or not np.isfinite(logits).all():
            raise RuntimeError("Invalid reranker scores")
        # Restore the initial FAISS order before sorting each pool. No sigmoid.
        raw = np.empty(len(order), dtype=np.float32)
        raw[order] = logits
        return raw.reshape(len(requests), POOL).tolist()


class Service:
    def __init__(self, args):
        self.args = args
        self.index = {}
        self.fetch = {}
        with ThreadPoolExecutor(2) as pool:
            if args.corpus == "news":
                name = "multihoprag"
                index = pool.submit(load_index, args.news / "faiss_index.bin", name)
                docs = pool.submit(load_news, args.news / "passages_metadata.jsonl")
            elif args.corpus == "opera":
                index = pool.submit(load_index, args.index, "opera")
                docs = pool.submit(opera_metadata, args.metadata)
                name = "opera"
            else:
                name = "nq"
                index = pool.submit(
                    load_index, args.nq / "faiss_index.bin", name, args.mmap
                )
                docs = pool.submit(
                    load_wiki,
                    args.nq / "passages_metadata.jsonl",
                    args.offsets,
                    args.mmap,
                )
                self.index["multihoprag"] = load_index(
                    args.news / "faiss_index.bin", "multihoprag"
                )
                self.fetch["multihoprag"] = load_news(
                    args.news / "passages_metadata.jsonl"
                )
            self.encoder = Encoder(args)
            self.rank_model = Reranker(args)
            self.index[name] = index.result()
            self.fetch[name] = docs.result()
        self.dense = Batcher(self.compute, args.batch_size, args.wait_ms)
        self.rerank = Batcher(
            self.rank_model, args.rerank_batch_size, args.rerank_wait_ms
        )

    def compute(self, keys):
        faiss.omp_set_num_threads(self.args.threads)
        vectors = self.encoder([q for _, q in keys])
        if vectors.shape != (len(keys), DIM) or not np.allclose(
            np.linalg.norm(vectors, axis=-1), 1.0, atol=0.001
        ):
            raise ValueError("Invalid BGE-M3 embeddings")
        outputs = [None] * len(keys)
        for dataset, index in self.index.items():
            batch = [i for i, (d, _) in enumerate(keys) if d == dataset]
            if not batch:
                continue
            scores, ids = index.search(vectors[batch], POOL)
            for pos, row_ids, row_scores in zip(batch, ids, scores, strict=True):
                if (
                    len(set(row_ids)) != POOL
                    or row_ids.min() < 0
                    or row_ids.max() >= SIZES[dataset]
                    or not np.isfinite(row_scores).all()
                    or (np.diff(row_scores) > 0).any()
                ):
                    raise ValueError("Invalid FAISS result")
                outputs[pos] = [
                    (int(i), float(s)) for i, s in zip(row_ids, row_scores, strict=True)
                ]
        return outputs

    def search(self, dataset, data):
        if not isinstance(data, dict) or set(data) - {"query", "top_k", "dataset"}:
            raise ValueError("Only query, top_k and dataset are accepted")
        q, k = data.get("query"), data.get("top_k", K)
        allowed = (None, dataset)
        if dataset == "opera":
            allowed += ("hotpotqa", "2wiki", "musique")
        if dataset not in self.index or data.get("dataset") not in allowed:
            raise ValueError("Mismatched corpus")
        if (
            not isinstance(q, str)
            or not q.strip()
            or len(q) > 65536
            or type(k) is not int
            or k not in (5, 10, 15)
        ):
            raise ValueError("Expected a nonempty query and top_k=5, 10 or 15")
        pool = self.dense.get((dataset, q))
        if len(pool) != POOL or len({item[0] for item in pool}) != POOL:
            raise RuntimeError("Invalid dense pool")
        passages = [self.fetch[dataset](idx) for idx, _ in pool]
        if any(not text or not text.strip() for _, _, text in passages):
            raise RuntimeError("Empty candidate in corpus")
        pieces = [
            (title + ". " + text)[:PAIR_CHAR_LIMIT] for _, title, text in passages
        ]
        scores = self.rerank.get((q, pieces))
        if len(scores) != POOL or not all(math.isfinite(v) for v in scores):
            raise RuntimeError("Invalid rerank pool")
        docs = []
        for rank, i in enumerate(sorted(range(POOL), key=lambda i: -scores[i])[:k], 1):
            idx, dense_score = pool[i]
            source, title, text = passages[i]
            docs.append(
                dict(
                    doc_id=source if dataset == "opera" else f"doc_{dataset}_{idx}",
                    title=title,
                    content=text,
                    score=scores[i],
                    rank=rank,
                    metadata=dict(
                        title=title,
                        source_id=source,
                        dataset=dataset,
                        dense_rank=i + 1,
                        dense_score=dense_score,
                        arm="rerank",
                        rerank_candidates=POOL,
                        rerank_logit=scores[i],
                    ),
                )
            )
        return dict(query=q, top_k=k, dataset=dataset, documents=docs)

    def health(self, dataset=None):
        if dataset is None:
            return dict(
                status="ok",
                arm="rerank",
                rerank_candidates=POOL,
                dense_model="bge-m3",
                rerank_model="bge-reranker-v2-m3",
                max_top_k=K,
                score_type="logit",
                datasets={name: self.health(name) for name in self.index},
            )
        idx = self.index[dataset]
        return dict(
            status="ok",
            service="opera_retriever_server",
            arm="rerank",
            dataset=dataset,
            corpus_revision=REVS[dataset],
            index_size=idx.ntotal,
            dim=idx.d,
            index_sha256=INDEX_SHA if dataset == "opera" else None,
            metadata_sha256=META_SHA if dataset == "opera" else None,
            device=self.args.device,
            dense_dtype="float32",
            tf32=False,
            dense_model="bge-m3",
            dense_model_sha256=BGE_SHA,
            rerank_model="bge-reranker-v2-m3",
            rerank_model_sha256=RERANKER_SHA,
            rerank_device=self.args.rerank_device,
            rerank_dtype="float16"
            if self.args.rerank_device.startswith("cuda")
            else "float32",
            rerank_char_limit=PAIR_CHAR_LIMIT,
            rerank_query_tokens=384,
            rerank_pair_tokens=512,
            score_type="logit",
            rerank=self.rerank.stats(),
            rerank_candidates=POOL,
            max_top_k=K,
            dense=self.dense.stats(),
            index_type=type(idx).__name__,
            nprobe=idx.nprobe if dataset == "nq" else None,
            faiss_device="cpu",
            mmap=bool(dataset == "nq" and self.args.mmap),
        )


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, status, data):
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def route(self, suffix):
        path = urlsplit(self.path).path.rstrip("/")
        return next(
            (d for d in self.server.service.index if path == f"/{d}/{suffix}"), None
        )

    def do_GET(self):
        name = self.route("health")
        if name or self.path == "/health":
            self.send_json(200, self.server.service.health(name))
        else:
            self.send_error(404)

    def do_POST(self):
        name = self.route("search")
        if not name:
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1048576:
                raise ValueError("Bad Content-Length")
            payload = json.loads(self.rfile.read(length))
            response = self.server.service.search(name, payload)
        except (KeyError, ValueError) as exc:
            return self.send_json(400, dict(error=str(exc)))
        except Exception as exc:
            traceback.print_exc()
            return self.send_json(500, dict(error=type(exc).__name__))
        self.send_json(200, response)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", choices=("opera", "ood", "news"), required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=23881)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--wait-ms", type=int, default=6)
    p.add_argument(
        "--bge",
        type=Path,
        required=True,
        help="Local BAAI/bge-m3 folder with original pytorch_model.bin",
    )
    p.add_argument("--index", type=Path, help="OPERA opera_corpus.index")
    p.add_argument("--metadata", type=Path, help="OPERA opera_corpus.meta")
    p.add_argument("--nq", type=Path, help="NQ Wikipedia index folder")
    p.add_argument("--news", type=Path, help="MultiHopRAG news index folder")
    p.add_argument("--offsets", type=Path, help="NQ JSONL byte offsets as int64 .npy")
    p.add_argument(
        "--mmap", action="store_true", help="Memory map Wikipedia IVF lists and text"
    )
    p.add_argument("--reranker", type=Path, required=True)
    p.add_argument(
        "--rerank-device", default=None, help="Defaults to the encoder device"
    )
    p.add_argument("--rerank-batch-size", type=int, default=8)
    p.add_argument("--rerank-wait-ms", type=int, default=4)
    p.add_argument("--rerank-tokens", type=int, default=24576)
    args = p.parse_args(argv)
    args.rerank_device = args.rerank_device or args.device
    if args.corpus == "ood":
        args.mmap = True
    if (
        args.rerank_batch_size < 1
        or args.rerank_wait_ms < 0
        or args.rerank_tokens < 512
    ):
        p.error("Invalid rerank batch settings")
    if args.threads < 1 or args.batch_size < 1 or args.wait_ms < 0:
        p.error("Invalid threads or batch settings")
    required = (
        ("index", "metadata") if args.corpus == "opera" else ("nq", "news", "offsets")
    )
    if args.corpus == "news":
        required = ("news",)
    for key in required:
        if not getattr(args, key):
            p.error(f"--{key} required for {args.corpus}")
    return args


def main():
    args = parse_args()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS=str(args.threads),
        OMP_NUM_THREADS=str(args.threads),
    )
    service = Service(args)
    with Server((args.host, args.port), Handler) as server:
        server.service = service
        print("Ready", json.dumps(service.health()), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
