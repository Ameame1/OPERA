#!/usr/bin/env python3
"""Build self-hosted BGE-M3 FAISS indexes and metadata for OOD benchmarks (MultiHopRAG / NQ)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

DIM = 1024
NQ_NLIST = 4096
NQ_NPROBE = 32
NQ_TRAIN_SIZE = 200_000


def iter_multihoprag(source: Path) -> Iterator[dict]:
    """Read MultiHopRAG corpus JSON array or JSONL and emit the required schema."""
    text = source.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    for i, row in enumerate(rows):
        title = str(row.get("title") or "").strip()
        body = str(row.get("contents") or row.get("body") or row.get("text") or "").strip()
        if not body:
            raise ValueError(f"Empty MultiHopRAG document body at index {i}")
        yield {
            "doc_id": f"multihop_rag_doc_{i}",
            "title": title,
            "contents": body,
            "source": str(row.get("source") or ""),
            "published_at": str(row.get("published_at") or ""),
        }


def iter_nq(source: Path) -> Iterator[dict]:
    """Read DPR psgs_w100.tsv or JSONL and emit the required NQ Wikipedia schema."""
    if source.suffix.lower() == ".tsv":
        with source.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for i, row in enumerate(reader, 1):
                yield {
                    "id": str(row.get("id") or i),
                    "title": str(row["title"]),
                    "text": str(row["text"]),
                }
    else:
        with source.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                yield {
                    "id": str(row.get("id") or i),
                    "title": str(row["title"]),
                    "text": str(row.get("text") or row.get("contents") or ""),
                }


def write_metadata(
    corpus: str, rows: Iterable[dict], out_dir: Path, *, source_path: Path | None = None
) -> tuple[int, list[str]]:
    """Write passages_metadata.jsonl (and meta_offsets.npy for NQ) plus index_config.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "passages_metadata.jsonl"
    if source_path is not None and source_path.resolve() == meta_path.resolve():
        raise ValueError(
            "Input corpus path must differ from output passages_metadata.jsonl"
        )
    offsets: list[int] = []
    texts: list[str] = []
    pos = 0
    with meta_path.open("wb") as out:
        for row in rows:
            title = row["title"].strip()
            if corpus == "nq":
                offsets.append(pos)
                body = row["text"].strip()
            else:
                body = row["contents"].strip()
            texts.append(f"{title}. {body}" if title and body else (title or body))
            raw = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
            out.write(raw)
            pos += len(raw)
    if corpus == "nq":
        np.save(out_dir / "meta_offsets.npy", np.asarray(offsets, dtype=np.int64))
        cfg = {
            "encoder_model": "BAAI/bge-m3",
            "index_type": "IndexIVFFlat",
            "metric": "INNER_PRODUCT",
            "dimension": DIM,
            "num_passages": len(texts),
            "index_params": {"nlist": NQ_NLIST, "nprobe": NQ_NPROBE},
        }
    else:
        cfg = {
            "encoder_model": "BAAI/bge-m3",
            "index_type": "IndexFlatIP",
            "metric": "INNER_PRODUCT",
            "dimension": DIM,
            "num_passages": len(texts),
        }
    (out_dir / "index_config.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
    )
    return len(texts), texts


def encode_and_index(
    corpus: str, texts: list[str], bge_dir: Path, out_dir: Path, *, device: str, batch_size: int
) -> None:
    import faiss
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(bge_dir, local_files_only=True)
    model = (
        AutoModel.from_pretrained(
            bge_dir,
            local_files_only=True,
            torch_dtype=torch.float32,
            use_safetensors=False,
        )
        .eval()
        .to(device)
    )

    def embed_batch(batch: list[str]) -> np.ndarray:
        with torch.inference_mode():
            enc = tokenizer(
                batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            cls = model(**enc).last_hidden_state[:, 0].float()
            return torch.nn.functional.normalize(cls, dim=-1).cpu().numpy().astype(np.float32)

    if corpus == "multihoprag":
        index = faiss.IndexFlatIP(DIM)
        for i in range(0, len(texts), batch_size):
            index.add(embed_batch(texts[i : i + batch_size]))
    else:
        quantizer = faiss.IndexFlatIP(DIM)
        index = faiss.IndexIVFFlat(quantizer, DIM, NQ_NLIST, faiss.METRIC_INNER_PRODUCT)
        rng = np.random.default_rng(0)
        sample_idx = np.sort(rng.choice(len(texts), size=min(NQ_TRAIN_SIZE, len(texts)), replace=False))
        train_vecs = []
        for i in range(0, len(sample_idx), batch_size):
            train_vecs.append(embed_batch([texts[j] for j in sample_idx[i : i + batch_size]]))
        index.train(np.concatenate(train_vecs, axis=0))
        for i in range(0, len(texts), batch_size):
            index.add(embed_batch(texts[i : i + batch_size]))
        index.nprobe = NQ_NPROBE

    faiss.write_index(index, str(out_dir / "faiss_index.bin"))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("multihoprag", "nq"), required=True)
    parser.add_argument("--input", type=Path, required=True, help="Source corpus JSON/JSONL/TSV")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination directory (e.g., data/multihoprag)")
    parser.add_argument("--bge", type=Path, default=Path("weights/bge-m3"), help="Local BAAI/bge-m3 directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Write passages_metadata.jsonl, index_config.json, and meta_offsets.npy without encoding",
    )
    args = parser.parse_args(argv)
    meta_target = (args.output_dir / "passages_metadata.jsonl").resolve()
    if args.input.resolve() == meta_target:
        raise ValueError(
            "Input corpus path must differ from output passages_metadata.jsonl"
        )
    rows = iter_multihoprag(args.input) if args.corpus == "multihoprag" else iter_nq(args.input)
    count, texts = write_metadata(
        args.corpus, rows, args.output_dir, source_path=args.input
    )
    if not args.metadata_only:
        encode_and_index(
            args.corpus, texts, args.bge, args.output_dir, device=args.device, batch_size=args.batch_size
        )
    print(f"Prepared {args.corpus}: {count} documents in {args.output_dir}")


if __name__ == "__main__":
    main()
