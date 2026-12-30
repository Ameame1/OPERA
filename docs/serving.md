# Setup

Use Linux, Python 3.12, and BF16-capable NVIDIA GPUs. Stage the [model files](../configs/weights.json) under `weights/{plan,analysis,rewrite,bge-m3,bge-reranker-v2-m3}/`, or set `OPERA_WEIGHTS_DIR` and `OPERA_DATA_DIR` in each terminal to override `weights/` and `data/`.

```bash
python -m pip install -r requirements-client.txt -r requirements-model.txt -r requirements-search.txt

# Download OPERA agent checkpoints
hf download Ameame1002/OPERA --local-dir weights/opera_hub
ln -sfn "$(pwd)/weights/opera_hub/OPERA-Plan-Qwen2.5-7B" weights/plan
ln -sfn "$(pwd)/weights/opera_hub/OPERA-Analysis-Qwen2.5-7B" weights/analysis
ln -sfn "$(pwd)/weights/opera_hub/OPERA-Rewrite-Qwen2.5-3B" weights/rewrite

# Download dense retriever and reranker
hf download BAAI/bge-m3 --local-dir weights/bge-m3
hf download BAAI/bge-reranker-v2-m3 --local-dir weights/bge-reranker-v2-m3

# Download unified 1.78M FAISS retrieval corpus
hf download Ameame1002/OPERA opera_corpus.index opera_corpus.meta \
  --repo-type dataset --local-dir data/opera

python verify.py --full
```

Run one command per terminal on the same host:

```bash
CUDA_VISIBLE_DEVICES=0 ./service.sh plan
CUDA_VISIBLE_DEVICES=1 ./service.sh analysis
CUDA_VISIBLE_DEVICES=2 ./service.sh rewrite
CUDA_VISIBLE_DEVICES=3 ./service.sh opera
```

| Dataset | Retrieval service | Client flag |
| --- | --- | --- |
| HotpotQA, 2WikiMultiHopQA, MuSiQue | `opera` | `--corpus opera` |
| Natural Questions | `ood` | `--corpus nq` |
| MultiHopRAG | `news` or `ood` | `--corpus multihoprag` |

For `news` and `ood`, only the unified 1.78M multi-hop index (`data/opera`) is hosted directly on Hugging Face Datasets and strictly SHA-256 pinned by default. Build the optional OOD indexes locally from the official source corpora using [scripts/build_ood_index.py](../scripts/build_ood_index.py):

```bash
# MultiHopRAG (609 articles -> data/multihoprag/)
python scripts/build_ood_index.py \
  --corpus multihoprag \
  --input /path/to/multihoprag_corpus.json \
  --output-dir data/multihoprag \
  --bge weights/bge-m3

# Natural Questions (DPR psgs_w100.tsv, 21,015,324 passages -> data/nq/)
python scripts/build_ood_index.py \
  --corpus nq \
  --input /path/to/psgs_w100.tsv \
  --output-dir data/nq \
  --bge weights/bge-m3
```

Required OOD directory schema (validated structurally at startup; pass `python verify.py --component all --strict-ood` to enforce pinned reference digests):

- **`data/multihoprag/`**: `faiss_index.bin` (`IndexFlatIP`, dim 1024, 609 rows, L2-normalized `BAAI/bge-m3`), `index_config.json` (`{"encoder_model": "BAAI/bge-m3"}`), and `passages_metadata.jsonl` (609 JSONL lines with `doc_id` = `"multihop_rag_doc_0"` .. `"multihop_rag_doc_608"`, `title`, and non-empty `contents`).
- **`data/nq/`**: `faiss_index.bin` (`IndexIVFFlat`, dim 1024, 21,015,324 rows, `nlist=4096`, inner product), `index_config.json` (`{"encoder_model": "BAAI/bge-m3", "index_params": {"nprobe": 32}}`), `passages_metadata.jsonl` (21,015,324 JSONL lines with `id` = `"1"` .. `"21015324"`, `title`, `text` from DPR `psgs_w100.tsv`), and `meta_offsets.npy` (`int64` starting byte offsets for each JSONL line).

The indexes are searched separately.

## Health checks

```bash
for port in 26711 26712 26716; do
    curl -fsS "http://127.0.0.1:$port/v1/models"
done
curl -fsS http://127.0.0.1:26920/opera/health
```

[Inference settings](../configs/checkpoints.json) use BGE-M3 dense retrieval, `bge-reranker-v2-m3` reranking over 120 candidates, adaptive retrieval depths (5 / 10 / 15 across retries), same-page context expansion (`pages-verified`), single-hop routing with independent normalized token-sequence grounding (`grounding.py`), post-chain evidence verification (`repairs/`), bridge recovery (`safe_bridge`), a calibrated agreement guard (`gate_model.json`, fitted on 2,000 and validated on 500 MuSiQue training examples), and conditional evidence rereading (`joint`). This repository is an inference and evaluation release (training scripts are not included). Pass `--events` to `./run.sh` to include per-call event traces and in-step / post-chain rule-override `audit` metadata in the output JSONL.
