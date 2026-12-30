#!/usr/bin/env bash
# Start one local service in the foreground on one assigned GPU.
set -euo pipefail

SNAP="$(cd -- "$(dirname -- "$0")" && pwd -P)"

usage() {
    echo "Usage: service.sh plan|analysis|rewrite|opera|ood|news"
}

if [[ $# != 1 ]]; then
    usage >&2
    exit 2
fi
case "$1" in
    -h|--help) usage; exit 0 ;;
    plan) alias_name=plan; port=26711; mem=.64 ;;
    analysis) alias_name=analysis; port=26712; mem=.76 ;;
    rewrite) alias_name=rewrite; port=26716; mem=.63 ;;
    opera|ood|news) port=26920 ;;
    *) usage >&2; exit 2 ;;
esac

export OPERA_WEIGHTS_DIR="${OPERA_WEIGHTS_DIR:-$SNAP/weights}"
export OPERA_DATA_DIR="${OPERA_DATA_DIR:-$SNAP/data}"
export PYTHONPATH="$SNAP/src" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
py="${PYTHON:-python}"
"$py" -B "$SNAP/verify.py" --component "$1"

# Resolve the directory before vLLM interprets a relative path as a Hub model ID.
weights="$(cd -- "$OPERA_WEIGHTS_DIR" && pwd -P)"
case "$1" in
    opera|ood|news)
        data="$(cd -- "$OPERA_DATA_DIR" && pwd -P)"
        case "$1" in
            opera)
                args=(--index "$data/opera/opera_corpus.index"
                      --metadata "$data/opera/opera_corpus.meta") ;;
            ood)
                args=(--nq "$data/nq" --news "$data/multihoprag"
                      --offsets "$data/nq/meta_offsets.npy" --mmap) ;;
            news)
                args=(--news "$data/multihoprag") ;;
        esac
        exec "$py" -Bu "$SNAP/bin/search.py" --host 127.0.0.1 --device cuda:0 \
            --rerank-device cuda:0 --threads 8 --bge "$weights/bge-m3" \
            --reranker "$weights/bge-reranker-v2-m3" --batch-size 48 --wait-ms 20 \
            --rerank-batch-size 8 --rerank-wait-ms 4 --rerank-tokens 16384 \
            --corpus "$1" --port "${PORT:-$port}" "${args[@]}" ;;
esac
exec "$py" -Bu "$SNAP/bin/serve.py" --model "$weights/$1" \
    --served-model-name "opera-$alias_name" --host 127.0.0.1 --port "${PORT:-$port}" \
    --dtype bfloat16 --enforce-eager --no-enable-prefix-caching \
    --gpu-memory-utilization "$mem" --max-model-len 16384 --max-num-batched-tokens 16384 \
    --max-num-seqs 96 --disable-uvicorn-access-log
