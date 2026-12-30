"""Validate a local installation of OPERA assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
AGENTS = ("plan", "analysis", "rewrite")
CORPORA = {
    "opera": ("opera",),
    "news": ("multihoprag",),
    "ood": ("nq", "multihoprag"),
}
RETRIEVERS = ("bge-m3", "bge-reranker-v2-m3")


def read(name):
    return json.loads((ROOT / "configs" / name).read_bytes())


def paths(component, weights, data):
    """Select the artifacts required for one service or evaluation suite."""
    agents = AGENTS if component in ("main", "all", "agents") else (component,)
    retrieval = component in ("main", "all", *CORPORA)
    for name, item in read("weights.json").items():
        prefix, family, rel = name.split("/", 2)
        if prefix != "weights":
            raise ValueError("Invalid weights manifest")
        if family in agents or (retrieval and family in RETRIEVERS):
            yield weights / family / rel, item, True
    if retrieval:
        sets = CORPORA.get(
            component,
            ("opera",) if component == "main" else ("opera", "nq", "multihoprag"),
        )
        for name, item in read("corpora.json").items():
            corpus_name = name.split("/")[0]
            if corpus_name in sets:
                # Released OPERA corpus is strictly pinned; self-built OOD corpora
                # (nq, multihoprag) are validated structurally unless --strict-ood is set.
                yield data / name, item, (corpus_name == "opera")


def check(component, weights, data, full=False, strict_ood=False):
    selected = list(paths(component, weights, data))
    if not selected:
        raise ValueError(f"Unknown component {component}")
    errors = []
    hashed = 0
    for path, item, pinned in selected:
        enforce_digest = pinned or strict_ood
        if not path.is_file():
            errors.append(f"Missing file {path}")
        elif not enforce_digest:
            if path.stat().st_size <= 0:
                errors.append(f"Empty file {path}")
            elif path.name == "index_config.json":
                try:
                    cfg = json.loads(path.read_bytes())
                except ValueError:
                    errors.append(f"Invalid JSON in {path}")
                else:
                    if cfg.get("encoder_model") != "BAAI/bge-m3":
                        errors.append(f"Unexpected encoder_model in {path}")
        elif path.stat().st_size != item["bytes"]:
            errors.append(f"Unexpected size for {path}")
        elif full or item["bytes"] <= 16 * 1024**2:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
                    errors.append(f"SHA-256 mismatch for {path}")
                hashed += 1
    if errors:
        raise ValueError(
            "\n".join(errors[:8])
            + (
                f"\n{len(errors) - 8} more missing or invalid files"
                if len(errors) > 8
                else ""
            )
        )
    return len(selected), hashed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--component",
        default="main",
        choices=("main", "all", "agents", *AGENTS, *CORPORA),
        help="main checks the three agents and OPERA search. all adds NQ and MultiHopRAG.",
    )
    cli.add_argument(
        "--full",
        action="store_true",
        help="Hash every file, including all weight shards and index files",
    )
    cli.add_argument(
        "--strict-ood",
        action="store_true",
        help="Also enforce pinned byte sizes and SHA-256 digests on self-built NQ/MultiHopRAG corpora",
    )
    cli.add_argument(
        "--weights-dir",
        type=Path,
        default=Path(os.getenv("OPERA_WEIGHTS_DIR", ROOT / "weights")),
    )
    cli.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.getenv("OPERA_DATA_DIR", ROOT / "data")),
    )
    args = cli.parse_args()
    try:
        files, hashed = check(
            args.component,
            args.weights_dir,
            args.data_dir,
            args.full,
            strict_ood=args.strict_ood,
        )
    except (ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    print(
        f"Verified {files} file sizes and {hashed} SHA-256 digests for {args.component}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
