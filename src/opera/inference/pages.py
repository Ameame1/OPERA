"""Corpus-only OPERA page context for jointly ranked retrieval.

Use the same title selection, deduplication, context budget, and provenance
fields for OPERA and NQ. NQ uses zero-based document IDs on the wire and
one-based source IDs in Wikipedia. News articles are already single records.
"""

from __future__ import annotations

import json
import mmap
from pathlib import Path

from opera.repairs import pages

NQ_ROWS = 21_015_324


def _wiki_fetch(metadata, offsets):
    import numpy as np

    path = Path(metadata)
    meta_bytes = path.stat().st_size
    starts = np.load(offsets, mmap_mode="r", allow_pickle=False)
    if (
        starts.shape != (NQ_ROWS,)
        or starts.dtype != np.int64
        or starts[0] != 0
        or meta_bytes <= 0
        or starts[-1] >= meta_bytes
    ):
        raise ValueError("Unexpected NQ metadata or offsets")
    with path.open("rb") as f:
        raw = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def fetch(i):
        lo = int(starts[i])
        hi = int(starts[i + 1]) if i + 1 < NQ_ROWS else meta_bytes
        if not 0 <= lo < hi <= meta_bytes:
            raise ValueError(f"Bad Wikipedia metadata offset at {i}")
        row = json.loads(raw[lo:hi])
        return row["id"], row["title"], row["text"]

    if fetch(0)[1] != "Aaron" or fetch(NQ_ROWS - 1)[1] != "Limelight centre":
        raise ValueError("Wrong NQ Wikipedia dump")
    return fetch


class NQPageIndex(pages.PageIndex):
    """Read a local ±8 row window without indexing all Wikipedia titles."""

    def __init__(self, fetch, count=NQ_ROWS):
        self.fetch = fetch
        self.count = count

    def lookup(self, name: str) -> list[dict]:
        return []

    def _read(self, i):
        source, title, text = self.fetch(i)
        if str(source) != str(i + 1):
            raise ValueError(f"Wikipedia source ID mismatch at {i}")
        return {"id": f"doc_nq_{i}", "title": title, "content": text}

    def neighbors(self, seed):
        row = int(seed.doc_id.removeprefix("doc_nq_"))
        if not 0 <= row < self.count:
            raise ValueError("NQ ID outside corpus")
        current = self._read(row)
        if (
            current["id"] != seed.doc_id
            or current["title"] != seed.title
            or current["content"] != seed.content
            or str(seed.metadata.get("source_id", row + 1)) != str(row + 1)
        ):
            raise ValueError("Mismatch between retrieval and NQ corpus")
        for step in range(1, 9):
            for i in (row - step, row + step):
                if 0 <= i < self.count:
                    other = self._read(i)
                    if other["title"] == seed.title:
                        yield other


class NewsPageIndex:
    """Each MultiHop-RAG news document already represents a full article."""

    def extend(self, docs, subgoal, limit=1500):
        return docs

    def lookup(self, name: str) -> list[dict]:
        return []


def load_index(corpus: str, metadata=None, offsets=None, *, fetch=None, records=None):
    """Build once per corpus, then share across all reader threads."""
    if corpus in {"opera", "hotpotqa", "2wiki", "musique"}:
        return pages.load_index(metadata, records=records)
    if corpus == "nq":
        if fetch is None:
            fetch = _wiki_fetch(metadata, offsets)
        return NQPageIndex(fetch)
    if corpus == "multihoprag":
        return NewsPageIndex()
    raise ValueError(f"Unknown corpus {corpus!r}")
