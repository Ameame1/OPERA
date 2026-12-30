"""Join nearby fragments of a retrieved page, using only the official corpus."""

from __future__ import annotations

import bisect
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import hashlib

from ..retriever import _DocumentUnpickler
from .date_compare import _base
from . import binding
from .page_binding import contains


_SHA256 = "947da7c872a7f453ebf36bf407db7a8117d711a0566745126665dda8aca43faa"


def load_index(path: str, records=None):
    """Validate the official corpus even when using the HTTP retriever."""
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for buf in iter(lambda: stream.read(8 << 20), b""):
            h.update(buf)
        if h.hexdigest() != _SHA256:
            raise ValueError("Expected the pinned OPERA corpus metadata")
        if records is None:
            stream.seek(0)
            records = _DocumentUnpickler(stream).load()
    if len(records) != 1_780_294:
        raise ValueError("Unexpected corpus size")
    return PageIndex(records)


class PageIndex:
    def __init__(self, records):
        self.records = records
        self.pages = defaultdict(list)
        for i, doc in enumerate(records):
            self.pages[doc["title"]].append(i)

        self.by_base = defaultdict(list)
        for title in self.pages:
            self.by_base[_base(title)].append(title)

    def lookup(self, name: str) -> list[dict]:
        """Fetch all exact and parenthetically qualified pages in corpus order."""
        rows = sorted(
            i for title in self.by_base.get(_base(name), ()) for i in self.pages[title]
        )
        return [
            {
                "doc_id": self.records[i]["id"],
                "content": self.records[i]["content"],
                "title": self.records[i]["title"],
            }
            for i in rows
        ]

    def neighbors(self, seed):
        row = int(seed.doc_id.removeprefix("doc_"))
        doc = self.records[row]
        if (doc["id"], doc["title"], doc["content"]) != (
            seed.doc_id,
            seed.title,
            seed.content,
        ):
            raise ValueError("Mismatch between scorer and official corpus")
        page = self.pages[seed.title]
        i = bisect.bisect_left(page, row)
        candidates = page[max(0, i - 8) : i] + page[i + 1 : i + 9]
        for k in sorted(candidates, key=lambda k: (abs(k - row), k)):
            yield self.records[k]

    def extend(self, docs, subgoal, limit=1500):
        """Never displace an original hit. Append up to five short page extracts."""
        if not docs:
            return docs
        query = binding.norm(binding.main_question(subgoal))
        seen_contents = {" ".join(d.content.casefold().split()) for d in docs}
        seen_titles = set()
        result = list(docs)
        for i, doc in enumerate(docs):
            if len(seen_titles) >= 2:
                break
            if doc.title in seen_titles or not doc.title:
                continue
            title = binding.norm(doc.title)
            if i and (len(title) < 3 or not contains(query, title)):
                continue
            seen_titles.add(doc.title)
            if len(doc.content) > limit - 20:
                continue
            additions, ids = [], []
            size = len(doc.content)
            for nb in self.neighbors(doc):
                text = nb["content"].strip()
                normalized = " ".join(text.casefold().split())
                if (
                    not text
                    or normalized in seen_contents
                    or size + len(text) + 1 > limit
                ):
                    continue
                if len(normalized) >= 30 and normalized in doc.content.casefold():
                    continue
                additions.append(text)
                ids.append(nb["id"])
                seen_contents.add(normalized)
                size += len(text) + 1
                if len(ids) == 5:
                    break
            if ids:
                result[i] = replace(
                    doc,
                    content="\n".join([doc.content, *additions]),
                    metadata={**doc.metadata, "same_title_ids": ids},
                )
        return result
