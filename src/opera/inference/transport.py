"""Question-local request cache and response checks from OPERA."""

from __future__ import annotations

import hashlib
import json
import time

import requests

from opera.prompts import FINAL_SYSTEM
from opera.schema import Document

CORPORA = {
    "opera": (1780294, "87bd2c38f7e90019332fcf448b895a19c29dc00e", "IndexFlatIP"),
    "nq": (21015324, "nq-wiki-21015324", "IndexIVFFlat"),
    "multihoprag": (609, "multihoprag-news-609", "IndexFlatIP"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(data):
    return (
        json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def check(ok, message):
    if not ok:
        raise ValueError(message)


class Call:
    def __init__(self, pair, role):
        self.pair, self.role = pair, role

    def generate(self, messages, **params):
        body = dict(model="opera-" + self.role, messages=messages, **params)
        value = self.pair.call(self.role, body)
        return value["choices"][0]["message"]["content"].strip()


class QuestionClient:
    """Keep the request history private to one invocation of the pipeline."""

    def __init__(self, servers, corpus, client):
        self.client = client
        self.corpus = corpus
        self.servers = servers
        self.history = {}
        self.events = []
        self.phase = "base"
        self.depth = 0

    def info(self):
        return {}

    def call(self, role, body):
        endpoint = self.servers[role].rstrip("/")
        url = endpoint + (
            f"/{self.corpus}/search" if role == "search" else "/v1/chat/completions"
        )
        depth = (
            self.depth
            if role == "analysis" and body["messages"][0]["content"] != FINAL_SYSTEM
            else 0
        )
        h = digest(encoded([role, body, depth]))
        cached = h in self.history
        if not cached:
            for attempt in range(3):
                try:
                    resp = self.client.post(
                        url, json=body, timeout=540, allow_redirects=False
                    )
                    break
                except (requests.ConnectionError, requests.Timeout):
                    if attempt == 2:
                        raise
                    time.sleep(0.5 * (attempt + 1))
            resp.raise_for_status()
            result = resp.json()
            if role != "search":
                check(
                    result["model"] == body["model"] and len(result["choices"]) == 1,
                    "Unexpected model or number of completions",
                )
            self.history[h] = result
        self.events.append(
            dict(
                phase=self.phase,
                role=role,
                key=h,
                cached=cached,
                usage=self.history[h].get("usage"),
                top_k=body.get("top_k"),
            )
        )
        return self.history[h]

    def search(self, query, *, top_k):
        self.depth = top_k
        data = self.call("search", dict(dataset=self.corpus, query=query, top_k=top_k))
        docs = data["documents"]
        check(
            data["query"] == query
            and data["dataset"] == self.corpus
            and all(
                d["metadata"]["dataset"] == self.corpus
                and d["metadata"]["rerank_candidates"] == 120
                for d in docs
            )
            and data["top_k"] == top_k
            and len(docs) == len({d["doc_id"] for d in docs}) == top_k,
            "Invalid hits",
        )
        return [
            Document(
                d["doc_id"],
                d["title"],
                d["content"],
                d["score"],
                j,
                dict(d["metadata"]),
            )
            for j, d in enumerate(docs, 1)
        ]
