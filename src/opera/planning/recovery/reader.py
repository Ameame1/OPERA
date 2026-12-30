"""Evidence features and unchanged reader calls for optional inference repair."""

import re
from opera.schema import Document
from opera.repairs.verified_pipeline import PagesVerified
from ..controller import relation_doc, contains, norm

EMPTY = "Not found in retrieved documents"
STOP = set(
    "a an the and of or by where how is do was are be can did could which what to in for with has have who whose from into this that on as at year why person one named name given when were whom does s had".split()
)


def tokens(s):
    return set(norm(s).split()) - STOP


def clean(a):
    return " ".join(str(a or "").split()).strip()[:180]


def valid(a):
    return (
        bool(norm(a))
        and norm(a)
        not in {
            "no answer",
            "unknown",
            "not given",
            "insufficient information",
            "none",
            "n a",
            "unanswerable",
            norm(EMPTY),
        }
        and len(a) < 175
    )


def as_doc(d):
    return Document(**d)


def features(goal, answer, docs, accepted):
    a = norm(answer)
    keys = tokens(goal)
    scores = []
    hits = []
    for i, d in enumerate(docs, 1):
        val = max(-10.0, min(10.0, float(d.metadata.get("rerank_logit", d.score))))
        scores.append(val)
        title = norm(d.title)
        body = norm(d.content[:1500])
        if not a or not (contains(body, a) or contains(title, a)):
            continue
        coverage = len(keys.intersection(tokens(title + " " + body))) / max(
            len(keys), 1
        )
        inc = contains(title, a)
        rel = 0.0
        for sent in re.split(r"(?<=[.!?])\s+|\n", d.content[:1500]):
            if contains(norm(sent), a) or inc:
                rel = max(
                    rel,
                    len(keys.intersection(tokens(d.title + " " + sent)))
                    / max(len(keys), 1),
                )
        hits.append((val, i, coverage, inc, rel, d.doc_id))
    link = bool(valid(answer) and relation_doc(goal, answer, docs))
    inside = contains(norm(goal), a)
    vals = [
        float(accepted),
        min(5, len(a.split())),
        float(inside),
        float(link),
        max(scores, default=-10.0),
        (scores[0] - scores[1]) if len(scores) > 1 else 0.0,
        float(bool(hits)),
        min(len(hits), 6),
        sum(x[0] > 0 for x in hits),
        max((x[0] for x in hits), default=-10.0),
        1 / hits[0][1] if hits else 0.0,
        max((x[2] for x in hits), default=0.0),
        float(any(x[3] for x in hits)),
        max((x[4] for x in hits), default=0.0),
        len(keys),
        float(norm(answer) in ("yes", "no")),
        float(len(docs) > 8),
    ]
    return dict(
        answer=answer,
        features=vals,
        support=[x[-1] for x in hits],
        link=link,
        accepted=bool(accepted),
        best=vals[9],
        coverage=vals[13],
        echo=inside,
    )


class Reader(PagesVerified):
    def _validate_analysis_result(self, goal, docs, result):
        self.proposal = result.answer.strip() if result.is_sufficient() else ""
        return super()._validate_analysis_result(goal, docs, result)

    def read(self, question, goal, docs, prev):
        self.proposal = ""
        docs = docs[:15]
        x = self._analyze(question, goal, docs, prev)
        a = clean(x.answer if x.is_sufficient() else self.proposal)
        r = features(goal, a, docs, x.is_sufficient())
        r.update(
            raw=x.raw_response,
            ids=[d.doc_id for d in docs],
            titles=[d.title for d in docs],
        )
        return r

    def retrieve(self, q, goal, k):
        docs = self._retrieve_documents([q], top_k=k, max_docs=15)
        return self._rerank_documents_for_subgoal(docs, goal)[:15]
