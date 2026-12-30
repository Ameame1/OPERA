"""Exact match and token F1 for one prediction and one reference."""

from collections import Counter
import re
import string

PUNCT = str.maketrans("", "", string.punctuation)


def tokens(value):
    return re.sub(r"\b(a|an|the)\b", " ", value.lower().translate(PUNCT)).split()


def metric(prediction, ref):
    p, g = tokens(prediction), tokens(ref)
    em = int(p == g) if g else int(prediction.lower().strip() == ref.lower().strip())
    if (
        not p
        or not g
        or " ".join(p) in ("yes", "no", "noanswer")
        or " ".join(g) in ("yes", "no", "noanswer")
    ):
        return em, float(em)
    overlap = sum((Counter(p) & Counter(g)).values())
    return em, 2 * overlap / (len(p) + len(g))
