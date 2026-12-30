"""Repair unresolved steps using retrieved evidence."""

from collections import Counter
from functools import lru_cache
import json
import math
import re
from pathlib import Path

from .reader import EMPTY, valid, as_doc, features, tokens, clean
from opera.utils import extract_json
from opera.repairs import finalize
from opera.repairs.verify import verify
from ..controller import norm, contains


@lru_cache(maxsize=1)
def gate():
    return json.loads(Path(__file__).with_name("gate_model.json").read_bytes())


def confidence(z):
    g = gate()
    y = g["b"][0] + sum(
        b * (x - m) / s
        for b, x, m, s in zip(g["b"][1:], z["features"], g["mu"], g["sd"], strict=True)
    )
    return 1 / (1 + math.exp(-min(30, max(-30, y))))


def previous(t, j):
    return {
        s["step_id"]: s["final_answer"]
        for s in t["steps"][:j]
        if s["status"] == "completed" and s["final_answer"]
    }


def diagnose(t):
    """Identify an unfilled step or a weakly supported answer, with no reference fields."""
    results = []
    g = iter(t["gate_audit"])
    for j, s in enumerate(t["steps"]):
        attempts = [x for x in s["attempts"] if x["top_k"]]
        if not attempts:
            continue
        logs = [next(g) for x in attempts]
        cand = clean(s["final_answer"])
        backup = logs[-1]["action"] == "keep_first"
        valid_old = s["status"] == "completed" and valid(cand)
        a = attempts[0] if backup else attempts[-1]
        docs = [as_doc(d) for d in a["documents"][:15]]
        ev = features(s["filled_subgoal"], cand, docs, valid_old)
        p = confidence(ev) if valid_old else 0.0
        seen = {d["doc_id"] for a0 in attempts for d in a0["documents"]}
        trigger = (
            "failed"
            if not valid_old
            else (
                "backup"
                if backup
                else (
                    "unsupported"
                    if not ev["support"]
                    else (
                        "low_support"
                        if not ev["link"]
                        and (p < 0.38 or (not logs[-1]["bound_direct"] and p < 0.70))
                        else "accepted"
                    )
                )
            )
        )
        results.append(
            dict(
                j=j,
                reason=trigger,
                old=cand,
                prior=p,
                link=ev["link"],
                covered=bool(ev["support"]),
                seen=sorted(seen),
                rejected=[z["candidate"] for z in logs if valid(z["candidate"])],
            )
        )
    assert next(g, None) is None
    if not results:
        return None, None
    first = next((x for x in results if x["reason"] == "failed"), None)
    if first is None:
        risks = [x for x in results if x["reason"] != "accepted"]
        first = min(risks, key=lambda x: (x["prior"], -x["j"]), default=None)
    if first is None and t["final_answer"] == EMPTY:
        first = results[-1]
    if first is None:
        return None, None
    bridge = first
    parents = t["steps"][first["j"]]["dependencies"]
    if parents and first["reason"] != "failed":
        near = [
            z
            for z in results
            if t["steps"][z["j"]]["step_id"] in parents
            and z["prior"] < 0.58
            and not z["link"]
            and z["j"] < first["j"]
        ]
        if near:
            bridge = min(near, key=lambda z: z["prior"])
    return first, bridge


def contexts(t, j):
    """Use only earlier evidence for disambiguation, without assuming the failed answer."""
    parent = t["steps"][j]
    pieces = []
    for s in t["steps"][:j]:
        if s["step_id"] not in parent["dependencies"]:
            continue
        a = s["final_answer"]
        if not valid(a):
            continue
        snippet = ""
        for at in reversed(s["attempts"]):
            for d in at["documents"][:6]:
                if contains(norm(d["content"]), norm(a)) or contains(
                    norm(d["title"]), norm(a)
                ):
                    snippet = d["title"] + " " + d["content"][:140]
                    break
            if snippet:
                break
        pieces.append(s["filled_subgoal"] + " -> " + a + ". " + snippet)
    return " ".join(pieces)[:490]


def alternative(goal):
    for pat, term in [
        (r"\bborn\b|birthplace|place of birth", "place of birth native"),
        (r"spouse|husband|wife|married", "marriage married"),
        (r"author|written|wrote", "author written by"),
        (r"actor|played|portrayed|voiced", "cast character portrayed by"),
        (r"headquarters|headquartered", "head office based location"),
        (r"educat|university|college", "education attended alma mater"),
        (r"father|mother|parent", "parents son daughter"),
        (r"citizenship|nationality", "nationality country"),
        (r"locat|where|situated", "geography location situated"),
        (r"population", "population census inhabitants"),
    ]:
        if re.search(pat, goal, re.I):
            return term
    return ""


def rewrite(reader, t, at, mode, turn, used):
    j = at["j"]
    s = t["steps"][j]
    goal = s["filled_subgoal"].strip()
    forbidden = [
        norm(x)
        for x in at["rejected"] + [at["old"]]
        if valid(x) and not contains(norm(goal), norm(x))
    ]
    orig = t["question"]
    earlier = contexts(t, j) if mode == "bridge" else ""
    if mode == "bridge":
        target = (
            "Resolve the identity of the subject. Use its source work, role, time, place, or occupation from the context to distinguish namesakes. Preserve the relation. "
            "If this is a bridge, retrieve the statement naming the entity before querying its properties."
        )
        extra = f"Original question: {orig}\nEarlier evidence: {earlier or 'none'}"
    else:
        target = "Look for the missing relation from the subject outward. Use an open question or a short encyclopedic phrase. Do not seek confirmation of a proposed answer."
        extra = ""
    if turn:
        target += " Use a different expression of the relation or the inverse relation with the same direction of inference. Prefer Wikipedia article titles and short keywords."
    prompt = f"""Current sub-question: {goal}
{extra}
Failure: The evidence does not establish the required fact. {target}
Already tried: {used}
Preserve proper names and qualifiers. Do not guess the answer. Do not add a potential answer, a different entity, or yes/no wording. Retrieve only the current relation.
Return one JSON object with rewritten_query (a concise string), strategy and keywords (an array of strings)."""
    raw = reader.rewrite_llm.generate(
        [
            dict(
                role="system",
                content="You are the OPERA Rewrite Agent. Reformulate insufficiently supported retrieval queries.",
            ),
            dict(role="user", content=prompt),
        ],
        max_tokens=256,
        temperature=0.0,
        top_p=1.0,
    )
    try:
        obj = extract_json(raw)
        q = clean(obj.get("rewritten_query"))
        kw = obj.get("keywords")
        kw = (
            " ".join(x.strip() for x in kw[:6] if isinstance(x, str))
            if isinstance(kw, list)
            else ""
        )
    except (AttributeError, ValueError, TypeError, KeyError):
        q = kw = ""
    w = tokens(goal)
    core = " ".join(s for s in re.findall(r"[\w'-]+", goal) if norm(s) in w)
    alias = alternative(goal)
    anchor = " ".join(
        str(x) for x in previous(t, j).values() if contains(norm(goal), norm(x))
    )
    seen = {norm(x) for x in used}

    def eligible(x):
        x = norm(x)
        return (
            len(x) > 3
            and len(x) < 300
            and x not in seen
            and (not w or bool(tokens(x) & w))
            and not any(contains(x, a) for a in forbidden)
            and not re.match(
                r"^(is|was|were|did|does|do|are|has|have|can|would|could)\b", x
            )
        )

    opts = [
        q,
        kw,
        core + " " + alias,
        core,
        goal + " " + alias,
        anchor + " " + core,
        core + " " + kw,
    ]
    chosen = next((x.strip() for x in opts if eligible(x)), goal)
    if (
        anchor
        and not any(
            contains(norm(chosen), norm(val)) for val in previous(t, j).values()
        )
        and eligible(anchor + " " + chosen)
    ):
        chosen = anchor + " " + chosen
    return chosen, dict(raw=raw, proposed=q, fallback=chosen != q, query=chosen)


def proposal(r, old):
    r["prob"] = confidence(r) if valid(r["answer"]) else 0.0
    r["new_docs"] = sorted(set(r["support"]) - set(old["seen"]))
    return r


def pick(probes, at):
    pool = [r for r in probes if r["support"] and valid(r["answer"]) and not r["echo"]]
    if not pool:
        return None
    prev = Counter(norm(x) for x in at["rejected"])

    def rank(r):
        ans = norm(r["answer"])
        n = sum(norm(x["answer"]) == ans for x in pool)
        return (
            float(r["link"])
            + 0.25 * (n > 1)
            + 0.10 * (prev[ans] >= 2)
            + r["prob"]
            + 0.07 * bool(r["new_docs"]),
            r["best"],
        )

    win = max(pool, key=rank)
    ans = norm(win["answer"])
    return dict(
        win,
        agree=sum(norm(r["answer"]) == ans for r in pool),
        prior_votes=prev[ans],
        fresh=any(r["new_docs"] for r in pool if norm(r["answer"]) == ans),
    )


def suffix(reader, t, at, pivot):
    """Replay only affected descendants, filling references with the repaired answer."""
    j = at["j"]
    answers = {}
    details = []
    changed = set()
    updates = []
    steps = []
    for n, s in enumerate(t["steps"]):
        i = s["step_id"]
        deps = s["dependencies"]
        a = s["final_answer"]
        goal = s["filled_subgoal"]
        edited = dict(s)
        if n == j:
            a = pivot["answer"]
            changed.add(i)
            edited.update(final_answer=a, status="completed", attempts=[])
        elif n > j and (set(deps) & changed or s["status"] != "completed"):
            if not all(k in answers for k in deps):
                return dict(complete=False, updates=updates, answer="")
            goal = reader._fill_placeholders(s["subgoal"], answers)
            if deps:
                goal = reader._ensure_dependency_context(
                    goal, s["subgoal"], deps, answers
                )
            queries = reader._build_retrieval_queries(
                original_question=t["question"],
                current_query=goal,
                filled_subgoal=goal,
                dependencies=deps,
                answers=answers,
            )
            queries = queries[:4]
            ds = reader._retrieve_documents(queries, top_k=5, max_docs=15)
            ds = reader._rerank_documents_for_subgoal(ds, goal)[:15]
            info = reader.read(t["question"], goal, ds, answers)
            info.update(goal=goal, step=i, queries=queries)
            updates.append(info)
            if (
                not valid(info["answer"])
                or not info["support"]
                or not (
                    info["accepted"]
                    or info["link"]
                    or (info["best"] > 0 and info["coverage"] >= 0.5)
                )
            ):
                return dict(complete=False, updates=updates, answer="")
            a = info["answer"]
            changed.add(i)
            edited.update(
                filled_subgoal=goal,
                final_answer=a,
                status="completed",
                attempts=[
                    dict(
                        query=goal,
                        documents=[d.to_dict(max_chars=1500) for d in ds],
                        analysis=dict(
                            status="yes",
                            answer=a,
                            analysis="",
                            raw_response=info["raw"],
                        ),
                    )
                ],
            )
        if not a:
            return dict(complete=False, updates=updates, answer="")
        details.append(
            dict(step_id=i, subgoal=s["subgoal"], filled_subgoal=goal, answer=a)
        )
        answers[i] = a
        steps.append(edited)
    res = reader._final_synthesis(t["question"], answers, details)
    value, post = reader._postprocess_final_answer(
        t["question"], res["answer"].strip(), details, pipeline_success=True
    )
    if not valid(value) or reader._is_not_found_answer(value):
        return dict(complete=False, updates=updates, answer="", synthesis=res)
    trace = dict(question=t["question"], steps=steps, final_answer=value, success=True)
    checked = verify(finalize(trace), reader.page_index.lookup)
    value = checked["final_answer"]
    terminal = any(norm(value) == norm(a) for a in answers.values())
    return dict(
        complete=bool(valid(value) and not reader._is_not_found_answer(value)),
        answer=value,
        terminal=terminal,
        updates=updates,
        synthesis=res,
        post=post,
        verified=checked.get("verification"),
    )


def attempt(reader, t, at, mode):
    if at is None:
        return dict(status="skip", answer=t["final_answer"])
    s = t["steps"][at["j"]]
    goal = s["filled_subgoal"]
    prev = previous(t, at["j"])
    used = [goal]
    calls = []
    probes = []
    for turn, k in enumerate((10, 15)):
        if mode == "depth":
            query = goal
        else:
            query, r = rewrite(reader, t, at, mode, turn, used)
            calls.append(r)
            used.append(query)
        docs = reader.retrieve(query, goal, k)
        if turn:
            first = set(probes[0]["ids"])
            # Reserve the first few positions for passages not seen in probe 1.
            fresh = [d for d in docs if d.doc_id not in first]
            old = [d for d in docs if d.doc_id in first]
            docs = fresh[:5] + old + fresh[5:]
        r = proposal(reader.read(t["question"], goal, docs, prev), at)
        r.update(query=query, k=k)
        probes.append(r)
    best = pick(probes, at)
    record = dict(
        at=at,
        goal=goal,
        probes=probes,
        rewrites=calls,
        answer=t["final_answer"],
        status="kept",
    )
    if not best:
        return record
    record["best"] = best
    if norm(best["answer"]) == norm(at["old"]):
        return record
    if not (
        best["link"]
        or best["agree"] == 2
        or best["prior_votes"] >= 1
        or (best["accepted"] and best["best"] > 0)
        or (best["best"] > 0 and best["coverage"] >= 0.5)
    ):
        return record
    path = suffix(reader, t, at, best)
    record["path"] = path
    if not path["complete"] or norm(path["answer"]) == norm(t["final_answer"]):
        return record
    # Require affirmative support of a replacement, absent when filling a blank.
    corroborated = bool(best["agree"] == 2 or best["link"])
    linked = bool(best["link"] or (best["coverage"] >= 0.5 and best["best"] > 0))
    better = best["link"] or (
        best["prob"] >= gate()["cut"] and best["prob"] > at["prior"] + 0.18
    )
    novel = bool(best["fresh"] or (best["link"] and not at["link"]))
    risk = not at["link"] and (
        not at["covered"] or at["reason"] in ("failed", "backup") or at["prior"] < 0.38
    )
    strict = bool(
        corroborated and linked and novel and risk and better and path["terminal"]
    )
    record.update(
        status="proposed",
        answer=path["answer"],
        strong=strict,
        quality=round(
            best["prob"]
            + 0.18 * best["agree"]
            + 0.26 * best["link"]
            + 0.06 * best["fresh"],
            6,
        ),
    )
    return record
