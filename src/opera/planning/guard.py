"""Replay uncertain evidence paths for OPERA, using only the request's own trace."""

from __future__ import annotations

import re

from opera.pipeline import PipelineConfig
from opera.repairs import finalize
from opera.repairs.verify import verify

from .recovery import settings
from .controller import norm, contains
from .recovery.reader import EMPTY, Reader, valid
from .recovery.rescue import diagnose, gate, previous, proposal, rewrite

POLICIES = ("strict", "failed", "evidence", "agreement")
REF = re.compile(r"\[(?:Answer\s*_?\s*|[^\[\]]+\s+from\s+step\s+)([1-9][0-9]*)\]", re.I)


def materialize(step: dict, answers: dict[int, str]) -> str:
    """Substitute placeholder references once without inserting unresolved parents."""
    if not all(valid(answers.get(i, "")) for i in step["dependencies"]):
        return ""
    text = step["subgoal"]
    filled = REF.sub(lambda m: answers.get(int(m[1]), m[0]), text)
    if REF.search(filled):
        return ""
    return Reader._ensure_dependency_context(
        filled, text, step["dependencies"], answers
    ).strip()


def select_pivot(t: dict):
    """Only inspect intermediate decisions when deciding where to collect evidence."""
    target, parent = diagnose(t)
    if target is None:
        return None
    if target["reason"] == "failed":
        return target
    # Reconsider a parent first only if both steps are suspect. Do not edit
    # a direct fact or a high-confidence backup.
    if (
        parent is not None
        and parent["j"] != target["j"]
        and parent["reason"] in ("backup", "unsupported", "low_support")
        and not parent["link"]
        and parent["prior"] < 0.38
        and parent["prior"] < target["prior"]
    ):
        target = parent
    if (
        target["reason"] == "accepted"
        or target["link"]
        or target["prior"] >= gate()["cut"]
    ):
        return None
    return target


def eligible(r: dict) -> bool:
    return bool(
        valid(r["answer"])
        and r["support"]
        and not r["echo"]
        and (r["accepted"] or r["link"] or (r["coverage"] >= 0.5 and r["best"] > 0))
    )


def assess(probes: list[dict], pivot: dict) -> dict:
    """Compare normalized candidates across query views and lock supported anchors."""
    pool = [r for r in probes if valid(r["answer"]) and r["support"] and not r["echo"]]
    if not pool:
        return dict(reason="no_supported_candidate", accepted=False)
    old = norm(pivot["old"])
    ranked = []
    for key in sorted({norm(r["answer"]) for r in pool}):
        group = [r for r in pool if norm(r["answer"]) == key]
        best = max(group, key=lambda x: (x["link"], eligible(x), x["prob"], x["best"]))
        votes = len({norm(r["query"]) for r in group})
        fresh = any(r["new_docs"] for r in group)
        strength = (
            float(best["link"])
            + best["prob"]
            + 0.25 * (votes >= 2)
            + 0.07 * bool(fresh)
            + 0.10 * (key == old)
        )
        ranked.append((strength, key == old, best["best"], key, best, votes, fresh))
    _, same, _, key, best, votes, fresh = max(ranked)
    corroborated = best["link"] or votes >= 2
    gain = best["prob"] - pivot["prior"]
    credible = (best["prob"] >= gate()["cut"] and gain > 0) or (
        fresh and gain >= 0.18 and best["best"] > 0 and best["coverage"] >= 0.5
    )
    ok = (
        not same
        and eligible(best)
        and (pivot["reason"] == "failed" or corroborated or credible)
    )
    return dict(
        accepted=bool(ok),
        reason="same" if same else "challenge",
        candidate=best["answer"],
        source=best["support"],
        votes=votes,
        direct=best["link"],
        fresh=bool(fresh),
        posterior=best["prob"],
        gain=gain,
        corroborated=bool(corroborated),
        query=best["query"],
    )


def collect(reader, t: dict, pivot: dict) -> list[dict]:
    """Check the relation first, then disambiguate using upstream context."""
    j = pivot["j"]
    goal = t["steps"][j]["filled_subgoal"]
    prev = previous(t, j)
    if not goal or REF.search(goal):
        return []
    used = [goal]
    seen = set()
    probes = []
    for turn, (mode, k) in enumerate((("relation", 10), ("bridge", 15))):
        query, info = rewrite(reader, t, pivot, mode, turn, used)
        docs = reader.retrieve(query, goal, k)
        if turn:
            fresh = [d for d in docs if d.doc_id not in seen]
            old = [d for d in docs if d.doc_id in seen]
            docs = fresh[:5] + old + fresh[5:]
        seen.update(d.doc_id for d in docs)
        r = proposal(reader.read(t["question"], goal, docs, prev), pivot)
        r.update(query=query, k=k, rewrite=info, mode=mode)
        probes.append(r)
        used.append(query)
    return probes


def follow(reader, t, j, answers, steps):
    """Refetch a descendant with the new entity. Allow one rewrite."""
    step = t["steps"][j]
    goal = materialize(step, answers)
    details = dict(step=step["step_id"], goal=goal, reads=[], answer="")
    if not goal:
        return details, []
    qs = reader._build_retrieval_queries(
        original_question=t["question"],
        current_query=goal,
        filled_subgoal=goal,
        dependencies=step["dependencies"],
        answers=answers,
    )[:4]
    docs = reader._retrieve_documents(qs, top_k=5, max_docs=15)
    docs = reader._rerank_documents_for_subgoal(docs, goal)[:15]
    primary = reader.read(t["question"], goal, docs, answers)
    primary.update(query=goal, queries=qs)
    details["reads"].append(primary)

    def supported(r):
        return bool(
            valid(r["answer"])
            and r["support"]
            and (
                r["accepted"]
                or r["link"]
                or (not r["echo"] and r["best"] > 0 and r["coverage"] >= 0.5)
            )
        )

    chosen = primary
    if not supported(primary):
        working = steps + [dict(step, filled_subgoal=goal)]
        context = dict(question=t["question"], steps=working)
        at = dict(j=j, old="", rejected=[primary["answer"]])
        query, log = rewrite(reader, context, at, "bridge", 0, qs)
        docs = reader.retrieve(query, goal, 10)
        chosen = reader.read(t["question"], goal, docs, answers)
        chosen.update(query=query, rewrite=log)
        details["reads"].append(chosen)
    if supported(chosen):
        details["answer"] = chosen["answer"]
    return details, docs


def replay(reader, t, pivot, decision):
    """Resynthesize one complete chain. Abort on missing or unsupported descendants."""
    changed = set()
    answers = {}
    steps = []
    details = []
    updates = []
    result = dict(complete=False, updates=updates, answer="")
    for j, s in enumerate(t["steps"]):
        i = s["step_id"]
        edit = dict(s)
        if j == pivot["j"]:
            answer = decision["candidate"]
            edit.update(final_answer=answer, status="completed", attempts=[])
            changed.add(i)
        elif j > pivot["j"] and (
            s["status"] != "completed" or changed.intersection(s["dependencies"])
        ):
            row, docs = follow(reader, t, j, answers, steps)
            updates.append(row)
            answer = row["answer"]
            if not valid(answer):
                return result
            changed.add(i)
            edit.update(
                final_answer=answer,
                status="completed",
                filled_subgoal=row["goal"],
                attempts=[
                    dict(
                        query=row["reads"][-1]["query"],
                        documents=[d.to_dict(max_chars=1500) for d in docs],
                        analysis=dict(
                            status="yes",
                            answer=answer,
                            analysis="",
                            raw_response=row["reads"][-1]["raw"],
                        ),
                    )
                ],
            )
        else:
            answer = s["final_answer"]
            if s["status"] != "completed" or not valid(answer):
                return result
        steps.append(edit)
        answers[i] = answer
        details.append(
            dict(
                step_id=i,
                subgoal=s["subgoal"],
                filled_subgoal=edit["filled_subgoal"],
                answer=answer,
            )
        )
    synth = reader._final_synthesis(t["question"], answers, details)
    value, post = reader._postprocess_final_answer(
        t["question"], synth["answer"].strip(), details, pipeline_success=True
    )
    result.update(synthesis=synth, postprocess=post)
    if not valid(value) or reader._is_not_found_answer(value):
        return result
    trace = dict(question=t["question"], steps=steps, final_answer=value, success=True)
    verified = verify(finalize(trace), reader.page_index.lookup)
    answer = verified["final_answer"]
    # Require a decision traceable to the updated route, including shortened spans.
    terminal = any(norm(answers[k]) == norm(answer) for k in changed)
    supported = terminal or any(
        norm(answer) and contains(norm(answers[k]), norm(answer)) for k in changed
    )
    result.update(
        terminal=terminal,
        traceable=bool(supported),
        steps=details,
        verified=verified.get("verification"),
        answer=answer,
        complete=bool(valid(answer) and not reader._is_not_found_answer(answer)),
    )
    return result


def propose(reader, trace: dict, previous_safe: str, policy: str):
    # Mask the completed prediction during pivot localization and candidate scoring.
    # For a failed path an existing synthesis may simply repeat an earlier entity.
    result = dict(status="protected", attempted=False)
    if policy == "strict" and previous_safe != EMPTY:
        return result
    if trace["final_answer"] == EMPTY and previous_safe != EMPTY:
        return result
    incomplete = any(s["status"] != "completed" for s in trace["steps"])
    if policy == "failed" and not incomplete and previous_safe != EMPTY:
        return result
    t = dict(
        question=trace["question"],
        steps=trace["steps"],
        gate_audit=trace["gate_audit"],
        final_answer="",
    )
    pivot = select_pivot(t)
    if pivot is None:
        return result
    result.update(pivot=pivot, attempted=True)
    probes = collect(reader, t, pivot)
    decision = assess(probes, pivot)
    result.update(probes=probes, decision=decision, status="declined")
    if decision["accepted"]:
        path = replay(reader, t, pivot, decision)
        result["path"] = path
        result["status"] = "recovered" if path["complete"] else "broken_path"
    return result


def select(trace: dict, previous_safe: str, proposal: dict, policy: str) -> str:
    """Select by evidence without inspecting question IDs or evaluation labels."""
    if policy not in POLICIES:
        raise ValueError(policy)
    if previous_safe != EMPTY and policy == "strict":
        return previous_safe
    if proposal["status"] != "recovered":
        return previous_safe
    path = proposal["path"]
    if not path["complete"] or not valid(path["answer"]):
        return previous_safe
    if previous_safe == EMPTY:
        return path["answer"]
    pivot = proposal["pivot"]
    if trace["final_answer"] == EMPTY:
        return previous_safe
    if not path["traceable"]:
        return previous_safe
    if policy == "failed" and all(s["status"] == "completed" for s in trace["steps"]):
        return previous_safe
    if pivot["reason"] == "failed":
        return path["answer"]
    if policy == "failed":
        return previous_safe
    if policy == "agreement" and not proposal["decision"]["corroborated"]:
        return previous_safe
    return path["answer"]


def run_guard(
    trace, safe, *, analysis_llm, rewrite_llm, retriever, page_index, policy="strict"
):
    """Run a single fixed policy, or share probes for all policies in a paired run."""
    if policy not in POLICIES and policy != "all":
        raise ValueError(policy)
    if (
        safe["original_answer"] != trace["final_answer"]
        or safe["policy"] != "safe_bridge"
    ):
        raise ValueError("The repair and trace must come from the same baseline")
    previous_safe = safe["final_answer"]
    reader = Reader(
        planner_llm=None,
        analysis_llm=analysis_llm,
        rewrite_llm=rewrite_llm,
        retriever=retriever,
        page_index=page_index,
        config=PipelineConfig(**settings()["config"]),
    )
    proposal = propose(reader, trace, previous_safe, policy)
    names = POLICIES if policy == "all" else (policy,)
    answers = {p: select(trace, previous_safe, proposal, p) for p in names}
    return dict(baseline=previous_safe, answers=answers, proposal=proposal)
