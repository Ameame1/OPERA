"""Apply local evidence checks to a finished trajectory, preserving original fields."""

from __future__ import annotations

from . import birthplace, evidence_pair, kinship, verified_dates, names


def verify(trace: dict, lookup) -> dict:
    """Recheck one prediction. No references, dataset names or example IDs are used."""
    if trace.get("verification") is not None:
        return trace
    calls = []

    def logged(name):
        docs = lookup(name)
        calls.append({"title": name, "rows": len(docs)})
        return docs

    result = (
        birthplace.recover(trace)
        or evidence_pair.recover(trace)
        or kinship.recover(trace, logged)
        or names.recover(trace, logged)
        or verified_dates.recover(trace, logged)
    )
    before = trace["final_answer"]
    audit = {"before": before, "after": before, "lookups": calls}
    if result:
        answer, reason, sources = result
        if isinstance(sources, str):
            sources = sources.split(",")
        evidence = list(sources)
        for step in trace.get("steps", []):
            for attempt in step.get("attempts", []):
                for doc in attempt.get("documents", []):
                    if doc["doc_id"] in sources:
                        evidence.extend(
                            (doc.get("metadata") or {}).get("same_title_ids", [])
                        )
        audit.update(
            after=answer, reason=reason, documents=list(dict.fromkeys(evidence))
        )
    return {**trace, "final_answer": audit["after"], "verification": audit}
