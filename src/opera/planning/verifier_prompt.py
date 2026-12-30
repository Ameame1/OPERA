"""Reader prompts for evidence verification."""

SYSTEM = (
    "You are the OPERA Analysis-Answer Agent. Decide whether the supplied "
    "documents answer the current sub-question. Use only their evidence."
)


def render(question, subgoal, docs):
    text = "\n".join(
        f"[{i}] {title}: {body}" for i, (title, body) in enumerate(docs, 1)
    )
    return f"""Original multi-hop question: {question}
Sub-question: {subgoal}

Answer only this sub-question, even if the original question needs more steps. Check the exact entity, relation, direction and answer type. An entity mention alone is insufficient. Accept aliases when explicitly linked. If the relation is not established, or conflicting candidates cannot be resolved, give status "no", an empty answer, and explain which fact is missing. If supported, give status "yes", a concise answer and cite the relevant document number in your analysis. Do not guess.
Retrieved Documents:
{text}

Return only JSON with keys "status" ("yes" or "no"), "answer" and "analysis"."""


def messages(prompt):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
