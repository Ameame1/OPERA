"""Planner client for a vLLM endpoint with constrained route selection."""

from __future__ import annotations

from opera.llm import OpenAICompatibleLLM


class PlannerClient(OpenAICompatibleLLM):
    """Add the two allowed planning decisions while retaining the OPERA client."""

    def generate(
        self, messages, *, max_tokens, temperature, top_p=1.0, structured_outputs=None
    ):
        if structured_outputs is None:
            return super().generate(
                messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p
            )
        if structured_outputs != {"choice": ["1", "2"]}:
            raise ValueError("Expected the direct or multi-hop decision")
        data = dict(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            structured_outputs=structured_outputs,
        )
        r = self.session.post(
            f"{self.base_url}/v1/chat/completions", json=data, timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
