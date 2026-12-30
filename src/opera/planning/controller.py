"""Paired retrieval and evidence checks."""

import re
from dataclasses import replace
from functools import lru_cache
from opera.repairs.verified_pipeline import PagesVerified
from opera.repairs import binding
from opera.schema import RewriteResult
from opera.utils import extract_json
from opera.prompts import REWRITE_SYSTEM

from opera.schema import PlanStep, AnalysisResult
from .parser import parse_plan, _REF
from .verifier_prompt import render, messages
from pathlib import Path

FULL = True
PLAN_PROMPT = Path(__file__).with_name("plan.txt").read_text()
ARMS = (
    "off",
    "depth",
    "old",
    "protect_off",
    "protect_depth",
    "protect",
    "route",
    "mix_off",
    "mix_depth",
    "mix",
    "review_off",
    "review_depth",
    "review",
)
OFF = {"off", "protect_off", "mix_off", "review_off"}
DEPTH = {"depth", "protect_depth", "mix_depth", "review_depth"}
PROTECT = set(ARMS) - {"off", "depth", "old"}
ROUTED = {"route", "mix", "review"}
COMPARE = {
    "old": ("off", "depth"),
    "protect": ("protect_off", "protect_depth"),
    "route": ("protect_off", "protect_depth"),
    "mix": ("mix_off", "mix_depth"),
    "review": ("review_off", "review_depth"),
}


@lru_cache(maxsize=32768)
def norm(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def contains(source, candidate):
    return bool(candidate) and f" {candidate} " in f" {source} "


def relation_doc(q, ans, docs):
    """Only restore a proposal if an explicit local relation supports it."""
    subj, rel = binding.target_and_relation(q)
    cand = binding.norm(ans)
    if not cand or cand in {"yes", "no", "unknown", subj}:
        return None
    if rel == "writer":
        quoted = re.findall(r'["“]([^"”]+)["”]', q)
        target = binding.norm(quoted[0]) if quoted else subj
        is_music = bool(re.search(r"\b(?:compos\w*|songwriter)\b", q, re.I))
        active = (
            r"(?:composed|wrote the music for)"
            if is_music
            else r"(?:wrote|authored|penned)"
        )
        passive = (
            r"(?:composed|music) by"
            if is_music
            else (
                r"(?:written(?: and illustrated)?|authored|penned|novel|book|work|poem|story|song|play|memoir|biography|fiction) by"
            )
        )
        for d in docs:
            title = binding.norm(d.title)
            for s in re.split(r"(?<=[.!?])\s+|\n", d.content[:1500]):
                text = binding.norm(s)
                if not contains(text, cand) or re.search(
                    r"\b(?:never|not|incorrectly)\b", text
                ):
                    continue
                name = re.escape(cand)
                if target and (contains(title, target) or contains(text, target)):
                    if re.search(rf"\b{passive} {name}\b", text) or re.search(
                        rf"\b{name} {active} (?:the (?:book |novel )?)?{re.escape(target)}\b",
                        text,
                    ):
                        return d
                words = {
                    w
                    for w in binding.norm(q).split()
                    if len(w) > 4
                    and w
                    not in {
                        "wrote",
                        "about",
                        "which",
                        "where",
                        "author",
                        "composer",
                        "written",
                    }
                }
                if len(words & set(text.split())) >= 2 and re.search(
                    rf"\b{name} {active} that\b", text
                ):
                    return d
    elif subj and rel == "birthplace":
        from ..repairs.page_binding import birthplace_supported_doc

        return birthplace_supported_doc(q, ans, docs)
    elif subj and rel in {"spouse", "mother", "father", "parent"}:
        links = {
            "spouse": r"(?:married|wed|wife|husband|spouse)",
            "mother": "mother",
            "father": "father",
            "parent": r"(?:mother|father|parents?)",
        }
        for d in docs:
            if not contains(binding.norm(d.title), subj):
                continue
            for s in re.split(r"(?<=[.!?])\s+", d.content[:1500]):
                t = binding.norm(s)
                if re.search(r"\b(?:never|not|incorrectly)\b", t):
                    continue
                if re.search(
                    rf"\b{links[rel]} (?:(?:was|is|to|of|the) ){{0,2}}{re.escape(cand)}\b",
                    t,
                ):
                    return d
    return None


def evidence(a, docs, query):
    direct = [d for d in docs if d.metadata.get("retrieval_query") == query]
    scores = [d.metadata.get("rerank_logit", d.score) for d in direct]
    weak = bool(scores and max(scores) <= 0)
    key = norm(a)
    matches = [
        d
        for d in docs
        if key
        and (contains(norm(d.title), key) or contains(norm(d.content[:1500]), key))
    ]
    return dict(
        weak=weak,
        missing=not matches,
        max_logit=max(scores) if scores else None,
        bound_direct=any(
            d.metadata.get("retrieval_query") == query
            and d.metadata.get("rerank_logit", d.score) > 0
            for d in matches
        ),
    )


class PlanningPipeline(PagesVerified):
    def __init__(self, *, arm, verifier_llm, **kwargs):
        super().__init__(**kwargs)
        self.arm = arm
        self.extended = arm in PROTECT
        self.verifier_llm = verifier_llm
        self.mode = arm.split("_")[0] if arm.startswith(("mix", "review")) else ""
        self.strict_plan = None
        self.gated = self.extended and arm not in OFF
        self.decisions = []
        self.routes = []

    def _top_k_for_attempt(self, attempt_idx):
        self.idx = attempt_idx
        if not attempt_idx:
            self.history = []
            self.context = None
            self.backup = None
            self.clue = ""
        return super()._top_k_for_attempt(attempt_idx)

    def _retrieve_with_expansions(self, queries, *, top_k, max_docs):
        if self.context is None:
            docs, issued = super()._retrieve_with_expansions(
                queries, top_k=top_k, max_docs=max_docs
            )
            self.context = issued[1:].copy()
            self.initial_count = len(queries)
        else:
            primary = queries[0]
            if norm(primary) in {norm(x) for x in self.context}:
                primary = self.history[0]
            issued = [primary, *self.context]
            docs = self._retrieve_documents(
                issued[: self.initial_count], top_k=top_k, max_docs=max_docs
            )
            extra = issued[self.initial_count :]
            if extra:
                more = self._retrieve_documents(extra, top_k=top_k, max_docs=max_docs)
                docs = self._merge_document_lists([docs, more], max_docs=max_docs)
        self.active_query = issued[0]
        self.history.extend(issued)
        return docs, issued

    def _validate_analysis_result(self, subgoal, documents, result):
        self.proposal = result.answer.strip() if result.is_sufficient() else ""
        return super()._validate_analysis_result(subgoal, documents, result)

    def _parse_plan(self, raw, question):
        if not FULL:
            return super()._parse_plan(raw, question)
        parsed = parse_plan(raw)
        self.strict_plan = bool(parsed)
        if parsed:
            return [
                PlanStep(obj["subgoal_id"], obj["subgoal"].strip(), obj["dependencies"])
                for obj in parsed
            ]
        try:
            fallback = super()._parse_plan(raw, question)
        except (ValueError, TypeError, KeyError, OverflowError):
            fallback = []
        if not fallback or any(
            s.step_id != i or any(not 0 < d < i for d in s.dependencies)
            for i, s in enumerate(fallback, 1)
        ):
            return [PlanStep(1, question, [])]
        return fallback

    def _fill_placeholders(self, text, answers):
        if FULL:
            text = _REF.sub(lambda m: "[Answer" + m[1] + "]", text)
        return super()._fill_placeholders(text, answers)

    def _crosscheck(self, question, subgoal, docs, original, candidate, ev, link):
        record = {"consulted": False}
        if not self.mode or (
            self.mode == "mix"
            and original.is_sufficient()
            and not ev["weak"]
            and not ev["missing"]
            and not self.idx
        ):
            return original, link, ev, candidate, False, record
        msgs = messages(
            render(
                question,
                subgoal,
                [(d.title, d.content[: self.config.max_doc_chars]) for d in docs],
            )
        )
        raw = self.verifier_llm.generate(
            msgs,
            max_tokens=self.config.analysis_max_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
        )
        try:
            obj = extract_json(raw)
            status = str(obj["status"]).strip().lower()
            answer = str(obj.get("answer") or "").strip() if status == "yes" else ""
            reason = str(obj.get("analysis") or "")
        except (ValueError, TypeError, KeyError, AttributeError):
            status, answer, reason = "invalid", "", ""
        record = dict(
            consulted=True, status=status, answer=answer, raw=raw, decision="defer"
        )
        direct = relation_doc(subgoal, answer, docs) if answer else None
        vstats = evidence(answer, docs, self.active_query) if answer else None
        confirmed = False
        if answer and norm(answer) and not vstats["missing"]:
            trial = AnalysisResult("yes", answer, reason, raw_response=raw)
            valid = super()._validate_analysis_result(subgoal, docs, trial)
            valid = bool(
                direct or (valid.is_sufficient() and norm(valid.answer) == norm(answer))
            )
            agreement = norm(candidate) == norm(answer)
            if valid and (
                not original.is_sufficient()
                or agreement
                or (
                    not link
                    and (ev["missing"] or ev["weak"])
                    and (vstats["bound_direct"] or direct)
                )
            ):
                if not original.is_sufficient() or not agreement:
                    original = trial
                    record["decision"] = "new_evidence"
                else:
                    record["decision"] = "agreed"
                candidate = original.answer.strip()
                link = direct or (link if agreement else None)
                ev = evidence(candidate, docs, self.active_query)
                confirmed = bool(link or agreement or ev["bound_direct"])
        if (
            self.mode == "review"
            and original.is_sufficient()
            and not link
            and status == "no"
        ):
            record["decision"] = "verify_again"
        return original, link, ev, candidate, confirmed, record

    def _analyze(self, original_question, subgoal, documents, previous_answers):
        self.proposal = ""
        x = super()._analyze(original_question, subgoal, documents, previous_answers)
        proposed = self.proposal
        docs = documents[: self.config.max_docs_in_prompt]
        link = (
            relation_doc(subgoal, proposed, docs)
            if self.extended and proposed
            else None
        )
        restored = bool(link and not x.is_sufficient())
        if restored:
            x = replace(
                x,
                status="yes",
                answer=proposed,
                analysis="Direct relation in " + link.doc_id,
            )
        cand = x.answer.strip() if x.is_sufficient() else proposed
        self.clue = cand or self.clue
        ev = evidence(cand, docs, self.active_query)
        x, link, ev, cand, confirmed, cross = self._crosscheck(
            original_question, subgoal, docs, x, cand, ev, link
        )
        self.clue = cand or self.clue
        rec = dict(
            verifier=cross,
            index=self.idx,
            query=self.active_query,
            subgoal=subgoal,
            candidate=cand,
            initial_response=proposed,
            legacy_valid=x.is_sufficient() and not restored,
            relation=link.doc_id if link else "",
            restored=restored,
            **ev,
        )
        self.decisions.append(rec)
        self.last = rec
        if not self.gated:
            rec["action"] = "pass" if x.is_sufficient() else "insufficient"
            return x
        if x.is_sufficient():
            risky = (
                (ev["weak"] or ev["missing"]) and not link and not confirmed
            ) or cross.get("decision") == "verify_again"
            changed = self.backup and norm(cand) != norm(self.backup.answer)
            if not risky and (
                not self.extended
                or not changed
                or link
                or ev["bound_direct"]
                or confirmed
            ):
                rec["action"] = "pass"
                return x
            if self.idx == 0:
                self.backup = x
        if self.idx == self.config.max_rewrites and self.backup is not None:
            rec["action"] = "keep_first"
            note = "Kept initial candidate after inconclusive retries."
            backup_note = self.backup.analysis or ""
            marker = "Validation corrected the "
            if marker in backup_note:
                note = f"{note} {backup_note[backup_note.index(marker):]}"
            return replace(
                self.backup,
                analysis=note,
                raw_response=x.raw_response,
            )
        rec["action"] = "retry" if self.idx < self.config.max_rewrites else "unresolved"
        if x.is_sufficient():
            reason = (
                "Low direct retrieval score."
                if ev["weak"]
                else (
                    "Candidate absent from evidence."
                    if ev["missing"]
                    else "Conflicting candidate lacks direct support."
                )
            )
            if cross.get("decision") == "verify_again":
                reason = "Evidence check inconclusive. Verify the requested relation."
            return replace(
                x,
                status="no",
                answer="",
                analysis=reason + " Unverified candidate: " + cand,
            )
        return x

    def _rewrite(
        self, *, original_question, subgoal, failure_info, documents, previous_answers
    ):
        if self.arm in DEPTH:
            return RewriteResult(subgoal, "depth_only")
        if self.arm not in ROUTED:
            return super()._rewrite(
                original_question=original_question,
                subgoal=subgoal,
                failure_info=failure_info,
                documents=documents,
                previous_answers=previous_answers,
            )
        titles = [d.title for d in documents[:5]]
        groups = {}
        for title in set(titles):
            groups.setdefault(norm(title.split("(")[0]), set()).add(title)
        ambiguous = any(len(v) > 1 for v in groups.values()) or any(
            "disambiguation" in t.casefold() for t in titles
        )
        if ambiguous:
            kind = "disambiguate"
            task = "Disambiguate the entity using a qualifier from earlier steps or a page title. Keep the requested relation."
        elif self.clue and (not self.last["weak"] or not self.last["missing"]):
            kind = "verify"
            task = "Search for a statement explicitly linking the subject and the unverified candidate through this exact relation. Keep the direction."
        else:
            kind = "reformulate"
            task = "Rebuild the query using the subject and a different expression for the missing relation. Preserve all time and place constraints."
        seen = {norm(q) for q in self.history}
        preview = "\n".join(f"{d.title}: {d.content[:350]}" for d in documents[:3])
        hint = self.clue if kind == "verify" else ""
        prompt = f"""Current sub-question: {subgoal}
Earlier answers: {previous_answers}
Unverified candidate: {hint}
Failure: {failure_info[:240]}
Already tried: {self.history[-12:]}
Retrieved documents:
{preview}
{task}
Target this sub-question only. Do not proceed to another hop. Return one different concise query, no speculation. Return JSON only with keys "rewritten_query", "strategy" and "keywords" (array)."""
        raw = self.rewrite_llm.generate(
            [
                {"role": "system", "content": REWRITE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            max_tokens=self.config.rewrite_max_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
        )
        try:
            obj = extract_json(raw)
            q = str(obj.get("rewritten_query") or "").strip()
            keys = obj.get("keywords") or []
            keys = (
                [v.strip() for v in keys if isinstance(v, str) and v.strip()]
                if isinstance(keys, list)
                else []
            )
        except (AttributeError, TypeError, ValueError, KeyError):
            q, keys = "", []
        opts = [
            q,
            subgoal + " " + hint,
            subgoal + " " + " ".join(keys[:4]),
            " ".join(keys[:5]),
        ]
        actual = next(
            (z.strip() for z in opts if norm(z) and norm(z) not in seen), subgoal
        )
        self.routes.append(
            dict(kind=kind, model_query=q, issued=actual, alternative=actual != q)
        )
        return RewriteResult(actual, kind, keys, raw)

    def run(self, *args, **kwargs):
        t = super().run(*args, **kwargs)
        t["strict_plan"] = self.strict_plan
        t["gate_audit"] = self.decisions
        t["routes"] = self.routes
        t["stats"]["retries"] = t["stats"]["rewrite_calls"]
        if self.arm in DEPTH:
            t["stats"]["rewrite_calls"] = 0
        return t
