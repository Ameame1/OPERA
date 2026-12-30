"""Optional verification, with or without extra context during retrieval."""

from . import DateStep, OperaPipeline, page_binding
from .verify import verify


class _Verify(DateStep):
    def __init__(self, *, page_index, **kwargs):
        super().__init__(**kwargs)
        self.page_index = page_index

    def run(self, question, *, question_id=None):
        trace = super().run(question, question_id=question_id)
        return verify(trace, self.page_index.lookup)


class Verified(_Verify, OperaPipeline):
    """Keep the original agent trajectory and check the answer after synthesis."""


class PagesVerified(_Verify, page_binding.Repaired):
    """Also use the archived same-page context expansion during the agent run."""

    def _rerank_documents_for_subgoal(self, docs, subgoal):
        ranked = super()._rerank_documents_for_subgoal(docs, subgoal)
        return self.page_index.extend(
            ranked, subgoal, limit=min(self.config.max_doc_chars, 1500)
        )
