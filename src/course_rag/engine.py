"""One engine for every subject: retrieve -> prompt -> validated structured output.

Roles (student / instructor) are NOT handled here: the Eng Hub platform decides who may call
which subject, and every caller receives the full output (answers, explanations, solutions, rubric).
"""
from __future__ import annotations

import logging
import re
from typing import TypeVar

from pydantic import BaseModel

from . import prompts
from .config import Settings
from .errors import GenerationError, NoMaterial
from .schemas import (AskOutput, AskRequest, AskResponse, AssignmentOutput, AssignmentRequest,
                      AssignmentResponse, QuizOutput, QuizRequest, QuizResponse, SourceRef)
from .store import Chunk, VectorIndex
from .subjects import Subject

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_ARABIC = re.compile(r"[\u0600-\u06FF]")
_NOT_FOUND = {
    "en": "The course material does not cover this question.",
    "ar": "المادة العلمية للمقرر لا تغطي هذا السؤال.",
}


def _format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{c.n}] ({c.source}, {c.unit} {c.page})\n{c.text}" for c in chunks)


def _sources(chunks: list[Chunk], cited: set[int]) -> list[SourceRef]:
    """Only excerpts that were really retrieved can be cited; invented numbers are dropped."""
    by_n = {c.n: c for c in chunks}
    used = sorted(n for n in cited if n in by_n) or []
    return [SourceRef(n=n, source=by_n[n].source, page=by_n[n].page, unit=by_n[n].unit,
                      snippet=by_n[n].text[:240]) for n in used]


class SubjectEngine:
    def __init__(self, subject: Subject, index: VectorIndex, llm, settings: Settings):
        self.subject, self._index, self._llm, self._settings = subject, index, llm, settings

    # ------------------------------------------------------------ retrieval
    def retrieve(self, query: str, k: int | None = None, sources: list[str] | None = None,
                 diverse: bool = False) -> list[Chunk]:
        return self._index.search(self.subject.collection, query, k or self.subject.top_k, sources, diverse)

    # ------------------------------------------------------------------ LLM
    def _generate(self, schema: type[T], system: str, human: str) -> T:
        """Structured output with one fallback method; validation errors trigger the fallback too."""
        methods = [self._settings.structured_output_method, "function_calling"]
        last: Exception | None = None
        for method in dict.fromkeys(methods):
            try:
                result = self._llm.with_structured_output(schema, method=method).invoke(
                    [("system", system), ("human", human)])
                if result is not None:
                    return result if isinstance(result, schema) else schema.model_validate(result)
            except Exception as exc:   # provider errors and validation errors alike
                last = exc
                log.warning("structured output via %s failed: %s", method, exc)
        raise GenerationError(f"The model did not return valid output: {last}")

    # ------------------------------------------------------------------ API
    def ask(self, req: AskRequest) -> AskResponse:
        chunks = self.retrieve(req.question, sources=req.sources)
        if not chunks:
            lang = "ar" if _ARABIC.search(req.question) else "en"
            return AskResponse(subject_id=self.subject.id, found=False, answer=_NOT_FOUND[lang], sources=[])
        history = [(t.role, t.content) for t in req.history]
        out = self._generate(
            AskOutput,
            prompts.ask_system(self.subject, req.language),
            prompts.ask_human(req.question, _format_context(chunks), history),
        )
        return AskResponse(
            subject_id=self.subject.id, found=out.found, answer=out.answer,
            sources=_sources(chunks, set(out.cited)) if out.found else [],
        )

    def quiz(self, req: QuizRequest) -> QuizResponse:
        k = min(24, max(8, req.num_questions * 2))
        chunks = self.retrieve(req.topic or self.subject.name, k, req.sources, diverse=True)
        if not chunks:
            raise NoMaterial("No course material matched this request.")
        out = self._generate(
            QuizOutput,
            prompts.quiz_system(self.subject),
            prompts.quiz_human(req.num_questions, list(req.types), req.difficulty, req.topic,
                               req.extra_instructions,
                               prompts.language_rule(req.language, self.subject), _format_context(chunks)),
        )
        questions = out.questions[: req.num_questions]
        cited = {n for q in questions for n in q.sources}
        for q in questions:
            q.sources = [n for n in q.sources if any(c.n == n for c in chunks)]
        return QuizResponse(subject_id=self.subject.id, title=out.title, questions=questions,
                            sources=_sources(chunks, cited))

    def assignment(self, req: AssignmentRequest) -> AssignmentResponse:
        chunks = self.retrieve(req.topic or self.subject.name, 12, req.sources, diverse=True)
        if not chunks:
            raise NoMaterial("No course material matched this request.")
        out = self._generate(
            AssignmentOutput,
            prompts.assignment_system(self.subject),
            prompts.assignment_human(req.kind, req.num_tasks, req.difficulty, req.topic,
                                     req.extra_instructions,
                                     prompts.language_rule(req.language, self.subject), _format_context(chunks)),
        )
        tasks = out.tasks[: req.num_tasks]
        cited = {n for t in tasks for n in t.sources}
        for t in tasks:
            t.sources = [n for n in t.sources if any(c.n == n for c in chunks)]
        return AssignmentResponse(
            subject_id=self.subject.id, kind=req.kind, title=out.title, instructions=out.instructions,
            tasks=tasks, rubric=out.rubric,
            total_points=sum(t.points for t in tasks),      # computed here, never trusted from the LLM
            estimated_time_minutes=out.estimated_time_minutes, sources=_sources(chunks, cited),
        )
