"""Finds subjects, builds one engine per subject (cached) and shares the heavy objects."""
from __future__ import annotations

from .config import Settings
from .engine import SubjectEngine
from .ingestion import build_chunks
from .schemas import IngestResponse, SubjectInfo
from .store import VectorIndex
from .subjects import Subject, get_subject, load_subjects


class SubjectRegistry:
    def __init__(self, settings: Settings, *, embeddings=None, llm=None):
        self.settings = settings
        self._subjects = load_subjects(settings.subjects_dir)
        self._embeddings, self._llm = embeddings, llm          # injectable for tests
        self._index: VectorIndex | None = None
        self._engines: dict[str, SubjectEngine] = {}

    # Heavy objects are created on first use, so the service starts instantly.
    def embeddings(self):
        if self._embeddings is None:
            from .embeddings import build_embeddings
            self._embeddings = build_embeddings(self.settings)
        return self._embeddings

    def llm(self):
        if self._llm is None:
            from .llm import build_llm
            self._llm = build_llm(self.settings)
        return self._llm

    @property
    def index(self) -> VectorIndex:
        if self._index is None:
            self._index = VectorIndex(self.settings, self.embeddings)
        return self._index

    # ------------------------------------------------------------------ API
    def subject(self, subject_id: str) -> Subject:
        return get_subject(self._subjects, subject_id)

    def list_info(self) -> list[SubjectInfo]:
        return [SubjectInfo(id=s.id, name=s.name, name_ar=s.name_ar, description=s.description,
                            language=s.language, ready=self.index.ready(s.collection))
                for s in self._subjects.values()]

    def engine(self, subject_id: str) -> SubjectEngine:
        if subject_id not in self._engines:
            self._engines[subject_id] = SubjectEngine(
                self.subject(subject_id), self.index, self.llm(), self.settings)
        return self._engines[subject_id]

    def ingest(self, subject_id: str) -> IngestResponse:
        subject = self.subject(subject_id)
        chunks, n_files = build_chunks(subject)
        return IngestResponse(subject_id=subject.id, documents=n_files,
                              chunks=self.index.rebuild(subject.collection, chunks))
