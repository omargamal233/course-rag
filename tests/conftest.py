import hashlib
import math
import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from course_rag.config import ROOT, Settings
from course_rag.registry import SubjectRegistry
from course_rag.schemas import (AskOutput, AssignmentOutput, Question, QuizOutput, RubricItem, Task)


class HashingEmbeddings(Embeddings):
    """Bag-of-words hashing: texts sharing words are close. Lets retrieval be tested without a model download."""
    dim = 512

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class StubLLM:
    """Mimics ChatModel.with_structured_output; records every call."""

    def __init__(self, outputs: dict, fail_methods: set[str] | None = None):
        self.outputs, self.fail_methods, self.calls = outputs, fail_methods or set(), []

    def with_structured_output(self, schema, method=None, **kw):
        def run(messages):
            self.calls.append({"schema": schema, "method": method, "messages": messages})
            if method in self.fail_methods:
                raise RuntimeError(f"{method} not supported")
            out = self.outputs[schema]
            return out(messages) if callable(out) else out
        return RunnableLambda(run)

    def human(self, i=-1) -> str:
        return self.calls[i]["messages"][1][1]


def make_question(**over):
    base = dict(type="mcq", question="Q?", options=["A) x", "B) y"], answer="A",
                explanation="because", difficulty="easy", points=1, sources=[1])
    return Question(**{**base, **over})


def default_outputs():
    return {
        AskOutput: AskOutput(found=True, answer="BPE merges frequent pairs.", cited=[1, 99]),
        QuizOutput: QuizOutput(title="Quiz", questions=[make_question(sources=[1, 99]), make_question(), make_question()]),
        AssignmentOutput: AssignmentOutput(
            title="HW", instructions="Do the tasks.",
            tasks=[Task(number=1, description="t1", points=3, solution="s1", sources=[1, 99]),
                   Task(number=2, description="t2", points=7, solution="s2", sources=[2])],
            rubric=[RubricItem(criterion="Correctness", description="d", points=10)],
            estimated_time_minutes=60),
    }


DB_DOC = """# ACID and Transactions
A transaction is a unit of work. ACID stands for atomicity, consistency, isolation and durability.
Atomicity means a transaction is all or nothing. Isolation means concurrent transactions do not see
each other's partial results. A foreign key links a row to a primary key in another table.
SQL joins combine rows from two tables: inner join, left join and full outer join.
"""


@pytest.fixture
def settings(tmp_path) -> Settings:
    subjects = tmp_path / "subjects"
    shutil.copytree(ROOT / "subjects" / "nlp", subjects / "nlp")
    shutil.copytree(ROOT / "subjects" / "_template", subjects / "_template")
    db = subjects / "databases"
    (db / "documents").mkdir(parents=True)
    (db / "subject.yaml").write_text("id: databases\nname: Databases\nlanguage: en\n", encoding="utf-8")
    (db / "documents" / "acid.md").write_text(DB_DOC, encoding="utf-8")
    return replace(Settings(), subjects_dir=subjects, qdrant_path=":memory:", internal_api_key="secret")


@pytest.fixture
def llm():
    return StubLLM(default_outputs())


@pytest.fixture
def empty_registry(settings, llm):
    """Subjects exist but nothing is indexed yet."""
    return SubjectRegistry(settings, embeddings=HashingEmbeddings(), llm=llm)


@pytest.fixture
def registry(empty_registry):
    empty_registry.ingest("nlp")
    empty_registry.ingest("databases")
    return empty_registry
