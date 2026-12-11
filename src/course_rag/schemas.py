"""API contract. These models are what the Eng Hub platform sends and receives."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Language = Literal["auto", "en", "ar"]
Difficulty = Literal["easy", "medium", "hard", "mixed"]

QuestionType = Literal[
    "mcq", "multiple_select", "true_false", "fill_blank",
    "short_answer", "essay", "matching", "coding",
]
AssignmentKind = Literal[
    "problem_set", "essay", "case_study", "coding", "lab", "project", "reading_summary",
]


# ----------------------------------------------------------------- requests
class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "question": "What is tokenization in NLP?",
        "language": "auto",
        "sources": None,
        "history": [],
    }})

    question: str = Field(min_length=1, max_length=2000)
    language: Language = "auto"
    sources: list[str] | None = Field(default=None, description="Restrict to these document file names.")
    history: list[Turn] = Field(default_factory=list, max_length=6, description="Last turns, kept by the platform.")


class QuizRequest(BaseModel):
    topic: str = Field(default="", max_length=300, description="Empty = cover the whole subject.")
    num_questions: int = Field(default=5, ge=1, le=30)
    types: list[QuestionType] = Field(default_factory=lambda: ["mcq"], min_length=1)
    difficulty: Difficulty = "mixed"
    language: Language = "auto"
    sources: list[str] | None = None
    extra_instructions: str = Field(default="", max_length=1000)


class AssignmentRequest(BaseModel):
    topic: str = Field(default="", max_length=300)
    kind: AssignmentKind = "problem_set"
    num_tasks: int = Field(default=4, ge=1, le=10)
    difficulty: Difficulty = "mixed"
    language: Language = "auto"
    sources: list[str] | None = None
    extra_instructions: str = Field(default="", max_length=1000)


# ------------------------------------------- what the LLM returns (validated)
class AskOutput(BaseModel):
    found: bool = Field(description="False if the excerpts do not contain the answer.")
    answer: str
    cited: list[int] = Field(description="Numbers of the excerpts used.")


class Question(BaseModel):
    type: QuestionType
    question: str
    options: list[str] = Field(description="Choices for mcq / multiple_select / matching; empty list otherwise.")
    answer: str = Field(description="Correct answer or model answer.")
    explanation: str
    difficulty: Literal["easy", "medium", "hard"]
    points: int = Field(ge=1)
    sources: list[int] = Field(description="Excerpt numbers this question is based on.")

    @model_validator(mode="after")
    def _check_options(self):
        if self.type in ("mcq", "multiple_select", "matching") and len(self.options) < 2:
            raise ValueError(f"{self.type} questions need at least 2 options")
        return self


class QuizOutput(BaseModel):
    title: str
    questions: list[Question]

    @field_validator("questions")
    @classmethod
    def _not_empty(cls, v):
        if not v:
            raise ValueError("a quiz needs at least one question")
        return v


class Task(BaseModel):
    number: int
    description: str
    points: int = Field(ge=1)
    solution: str = Field(description="Model solution / expected answer.")
    sources: list[int]


class RubricItem(BaseModel):
    criterion: str
    description: str
    points: int = Field(ge=1)


class AssignmentOutput(BaseModel):
    title: str
    instructions: str = Field(description="General instructions written for the student.")
    tasks: list[Task]
    rubric: list[RubricItem]
    estimated_time_minutes: int = Field(ge=5)

    @field_validator("tasks")
    @classmethod
    def _not_empty(cls, v):
        if not v:
            raise ValueError("an assignment needs at least one task")
        return v


# ---------------------------------------------------------------- responses
class SourceRef(BaseModel):
    n: int
    source: str
    page: int
    unit: Literal["page", "slide", "file"]
    snippet: str


class SubjectInfo(BaseModel):
    id: str
    name: str
    name_ar: str
    description: str
    language: str
    ready: bool = Field(description="True once documents have been indexed.")


class AskResponse(BaseModel):
    subject_id: str
    found: bool
    answer: str
    sources: list[SourceRef]


class QuizResponse(BaseModel):
    subject_id: str
    title: str
    questions: list[Question]
    sources: list[SourceRef]


class AssignmentResponse(BaseModel):
    subject_id: str
    kind: AssignmentKind
    title: str
    instructions: str
    tasks: list[Task]
    rubric: list[RubricItem]
    total_points: int
    estimated_time_minutes: int
    sources: list[SourceRef]


class IngestResponse(BaseModel):
    subject_id: str
    documents: int
    chunks: int
