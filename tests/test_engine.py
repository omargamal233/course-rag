import pytest

from conftest import StubLLM, default_outputs, make_question
from course_rag.errors import GenerationError, NoMaterial
from course_rag.registry import SubjectRegistry
from course_rag.schemas import (AskOutput, AskRequest, AssignmentRequest, QuizOutput, QuizRequest, Turn)

from conftest import HashingEmbeddings


def test_ask_cites_only_real_excerpts(registry, llm):
    res = registry.engine("nlp").ask(AskRequest(question="What does Byte-Pair Encoding do?"))
    assert res.found and res.answer
    assert [s.n for s in res.sources] == [1]          # the invented excerpt number 99 is dropped
    assert res.sources[0].source.endswith(".md") and res.sources[0].snippet
    assert "What does Byte-Pair Encoding do?" in llm.human() and "[1]" in llm.human()


def test_ask_includes_history_and_language_rule(registry, llm):
    registry.engine("nlp").ask(AskRequest(
        question="and Skip-gram?", language="ar", history=[Turn(role="user", content="What is CBOW?")]))
    assert "user: What is CBOW?" in llm.human()
    assert "Arabic" in llm.calls[-1]["messages"][0][1]


def test_ask_not_found_returns_no_sources(registry, llm):
    llm.outputs[AskOutput] = AskOutput(found=False, answer="Not covered.", cited=[1])
    res = registry.engine("nlp").ask(AskRequest(question="Who won the 2018 World Cup?"))
    assert res.found is False and res.sources == []


def test_quiz_uses_requested_types_and_trims_to_count(registry, llm):
    res = registry.engine("nlp").quiz(QuizRequest(
        num_questions=2, types=["mcq", "true_false"], difficulty="hard", topic="embeddings"))
    assert len(res.questions) == 2
    human = llm.human()
    assert "exactly 2" in human and "mcq, true_false" in human and "hard" in human and "embeddings" in human
    assert all(q.answer and q.explanation for q in res.questions)     # full output for every caller
    assert all(n == 1 for n in res.questions[0].sources)               # invalid citation 99 removed
    assert [s.n for s in res.sources] == [1]


def test_quiz_invalid_output_falls_back_then_fails(registry, llm):
    bad = {"title": "t", "questions": [make_question().model_dump() | {"options": ["only one"]}]}
    llm.outputs[QuizOutput] = bad                       # fails validation: mcq needs 2+ options
    with pytest.raises(GenerationError):
        registry.engine("nlp").quiz(QuizRequest())
    assert [c["method"] for c in llm.calls] == ["json_schema", "function_calling"]


def test_structured_output_method_fallback(registry, llm):
    llm.fail_methods = {"json_schema"}
    res = registry.engine("nlp").ask(AskRequest(question="What is attention?"))
    assert res.found and [c["method"] for c in llm.calls] == ["json_schema", "function_calling"]


def test_unknown_document_filter_means_no_material(registry):
    with pytest.raises(NoMaterial):
        registry.engine("nlp").quiz(QuizRequest(sources=["missing.pdf"]))


def test_assignment_total_points_are_computed_not_trusted(registry, llm):
    res = registry.engine("nlp").assignment(AssignmentRequest(kind="case_study", num_tasks=2))
    assert res.kind == "case_study" and res.total_points == 10
    assert res.tasks[0].solution and res.rubric                # solutions + rubric always included
    assert "case_study" in llm.human() and "exactly 2 tasks" in llm.human()


def test_each_subject_has_its_own_prompt_and_context(registry, llm):
    registry.engine("databases").ask(AskRequest(question="What does atomicity mean?"))
    assert "Databases" in llm.calls[-1]["messages"][0][1] and "acid.md" in llm.human()
