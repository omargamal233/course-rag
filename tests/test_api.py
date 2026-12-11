import pytest
from fastapi.testclient import TestClient

from conftest import HashingEmbeddings
from course_rag.api import create_app
from course_rag.registry import SubjectRegistry

KEY = {"X-Internal-Key": "secret"}


@pytest.fixture
def client(settings, registry):
    return TestClient(create_app(settings, registry))


def test_health_is_open_but_api_needs_key(client):
    assert client.get("/health").status_code == 200
    assert client.get("/subjects").status_code == 401
    assert client.get("/subjects", headers={"X-Internal-Key": "wrong"}).status_code == 401


def test_list_subjects(client):
    body = client.get("/subjects", headers=KEY).json()
    assert {s["id"] for s in body} == {"nlp", "databases"} and all(s["ready"] for s in body)


def test_ask_quiz_assignment_roundtrip(client):
    r = client.post("/subjects/nlp/ask", headers=KEY, json={"question": "What is BPE?"})
    assert r.status_code == 200 and r.json()["found"] and r.json()["sources"]
    r = client.post("/subjects/nlp/quiz", headers=KEY,
                    json={"num_questions": 3, "types": ["mcq", "essay", "coding"], "difficulty": "mixed"})
    assert r.status_code == 200 and r.json()["questions"][0]["answer"]
    r = client.post("/subjects/nlp/assignment", headers=KEY, json={"kind": "lab", "num_tasks": 2})
    assert r.status_code == 200 and r.json()["total_points"] == 10


def test_errors_map_to_http_codes(client, settings, llm):
    assert client.post("/subjects/chemistry/ask", headers=KEY, json={"question": "x"}).status_code == 404
    assert client.post("/subjects/nlp/quiz", headers=KEY, json={"num_questions": 0}).status_code == 422
    assert client.post("/subjects/nlp/quiz", headers=KEY, json={"types": ["riddle"]}).status_code == 422
    assert client.post("/subjects/nlp/quiz", headers=KEY, json={"sources": ["nope.pdf"]}).status_code == 422
    fresh = TestClient(create_app(settings, SubjectRegistry(settings, embeddings=HashingEmbeddings(), llm=llm)))
    assert fresh.post("/subjects/nlp/ask", headers=KEY, json={"question": "x"}).status_code == 409


def test_ingest_endpoint_makes_subject_ready(settings, empty_registry):
    c = TestClient(create_app(settings, empty_registry))
    assert not any(s["ready"] for s in c.get("/subjects", headers=KEY).json())
    r = c.post("/subjects/nlp/ingest", headers=KEY)
    assert r.json()["documents"] == 3 and r.json()["chunks"] >= 3
    ready = {s["id"]: s["ready"] for s in c.get("/subjects", headers=KEY).json()}
    assert ready == {"nlp": True, "databases": False}
