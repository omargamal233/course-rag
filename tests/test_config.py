from course_rag.config import Settings
from course_rag.store import VectorIndex


def test_from_env_accepts_legacy_embedding_name_and_qdrant_key(monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", r"C:\models\e5")
    monkeypatch.setenv("QDRANT_API_KEY", "test-qdrant-key")

    settings = Settings.from_env()

    assert settings.embedding_model == r"C:\models\e5"
    assert settings.qdrant_api_key == "test-qdrant-key"


def test_cloud_qdrant_client_receives_api_key(monkeypatch):
    client_options = []

    def fake_client(**kwargs):
        client_options.append(kwargs)
        return object()

    monkeypatch.setattr("course_rag.store.QdrantClient", fake_client)
    settings = Settings(qdrant_url="https://qdrant.example", qdrant_api_key="test-key")

    VectorIndex(settings, embeddings=lambda: None)

    assert client_options == [{"url": "https://qdrant.example", "api_key": "test-key"}]
