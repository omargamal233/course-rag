from __future__ import annotations

from langchain_core.embeddings import Embeddings

from .config import Settings


class E5Embeddings(Embeddings):
    """multilingual-e5 models expect 'query: ' / 'passage: ' prefixes; this adds them."""

    def __init__(self, inner: Embeddings):
        self._inner = inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed_documents([f"passage: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(f"query: {text}")


def build_embeddings(settings: Settings) -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings   # heavy import, so lazy

    inner = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )
    return E5Embeddings(inner) if "e5" in settings.embedding_model.lower() else inner
