"""Vector store: one Qdrant collection per subject, so subjects can never leak into each other."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from .config import Settings
from .errors import SubjectNotIngested


@dataclass
class Chunk:
    n: int                 # number used for citations in prompts, starting at 1
    text: str
    source: str
    page: int
    unit: str
    score: float | None = None


class VectorIndex:
    def __init__(self, settings: Settings, embeddings: Callable[[], Embeddings]):
        if settings.qdrant_url:
            self._client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        elif settings.qdrant_path == ":memory:":
            self._client = QdrantClient(":memory:")
        else:
            self._client = QdrantClient(path=settings.qdrant_path)
        self._embeddings = embeddings   # provider, so the model loads only when first needed

    def ready(self, collection: str) -> bool:
        return self._client.collection_exists(collection) and self._client.count(collection).count > 0

    def rebuild(self, collection: str, docs: list[Document]) -> int:
        """Full, idempotent re-index of one subject."""
        emb = self._embeddings()
        if self._client.collection_exists(collection):
            self._client.delete_collection(collection)
        if not docs:
            return 0
        size = len(emb.embed_query("size probe"))
        self._client.create_collection(
            collection, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE)
        )
        self._client.create_payload_index(
            collection_name=collection,
            field_name="metadata.source",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        QdrantVectorStore(client=self._client, collection_name=collection, embedding=emb).add_documents(docs)
        return len(docs)

    def search(self, collection: str, query: str, k: int, sources: list[str] | None = None,
               diverse: bool = False) -> list[Chunk]:
        if not self.ready(collection):
            raise SubjectNotIngested(f"Subject documents are not indexed yet (collection '{collection}').")
        store = QdrantVectorStore(client=self._client, collection_name=collection, embedding=self._embeddings())
        flt = None
        if sources:
            flt = models.Filter(must=[models.FieldCondition(
                key="metadata.source", match=models.MatchAny(any=sources))])
        if diverse:   # quizzes / assignments: spread over the material instead of the k closest chunks
            docs = store.max_marginal_relevance_search(query, k=k, fetch_k=max(40, k * 4), filter=flt)
            pairs = [(d, None) for d in docs]
        else:
            pairs = store.similarity_search_with_score(query, k=k, filter=flt)
        return [
            Chunk(n=i, text=d.page_content, source=d.metadata.get("source", "?"),
                  page=int(d.metadata.get("page", 1)), unit=d.metadata.get("unit", "file"),
                  score=None if s is None else float(s))
            for i, (d, s) in enumerate(pairs, start=1)
        ]
