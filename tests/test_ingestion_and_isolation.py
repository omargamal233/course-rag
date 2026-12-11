import pytest
from pptx import Presentation
from qdrant_client import models

from course_rag.errors import SubjectNotIngested
from course_rag.ingestion import build_chunks, load_documents
from course_rag.subjects import load_subjects

NLP_FILES = {"week1_tokenization_ngrams.md", "week2_word_embeddings.md", "week3_transformers.md"}


def test_chunks_keep_source_page_and_subject(settings):
    chunks, n_files = build_chunks(load_subjects(settings.subjects_dir)["nlp"])
    assert n_files == 3 and len(chunks) >= 3
    assert {c.metadata["source"] for c in chunks} == NLP_FILES
    assert all({"page", "unit", "subject", "chunk"} <= set(c.metadata) for c in chunks)


def test_pptx_slides_become_pages(tmp_path):
    prs = Presentation()
    for title in ("Intro to NLP", "Tokenization"):
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = f"Body of {title}"
    prs.save(tmp_path / "week1.pptx")
    docs, n = load_documents(tmp_path)
    assert n == 1 and [d.metadata["page"] for d in docs] == [1, 2]
    assert {d.metadata["unit"] for d in docs} == {"slide"}


def test_reingest_replaces_instead_of_duplicating(registry):
    first = registry.ingest("nlp")
    second = registry.ingest("nlp")
    assert first.chunks == second.chunks
    assert registry.index._client.count("nlp").count == second.chunks


def test_not_ingested_subject_is_reported(empty_registry):
    with pytest.raises(SubjectNotIngested):
        empty_registry.engine("nlp").retrieve("tokenization")


def test_subjects_never_leak_into_each_other(registry):
    nlp_hits = registry.engine("nlp").retrieve("ACID transactions foreign key joins", k=10)
    db_hits = registry.engine("databases").retrieve("tokenization word embeddings attention", k=10)
    assert {c.source for c in nlp_hits} <= NLP_FILES
    assert {c.source for c in db_hits} == {"acid.md"}


def test_document_filter_restricts_sources(registry):
    hits = registry.engine("nlp").retrieve("attention", k=10, sources=["week2_word_embeddings.md"])
    assert hits and {c.source for c in hits} == {"week2_word_embeddings.md"}


def test_rebuild_indexes_source_filter_field(empty_registry, monkeypatch):
    client = empty_registry.index._client
    original_create_payload_index = client.create_payload_index
    created_indexes = []

    def record_payload_index(**kwargs):
        created_indexes.append(kwargs)
        return original_create_payload_index(**kwargs)

    monkeypatch.setattr(client, "create_payload_index", record_payload_index)
    empty_registry.ingest("nlp")

    assert created_indexes == [{
        "collection_name": "nlp",
        "field_name": "metadata.source",
        "field_schema": models.PayloadSchemaType.KEYWORD,
    }]


def test_diverse_retrieval_works(registry):
    hits = registry.engine("nlp").retrieve("natural language processing", k=6, diverse=True)
    assert len(hits) == 6 and hits[0].score is None
