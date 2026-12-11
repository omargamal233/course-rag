"""Offline pipeline: load documents -> split into chunks (keeping source/page) -> ready to embed."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .subjects import Subject

SUPPORTED = {".pdf", ".pptx", ".md", ".txt"}


def _pdf(path: Path) -> Iterator[Document]:
    from pypdf import PdfReader

    for i, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            yield Document(page_content=text, metadata={"source": path.name, "page": i, "unit": "page"})


def _pptx(path: Path) -> Iterator[Document]:
    from pptx import Presentation

    for i, slide in enumerate(Presentation(str(path)).slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                parts.append(shape.text_frame.text)
            elif getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    parts.append(" | ".join(cell.text for cell in row.cells))
        if slide.has_notes_slide:
            parts.append(slide.notes_slide.notes_text_frame.text)
        text = "\n".join(p.strip() for p in parts if p and p.strip())
        if text:
            yield Document(page_content=text, metadata={"source": path.name, "page": i, "unit": "slide"})


def _text(path: Path) -> Iterator[Document]:
    text = path.read_text(encoding="utf-8").strip()
    if text:
        yield Document(page_content=text, metadata={"source": path.name, "page": 1, "unit": "file"})


_LOADERS = {".pdf": _pdf, ".pptx": _pptx, ".md": _text, ".txt": _text}


def load_documents(folder: Path) -> tuple[list[Document], int]:
    """Returns (one Document per page/slide/file, number of files read)."""
    docs: list[Document] = []
    files = [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in SUPPORTED and p.is_file()]
    for path in files:
        docs.extend(_LOADERS[path.suffix.lower()](path))
    return docs, len(files)


def build_chunks(subject: Subject) -> tuple[list[Document], int]:
    docs, n_files = load_documents(subject.documents_dir)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=subject.chunk_size,
        chunk_overlap=subject.chunk_overlap,
        separators=["\n\n", "\n", ". ", "؟ ", "? ", " ", ""],   # includes the Arabic question mark
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata.update(subject=subject.id, chunk=i)
    return chunks, n_files
