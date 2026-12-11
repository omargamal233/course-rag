"""A subject = a folder with subject.yaml + documents/. Adding a subject needs no code."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from .errors import SubjectNotFound


class Subject(BaseModel):
    id: str
    name: str
    name_ar: str = ""
    description: str = ""
    language: str = "en"                 # main language of the documents
    collection: str = ""                 # vector collection; defaults to the id
    chunk_size: int = Field(default=800, ge=200)
    chunk_overlap: int = Field(default=120, ge=0)
    top_k: int = Field(default=6, ge=1, le=20)
    prompt_notes: str = ""               # extra, subject-specific instructions for the LLM
    documents_dir: Path = Path(".")      # filled in by the loader

    @model_validator(mode="after")
    def _defaults(self):
        if not self.collection:
            self.collection = self.id
        return self


def load_subjects(subjects_dir: Path) -> dict[str, Subject]:
    """Every folder with a subject.yaml (names starting with _ or . are ignored)."""
    found: dict[str, Subject] = {}
    if not subjects_dir.exists():
        return found
    for folder in sorted(subjects_dir.iterdir()):
        cfg = folder / "subject.yaml"
        if not folder.is_dir() or folder.name.startswith(("_", ".")) or not cfg.exists():
            continue
        data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
        data.setdefault("id", folder.name)
        if data["id"] != folder.name:
            raise ValueError(f"{cfg}: id '{data['id']}' must match the folder name '{folder.name}'")
        found[data["id"]] = Subject(**data, documents_dir=folder / "documents")
    return found


def get_subject(subjects: dict[str, Subject], subject_id: str) -> Subject:
    try:
        return subjects[subject_id]
    except KeyError:
        raise SubjectNotFound(f"Unknown subject '{subject_id}'") from None
