"""Tiny retrieval check: for each question, is the expected document among the top-k chunks?"""
from __future__ import annotations

import json
from pathlib import Path

from .registry import SubjectRegistry


def hit_rate(registry: SubjectRegistry, subject_id: str, testset: Path, k: int = 4) -> dict:
    engine = registry.engine(subject_id)
    rows = [json.loads(line) for line in testset.read_text(encoding="utf-8").splitlines() if line.strip()]
    misses = []
    for row in rows:
        found = {c.source for c in engine.retrieve(row["question"], k)}
        if row["expected_source"] not in found:
            misses.append(row["question"])
    return {"questions": len(rows), "k": k,
            "hit_rate": round(1 - len(misses) / len(rows), 3) if rows else None, "misses": misses}
