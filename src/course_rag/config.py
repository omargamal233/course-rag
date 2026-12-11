from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-120b"
    temperature: float = 0.2
    reasoning_effort: str | None = "medium"
    structured_output_method: str = "json_schema"   # falls back to function_calling automatically
    embedding_model: str = "intfloat/multilingual-e5-small"
    subjects_dir: Path = ROOT / "subjects"
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_path: str = str(ROOT / "data" / "qdrant")  # ":memory:" is allowed (tests)
    internal_api_key: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(ROOT / ".env")
        env = os.environ.get
        return cls(
            groq_api_key=env("GROQ_API_KEY") or None,
            groq_model=env("GROQ_MODEL", cls.groq_model),
            reasoning_effort=env("REASONING_EFFORT", "medium") or None,
            embedding_model=env("EMBEDDING_MODEL") or env("EMBEDDING_MODEL_NAME", cls.embedding_model),
            subjects_dir=Path(env("SUBJECTS_DIR", str(ROOT / "subjects"))),
            qdrant_url=env("QDRANT_URL") or None,
            qdrant_api_key=env("QDRANT_API_KEY") or None,
            qdrant_path=env("QDRANT_PATH", str(ROOT / "data" / "qdrant")),
            internal_api_key=env("INTERNAL_API_KEY") or None,
        )
