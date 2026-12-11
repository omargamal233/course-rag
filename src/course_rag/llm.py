from __future__ import annotations

from .config import Settings


def build_llm(settings: Settings):
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set (see .env.example).")
    from langchain_groq import ChatGroq

    kwargs = {}
    if settings.reasoning_effort:
        kwargs["reasoning_effort"] = settings.reasoning_effort
    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=settings.temperature,
        max_retries=2,
        **kwargs,
    )
