"""HTTP surface used by the Eng Hub platform (server-to-server).

The platform authenticates the user, checks enrolment / teaching assignment, then calls this
service with the shared X-Internal-Key. This service never sees user accounts.
"""
from __future__ import annotations

import hmac

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from .config import Settings
from .errors import GenerationError, NoMaterial, SubjectNotFound, SubjectNotIngested
from .registry import SubjectRegistry
from .schemas import (AskRequest, AskResponse, AssignmentRequest, AssignmentResponse, IngestResponse,
                      QuizRequest, QuizResponse, SubjectInfo)


def create_app(settings: Settings | None = None, registry: SubjectRegistry | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    registry = registry or SubjectRegistry(settings)
    app = FastAPI(title="Eng Hub Course RAG", version="0.1.0")

    def require_key(x_internal_key: str | None = Header(default=None)) -> None:
        if settings.internal_api_key and not hmac.compare_digest(
                x_internal_key or "", settings.internal_api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Internal-Key")

    api = APIRouter(dependencies=[Depends(require_key)])

    @api.get("/subjects", response_model=list[SubjectInfo])
    def list_subjects():
        return registry.list_info()

    @api.post("/subjects/{subject_id}/ask", response_model=AskResponse)
    def ask(subject_id: str, req: AskRequest):
        return registry.engine(subject_id).ask(req)

    @api.post("/subjects/{subject_id}/quiz", response_model=QuizResponse)
    def quiz(subject_id: str, req: QuizRequest):
        return registry.engine(subject_id).quiz(req)

    @api.post("/subjects/{subject_id}/assignment", response_model=AssignmentResponse)
    def assignment(subject_id: str, req: AssignmentRequest):
        return registry.engine(subject_id).assignment(req)

    @api.post("/subjects/{subject_id}/ingest", response_model=IngestResponse)
    def ingest(subject_id: str):
        """Re-index a subject after documents in subjects/<id>/documents changed."""
        return registry.ingest(subject_id)

    app.include_router(api)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    def _error(status: int):
        async def handler(_: Request, exc: Exception):
            return JSONResponse(status_code=status, content={"detail": str(exc)})
        return handler

    app.add_exception_handler(SubjectNotFound, _error(404))
    app.add_exception_handler(SubjectNotIngested, _error(409))
    app.add_exception_handler(NoMaterial, _error(422))
    app.add_exception_handler(GenerationError, _error(502))
    return app
