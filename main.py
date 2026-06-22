"""Drill 10 — Typed Retrieval Endpoint."""

from typing import List

from fastapi import FastAPI
from pydantic import BaseModel, Field

from retrieval import retrieve_top_k

app = FastAPI(title="Drill 10 — Typed Retrieval Endpoint")


class RetrieveRequest(BaseModel):
    """Request body for POST /retrieve."""

    query: str = Field(..., min_length=1, max_length=500)
    k: int = Field(3, ge=1, le=10)


class Chunk(BaseModel):
    """One retrieved chunk."""

    chunk_id: int
    text: str
    score: float


class RetrieveResponse(BaseModel):
    """Response body for POST /retrieve."""

    retrieved: List[Chunk]


class HealthResponse(BaseModel):
    """Response body for GET /healthz."""

    status: str


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest) -> RetrieveResponse:
    """Retrieve top-k chunks for a query."""

    raw = retrieve_top_k(req.query, req.k)

    return RetrieveResponse(
        retrieved=[Chunk(**item) for item in raw]
    )


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    """Liveness probe."""

    return HealthResponse(status="ok")