"""Pydantic request/response schemas for the NexusRAG Demo HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class GoldEntry(BaseModel):
    doc_id: str
    must_contain: list[str] = Field(default_factory=list)


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=20)
    issuing_body: str | None = None
    year: int | None = None
    generate: bool = True
    gold: list[GoldEntry] | None = None
    q_id: str | None = None
    log_history: bool = True


class BenchmarkStartRequest(BaseModel):
    include_unverified: bool = False


class ApiError(BaseModel):
    error: str
    hint: str
