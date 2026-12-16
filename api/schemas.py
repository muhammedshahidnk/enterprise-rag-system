
from pydantic import BaseModel, Field
from typing import Any


class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=2,
        max_length=5000,
        description="User question"
    )


class QueryResponse(BaseModel):
    answer: str
    sources: list[Any] = []
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    application: str
