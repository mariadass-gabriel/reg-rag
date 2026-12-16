"""Request and response schemas of the API."""
from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)
    config: str | None = Field(default=None, pattern="^[ABC]$")


class StreamRequest(AskRequest):
    mode: Literal["rag", "agent"] = "rag"


class Passage(BaseModel):
    ref: str
    chunk_id: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[str]
    config: str
    passages: list[Passage]
    latency_s: float


class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    max_steps: int = Field(default=5, ge=1, le=10)


class HealthResponse(BaseModel):
    status: str
    version: str
