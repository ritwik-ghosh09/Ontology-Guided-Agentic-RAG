"""Pydantic models for API request/response and WebSocket messages."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None


class TodoOut(BaseModel):
    id: int
    description: str
    agent: str
    status: str


class ConfigRequest(BaseModel):
    llm_model: str | None = None
    ollama_host: str | None = None
    temperature: float | None = Field(None, ge=0.0, le=2.0)


class ConfigResponse(BaseModel):
    llm_model: str
    ollama_host: str
    temperature: float
