"""FastAPI endpoints for document ingestion and agent chat."""

import logging
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent_graph import build_graph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
app = FastAPI(title="Enterprise Analyst Agent", version="0.1.0")
agent = build_graph()


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)


class ChatResponse(BaseModel):
    answer: str
    token_usage: int
    latency_ms: float


class IngestRequest(BaseModel):
    source: str = Field(min_length=1, description="Document path or source URI")


class IngestResponse(BaseModel):
    status: str
    source: str
    latency_ms: float


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    started_at = time.perf_counter()
    try:
        result: dict[str, Any] = agent.invoke({"question": request.question})
    except NotImplementedError as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    latency_ms = (time.perf_counter() - started_at) * 1_000
    token_usage = int(result.get("token_usage", 0))
    logger.info("chat latency_ms=%.2f token_usage=%d", latency_ms, token_usage)
    return ChatResponse(
        answer=str(result["answer"]),
        token_usage=token_usage,
        latency_ms=latency_ms,
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    started_at = time.perf_counter()
    latency_ms = (time.perf_counter() - started_at) * 1_000
    logger.info("ingest source=%s latency_ms=%.2f", request.source, latency_ms)
    raise HTTPException(
        status_code=501,
        detail="Connect a document loader, embedding model, and Qdrant collection.",
    )
