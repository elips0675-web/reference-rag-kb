"""HTTP-слой стека: BM25 + pgvector, слияние RRF, healthcheck по компонентам.

Один процесс на uvicorn. База и Redis — снаружи (docker compose), эмбеддинги —
локальная Ollama. Если Ollama или таблица эмбеддингов недоступны, поиск
деградирует до BM25, а /health честно показывает, что именно не работает.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
import redis
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ragkb.core import BM25, Chunk, load_chunks, retrieve

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://ragkb:ragkb@postgres:5432/ragkb")
REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3:latest")
CORPUS = Path(os.environ.get("CORPUS_DIR", "/app/corpus"))
POOL = int(os.environ.get("POOL", "30"))
JOB_KEY = "ragkb:jobs"
STATUS_KEY = "ragkb:ingest:status"

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id text PRIMARY KEY,
    path text NOT NULL,
    section text NOT NULL,
    body text NOT NULL,
    embedding vector(1024)
);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE TABLE IF NOT EXISTS queries (
    id bigserial PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    question text NOT NULL,
    mode text NOT NULL,
    hits integer NOT NULL,
    latency_ms real NOT NULL
);
"""


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=5, ge=1, le=20)


class AskHit(BaseModel):
    path: str
    section: str
    body: str
    score: float


class AskResponse(BaseModel):
    question: str
    mode: str
    hits: list[AskHit]
    latency_ms: float


chunks: list[Chunk] = []
index: BM25 | None = None
_ollama_ok: tuple[float, bool, str] = (0.0, False, "unknown")


@asynccontextmanager
async def lifespan(_: FastAPI):
    global chunks, index
    chunks = load_chunks(CORPUS)
    index = BM25(chunks)
    with psycopg.connect(DATABASE_URL, autocommit=True) as connection:
        connection.execute(SCHEMA)
        rows = connection.execute("SELECT count(*) FROM chunks").fetchone()[0]
    if rows == 0:
        redis.Redis.from_url(REDIS_URL).lpush(JOB_KEY, json.dumps({"type": "ingest"}))
    yield


app = FastAPI(title="ragkb stack", version="1.0", lifespan=lifespan)


def _redis() -> redis.Redis:
    return redis.Redis.from_url(REDIS_URL, socket_timeout=2)


def _embed(texts: list[str], timeout: float = 120) -> list[list[float]]:
    payload = json.dumps({"model": EMBED_MODEL, "input": texts}).encode("utf-8")
    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())["embeddings"]


def _dense(question: str, limit: int) -> list[tuple[float, Chunk]]:
    vector = _embed([question])[0]
    literal = "[" + ",".join(f"{value:.8f}" for value in vector) + "]"
    with psycopg.connect(DATABASE_URL) as connection:
        rows = connection.execute(
            """
            SELECT path, section, body, 1 - (embedding <=> %s::vector) AS score
            FROM chunks
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (literal, literal, limit),
        ).fetchall()
    return [
        (float(score), Chunk(path=path, section=section, text=body, tokens=[]))
        for path, section, body, score in rows
    ]


def _rrf(lists: list[list[tuple[float, Chunk]]], k: int = 60) -> list[tuple[float, Chunk]]:
    fused: dict[tuple[str, str], float] = {}
    by_key: dict[tuple[str, str], Chunk] = {}
    for ranked in lists:
        for rank, (_, chunk) in enumerate(ranked, 1):
            key = (chunk.path, chunk.section)
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
            by_key[key] = chunk
    ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)
    return [(score, by_key[key]) for key, score in ordered]


@app.get("/health")
def health() -> dict:
    report: dict[str, object] = {"service": "ragkb-stack", "components": {}}
    components = report["components"]
    assert isinstance(components, dict)

    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=2) as connection:
            count = connection.execute("SELECT count(*) FROM chunks").fetchone()[0]
        components["postgres"] = f"ok ({count} chunks)"
    except Exception as error:  # noqa: BLE001
        components["postgres"] = f"fail: {type(error).__name__}"
        count = 0

    try:
        components["redis"] = "ok" if _redis().ping() else "fail"
    except Exception as error:  # noqa: BLE001
        components["redis"] = f"fail: {type(error).__name__}"

    try:
        global _ollama_ok
        now = time.time()
        if now - _ollama_ok[0] > 15:
            try:
                _embed(["ping"])
                _ollama_ok = (now, True, f"ok ({EMBED_MODEL})")
            except Exception as error:  # noqa: BLE001
                _ollama_ok = (now, False, f"fail: {type(error).__name__}")
        components["ollama"] = _ollama_ok[2]
        dense_ready = _ollama_ok[1] and count > 0
    except Exception as error:  # noqa: BLE001
        components["ollama"] = f"fail: {type(error).__name__}"
        dense_ready = False

    report["mode"] = "hybrid" if dense_ready else "bm25"
    report["status"] = "ok" if str(components.get("postgres", "")).startswith("ok") else "degraded"
    return report


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if index is None:
        raise HTTPException(status_code=503, detail="index is not built yet")
    started = time.perf_counter()
    lists = [retrieve(index, request.question, POOL)]
    mode = "bm25"
    try:
        dense = _dense(request.question, POOL)
        if dense:
            lists.append(dense)
            mode = "hybrid"
    except Exception:  # noqa: BLE001
        mode = "bm25"

    ranked = _rrf(lists) if len(lists) > 1 else lists[0]
    top = ranked[: request.limit]
    latency = (time.perf_counter() - started) * 1000

    try:
        with psycopg.connect(DATABASE_URL, autocommit=True) as connection:
            connection.execute(
                "INSERT INTO queries (question, mode, hits, latency_ms) VALUES (%s, %s, %s, %s)",
                (request.question, mode, len(top), latency),
            )
    except Exception:  # noqa: BLE001
        pass

    return AskResponse(
        question=request.question,
        mode=mode,
        hits=[
            AskHit(path=chunk.path, section=chunk.section, body=chunk.text, score=round(score, 6))
            for score, chunk in top
        ],
        latency_ms=round(latency, 2),
    )
