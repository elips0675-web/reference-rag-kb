"""Воркер очереди: считает эмбеддинги чанков и кладёт их в pgvector.

Очередь — Redis (BRPOP), задания — JSON. Сейчас одно задание: `ingest`.
Воркер терпим к недоступной Ollama: пробует снова с паузой и не теряет задание.
Статус пишется в `ragkb:ingest:status`, его видно в /health и в README.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

import psycopg
import redis

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://ragkb:ragkb@postgres:5432/ragkb")
REDIS_URL = os.environ.get("REDIS_URL", "redis://redis:6379/0")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3:latest")
CORPUS = Path(os.environ.get("CORPUS_DIR", "/app/corpus"))
BATCH = int(os.environ.get("EMBED_BATCH", "16"))
JOB_KEY = "ragkb:jobs"
STATUS_KEY = "ragkb:ingest:status"


def embed(texts: list[str], attempts: int = 30) -> list[list[float]]:
    payload = json.dumps({"model": EMBED_MODEL, "input": texts}).encode("utf-8")
    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.loads(response.read())["embeddings"]
        except Exception as error:  # noqa: BLE001
            print(f"ollama {type(error).__name__}, попытка {attempt}/{attempts}", flush=True)
            if attempt == attempts:
                raise
            time.sleep(5)
    raise RuntimeError("unreachable")


def ingest(connection: psycopg.Connection, client: redis.Redis) -> None:
    from ragkb.core import load_chunks

    chunks = load_chunks(CORPUS)
    client.set(STATUS_KEY, f"embedding 0/{len(chunks)}")
    done = 0
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start : start + BATCH]
        vectors = embed([f"{chunk.section}\n{chunk.text}" for chunk in batch])
        rows = [
            (
                f"{chunk.path}::{chunk.section}",
                chunk.path,
                chunk.section,
                chunk.text,
                "[" + ",".join(f"{value:.8f}" for value in vector) + "]",
            )
            for chunk, vector in zip(batch, vectors, strict=True)
        ]
        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO chunks (id, path, section, body, embedding)
                VALUES (%s, %s, %s, %s, %s::vector)
                ON CONFLICT (id) DO UPDATE
                SET body = EXCLUDED.body, embedding = EXCLUDED.embedding
                """,
                rows,
            )
        connection.commit()
        done += len(rows)
        client.set(STATUS_KEY, f"embedded {done}/{len(chunks)}")
        print(f"ingest {done}/{len(chunks)}", flush=True)
    client.set(STATUS_KEY, f"done {done}")


def main() -> None:
    client = redis.Redis.from_url(REDIS_URL)
    with psycopg.connect(DATABASE_URL) as connection:
        while True:
            try:
                item = client.brpop(JOB_KEY, timeout=5)
            except redis.RedisError as error:
                print(f"redis {type(error).__name__}: ждём", flush=True)
                time.sleep(5)
                continue
            if not item:
                continue
            _, raw = item
            try:
                job = json.loads(raw)
            except json.JSONDecodeError:
                print(f"битое задание: {raw!r}", flush=True)
                continue
            if job.get("type") == "ingest":
                client.set(STATUS_KEY, "running")
                try:
                    ingest(connection, client)
                except Exception as error:  # noqa: BLE001
                    client.set(STATUS_KEY, f"fail: {type(error).__name__}: {error}")
                    print(f"ingest failed: {error}", flush=True)
                    time.sleep(10)
                    client.lpush(JOB_KEY, raw)
            else:
                print(f"неизвестное задание: {job}", flush=True)


if __name__ == "__main__":
    main()
