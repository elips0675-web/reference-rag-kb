"""Замер гибридного поиска на тех же 25 кейсах, что и BM25-baseline.

Четыре варианта:
  bm25              — текущий baseline проекта (ragkb.core.retrieve)
  dense             — только bge-m3 через локальную Ollama
  hybrid_rrf        — BM25 + dense + RRF (k=60), без реранкера
  hybrid_rrf_rerank — RRF top-N -> cross-encoder -> top-5

Считается recall@5 по файлу (как в `python -m ragkb metrics`) и по разделу,
плюс p50/p95 задержки поиска. Внешних API нет: эмбеддинги — локальная Ollama,
реранкер — ONNX через fastembed.

Запуск (из корня проекта):
    python evals/hybrid_bench.py --out evals/report-hybrid-2026-12-12.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragkb.core import (  # noqa: E402
    BM25,
    Chunk,
    load_chunks,
    retrieve,
    split_aspects,
)

TASKS = ROOT / "evals" / "tasks.json"
CORPUS = ROOT / "corpus"
OLLAMA = "http://127.0.0.1:11434"


def ollama_embed(model: str, texts: list[str], batch: int = 16) -> np.ndarray:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch):
        payload = json.dumps({"model": model, "input": texts[start : start + batch]}).encode(
            "utf-8"
        )
        request = urllib.request.Request(
            f"{OLLAMA}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            data = json.loads(response.read())
        vectors.extend(data["embeddings"])
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def dense_top(
    query: np.ndarray, matrix: np.ndarray, chunks: list[Chunk], limit: int
) -> list[tuple[float, Chunk]]:
    scores = matrix @ query
    order = np.argsort(-scores)[:limit]
    return [(float(scores[index]), chunks[index]) for index in order]


def rrf(lists: list[list[tuple[float, Chunk]]], k: int = 60) -> list[tuple[float, Chunk]]:
    fused: dict[tuple[str, str], float] = {}
    by_key: dict[tuple[str, str], Chunk] = {}
    for ranked in lists:
        for rank, (_, chunk) in enumerate(ranked, 1):
            key = (chunk.path, chunk.section)
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
            by_key[key] = chunk
    ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)
    return [(score, by_key[key]) for key, score in ordered]


def expected_files(case: dict) -> list[str]:
    if case.get("expect_files"):
        return list(case["expect_files"])
    if case.get("expect_file"):
        return [case["expect_file"]]
    return []


def expected_sections(case: dict) -> list[str]:
    if case.get("expect_sections"):
        return list(case["expect_sections"])
    if case.get("expect_section"):
        return [case["expect_section"]]
    return []


def percentile(values: list[float], share: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((share / 100) * (len(ordered) - 1)))
    return ordered[min(max(index, 0), len(ordered) - 1)]


def build_lists(
    index: BM25,
    matrix: np.ndarray,
    chunks: list[Chunk],
    question: str,
    vector_fn,
    multi_hop: bool,
    pool: int,
) -> list[list[tuple[float, Chunk]]]:
    lists = [
        retrieve(index, question, pool, multi_hop=multi_hop),
        dense_top(vector_fn(question), matrix, chunks, pool),
    ]
    if multi_hop:
        for aspect in split_aspects(question):
            lists.append(dense_top(vector_fn(aspect), matrix, chunks, pool))
    return lists


def measure(variant: str, ranker, cases: list[dict]) -> dict:
    latencies: list[float] = []
    recall_file = 0
    recall_section = 0
    total = 0
    mh_total = 0
    mh_both = 0
    misses: list[str] = []

    for case in cases:
        started = time.perf_counter()
        ranked = ranker(case)
        latencies.append((time.perf_counter() - started) * 1000)
        top = ranked[:5]
        paths = {chunk.path for _, chunk in top}
        sections = [chunk.section for _, chunk in top]
        if case["type"] == "no_answer":
            continue
        total += 1
        files = expected_files(case)
        sections_expected = expected_sections(case)
        file_hit = any(path in paths for path in files)
        section_hit = any(
            any(expected in actual for actual in sections) for expected in sections_expected
        )
        recall_file += int(file_hit)
        recall_section += int(section_hit)
        if case["type"] == "multi_hop":
            mh_total += 1
            if all(path in paths for path in files):
                mh_both += 1
        if not file_hit:
            misses.append(case["id"])

    return {
        "variant": variant,
        "answerable": total,
        "recall_at_5_file": round(recall_file / total, 3) if total else 0.0,
        "recall_at_5_section": round(recall_section / total, 3) if total else 0.0,
        "multi_hop_both_files": f"{mh_both}/{mh_total}" if mh_total else "—",
        "misses": misses,
        "latency_ms_p50": round(percentile(latencies, 50), 2),
        "latency_ms_p95": round(percentile(latencies, 95), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embed-model", default="bge-m3:latest")
    parser.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3-int8")
    parser.add_argument("--pool", type=int, default=30)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--out", default="evals/report-hybrid.json")
    args = parser.parse_args()

    chunks = load_chunks(CORPUS)
    index = BM25(chunks)
    tasks = json.loads(TASKS.read_text(encoding="utf-8"))
    cases = tasks["cases"]

    texts = [f"{chunk.section}\n{chunk.text}" for chunk in chunks]
    matrix = ollama_embed(args.embed_model, texts)

    # Эмбеддинг запроса меряем отдельно: иначе p95 поиска и p95 «с эмбеддингом»
    # смешиваются и варианты становятся несравнимыми.
    cache: dict[str, np.ndarray] = {}
    embed_ms: list[float] = []
    for case in cases:
        for text in [
            case["question"],
            *(split_aspects(case["question"]) if case["type"] == "multi_hop" else []),
        ]:
            if text in cache:
                continue
            started = time.perf_counter()
            cache[text] = ollama_embed(args.embed_model, [text])[0]
            embed_ms.append((time.perf_counter() - started) * 1000)

    def query_vector(question: str) -> np.ndarray:
        return cache[question]

    reranker = None
    if not args.no_rerank:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        reranker = TextCrossEncoder(model_name=args.reranker)

    def bm25_ranker(case: dict):
        return retrieve(
            index,
            case["question"],
            5,
            multi_hop=case["type"] == "multi_hop",
        )

    def dense_ranker(case: dict):
        return dense_top(query_vector(case["question"]), matrix, chunks, 5)

    def hybrid_ranker(case: dict):
        lists = build_lists(
            index,
            matrix,
            chunks,
            case["question"],
            query_vector,
            case["type"] == "multi_hop",
            args.pool,
        )
        return rrf(lists)[:5]

    def hybrid_rerank_ranker(case: dict):
        lists = build_lists(
            index,
            matrix,
            chunks,
            case["question"],
            query_vector,
            case["type"] == "multi_hop",
            args.pool,
        )
        fused = rrf(lists)[: args.pool]
        documents = [f"{chunk.section}\n{chunk.text}" for _, chunk in fused]
        scores = list(reranker.rerank(case["question"], documents, batch_size=16))
        order = sorted(range(len(fused)), key=lambda i: scores[i], reverse=True)
        return [(float(scores[i]), fused[i][1]) for i in order[:5]]

    # Прогрев: первый запрос каждого варианта не идёт в замер.
    for ranker in (
        bm25_ranker,
        dense_ranker,
        hybrid_ranker,
        hybrid_rerank_ranker if reranker else hybrid_ranker,
    ):
        if cases:
            ranker(cases[0])

    variants = [
        measure("bm25", bm25_ranker, cases),
        measure("dense", dense_ranker, cases),
        measure("hybrid_rrf", hybrid_ranker, cases),
    ]
    if reranker is not None:
        variants.append(measure("hybrid_rrf_rerank", hybrid_rerank_ranker, cases))

    report = {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus": {
            "files": len({chunk.path for chunk in chunks}),
            "chunks": len(chunks),
        },
        "cases": len(cases),
        "embed_model": args.embed_model,
        "reranker": args.reranker if reranker is not None else None,
        "pool": args.pool,
        "rank_fusion": "rrf k=60",
        "embedding_ms_p50": round(percentile(embed_ms, 50), 2),
        "embedding_ms_p95": round(percentile(embed_ms, 95), 2),
        "embedding_note": "эмбеддинг запроса через Ollama, вне задержки поиска",
        "variants": variants,
    }
    target = ROOT / args.out
    target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for item in variants:
        print(
            f"{item['variant']:<20} recall@5 file {item['recall_at_5_file']:.0%} "
            f"section {item['recall_at_5_section']:.0%} "
            f"p50 {item['latency_ms_p50']} ms "
            f"p95 {item['latency_ms_p95']} ms "
            f"misses {item['misses'] or '—'}"
        )
    print(
        f"{'embedding запроса':<20} p50 {report['embedding_ms_p50']} ms "
        f"p95 {report['embedding_ms_p95']} ms (вне поиска)"
    )
    print(f"Отчёт: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
