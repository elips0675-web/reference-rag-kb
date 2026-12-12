"""Микрозамер реранкера: сколько реально стоит один запрос на CPU.

Берём реальные чанки корпуса, вопрос и меряем:
  - bge-reranker-v2-m3-int8 на 30 и 10 документах;
  - ms-marco-MiniLM-L-6-v2 (маленький, 0.08 ГБ) на тех же 30.
Плюс отдельно — цена эмбеддинга запроса через Ollama.

Запуск: python evals/rerank_probe.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragkb.core import load_chunks  # noqa: E402


def ollama_embed_ms(model: str, text: str) -> float:
    payload = json.dumps({"model": model, "input": text}).encode("utf-8")
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        response.read()
    return (time.perf_counter() - started) * 1000


def bench(model: str, question: str, docs: list[str], repeats: int = 3) -> dict:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    encoder = TextCrossEncoder(model_name=model)
    list(encoder.rerank(question, docs[:2]))  # прогрев

    times: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        scores = list(encoder.rerank(question, docs))
        times.append((time.perf_counter() - started) * 1000)
    return {
        "model": model,
        "docs": len(docs),
        "runs_ms": [round(value, 1) for value in times],
        "median_ms": round(statistics.median(times), 1),
        "top_score": round(float(max(scores)), 3),
    }


def main() -> int:
    chunks = load_chunks(ROOT / "corpus")
    question = "Зачем нужен rerank после поиска?"
    docs = [f"{chunk.section}\n{chunk.text}" for chunk in chunks][:30]

    embed_runs = [round(ollama_embed_ms("bge-m3:latest", question), 1) for _ in range(5)]
    print(f"embed bge-m3 через Ollama: медиана {statistics.median(embed_runs)} мс")

    results = [
        bench("BAAI/bge-reranker-v2-m3-int8", question, docs),
        bench("BAAI/bge-reranker-v2-m3-int8", question, docs[:10]),
        bench("Xenova/ms-marco-MiniLM-L-6-v2", question, docs),
    ]
    for item in results:
        print(
            f"{item['model']:<34} docs={item['docs']:<3} "
            f"median={item['median_ms']} мс runs={item['runs_ms']}"
        )
    target = ROOT / "evals" / "report-rerank-probe-2026-12-12.json"
    target.write_text(
        json.dumps(
            {"question": question, "embed_ms": embed_runs, "rerank": results},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Отчёт: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
