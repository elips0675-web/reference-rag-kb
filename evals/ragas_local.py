"""RAGAS-совместимый замер на своём корпусе Reference-RAG-KB.

Считает четыре метрики по 25 кейсам `evals/tasks.json`:
  * context relevance  — насколько выданные чанки нужны для ответа;
  * answer relevance   — насколько ответ отвечает на вопрос;
  * groundedness       — насколько утверждения ответа подтверждены контекстом;
  * latency p50/p95    — поиск + генерация.

Это не пакет `ragas`: метрики реализованы локально по тем же определениям,
судья — та же локальная модель через Ollama. Причина: Python 3.14 и офлайн-
прогон без ключей. Отличие от библиотеки зафиксировано в README.

Запуск:
    python evals/ragas_local.py
    python evals/ragas_local.py --model qwen3:8b-32k --out evals/report.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragkb.core import BM25, load_index, retrieve  # noqa: E402

OLLAMA = "http://127.0.0.1:11434"
REFUSAL = "нет ответа в базе"


def ollama(prompt: str, model: str, *, num_predict: int = 180, timeout: int = 300) -> dict:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"num_ctx": 8192, "num_predict": num_predict, "temperature": 0},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{OLLAMA}/api/generate",
        data=body,
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def answer_prompt(question: str, chunks: list) -> str:
    context = "\n\n".join(
        f"[{chunk.citation()}]\n{chunk.text[:1400]}" for _, chunk in chunks
    )
    return (
        "Ты отвечаешь только по предоставленному контексту.\n"
        "Правила: 1) не добавляй факты из памяти; 2) укажи источник в виде "
        "«файл §раздел»; 3) если ответа в контексте нет, напиши ровно: "
        "«Нет ответа в базе». 4) не более двух предложений.\n\n"
        f"Контекст:\n{context}\n\nВопрос: {question}\nОтвет:"
    )


def judge_prompt(question: str, context: str, answer: str) -> str:
    return (
        "Ты строгий оценщик RAG. Верни только JSON без пояснений.\n"
        f"Вопрос: {question}\n\nКонтекст:\n{context}\n\nОтвет: {answer}\n\n"
        "Оцени по шкале 0..1:\n"
        "context_relevance — какая доля контекста действительно нужна для ответа;\n"
        "answer_relevance — насколько ответ отвечает именно на вопрос;\n"
        "groundedness — насколько каждое утверждение ответа подтверждено контекстом; "
        "если ответ — корректный отказ, поставь 1.\n"
        'Формат: {"context_relevance": 0.0, "answer_relevance": 0.0, '
        '"groundedness": 0.0, "comment": "кратко"}'
    )


def parse_json(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}


def clamp(value) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def is_refusal(answer: str) -> bool:
    return REFUSAL in answer.lower()


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((p / 100) * (len(ordered) - 1))))
    return round(ordered[index], 1)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3:8b-32k")
    parser.add_argument("--out", default="evals/report-ragas-2026-12-11.json")
    parser.add_argument("--only", default="", help="id кейса или префикс типа: fact, multi_hop, no_answer")
    args = parser.parse_args()

    tasks = json.loads((ROOT / "evals" / "tasks.json").read_text(encoding="utf-8"))
    threshold = tasks.get("threshold", 20)
    cases = tasks["cases"]
    if args.only:
        cases = [
            case
            for case in cases
            if case["id"] == args.only or case["type"] == args.only
        ]

    index: BM25 = load_index(ROOT / "index.json", ROOT / "corpus")
    rows = []
    for case in cases:
        started = time.perf_counter()
        retrieved = retrieve(index, case["question"], limit=5, multi_hop=case["type"] == "multi_hop")
        retrieval_ms = (time.perf_counter() - started) * 1000
        context = "\n\n".join(f"[{chunk.citation()}]\n{chunk.text[:1400]}" for _, chunk in retrieved)

        gen_started = time.perf_counter()
        try:
            generated = ollama(answer_prompt(case["question"], retrieved), args.model)
            answer = str(generated.get("response", "")).strip()
        except Exception as error:  # noqa: BLE001
            print(f"{case['id']}: ошибка генерации: {error}")
            return 2
        gen_ms = (time.perf_counter() - gen_started) * 1000
        total_ms = retrieval_ms + gen_ms

        refused = is_refusal(answer)
        expected_no_answer = case["type"] == "no_answer"

        if expected_no_answer:
            context_rel = 0.0 if refused else None
            answer_rel = 1.0 if refused else 0.0
            grounded = 1.0 if refused else 0.0
            comment = "корректный отказ" if refused else "ответ на внешний вопрос"
        else:
            judged = parse_json(ollama(judge_prompt(case["question"], context, answer), args.model, num_predict=220).get("response", ""))
            context_rel = clamp(judged.get("context_relevance"))
            answer_rel = clamp(judged.get("answer_relevance"))
            grounded = clamp(judged.get("groundedness"))
            comment = str(judged.get("comment", ""))[:160]

        expect_files = case.get("expect_files") or ([case["expect_file"]] if case.get("expect_file") else [])
        got_files = [chunk.path for _, chunk in retrieved]
        retrieval_hit = all(name in got_files for name in expect_files) if expect_files else None
        contains_hit = (
            all(term.lower() in answer.lower() for term in case.get("contains", []))
            if case.get("contains")
            else None
        )

        row = {
            "id": case["id"],
            "type": case["type"],
            "question": case["question"],
            "answer": answer,
            "refused": refused,
            "retrieval_hit": retrieval_hit,
            "contains_hit": contains_hit,
            "context_relevance": context_rel,
            "answer_relevance": answer_rel,
            "groundedness": grounded,
            "retrieval_ms": round(retrieval_ms, 1),
            "generation_ms": round(gen_ms, 1),
            "latency_ms": round(total_ms, 1),
            "judge_comment": comment,
            "citations": [chunk.citation() for _, chunk in retrieved],
        }
        rows.append(row)
        print(
            f"{case['id']:<6} {case['type']:<10} "
            f"ctx={context_rel if context_rel is not None else '—':<5} "
            f"ans={answer_rel:<4} ground={grounded:<4} "
            f"{total_ms:6.0f} мс  {'refusal' if refused else ''}"
        )

    answerable = [row for row in rows if row["type"] != "no_answer"]
    no_answer = [row for row in rows if row["type"] == "no_answer"]
    latencies = [row["latency_ms"] for row in rows]

    def avg(key: str, source: list[dict]) -> float:
        values = [row[key] for row in source if row.get(key) is not None]
        return round(statistics.fmean(values), 3) if values else 0.0

    summary = {
        "cases": len(rows),
        "answerable": len(answerable),
        "no_answer": len(no_answer),
        "context_relevance": avg("context_relevance", answerable),
        "answer_relevance": avg("answer_relevance", rows),
        "groundedness": avg("groundedness", rows),
        "retrieval_hit_rate": round(
            sum(1 for row in rows if row["retrieval_hit"]) / max(1, sum(1 for row in rows if row["retrieval_hit"] is not None)), 3
        ),
        "contains_hit_rate": round(
            sum(1 for row in answerable if row["contains_hit"]) / max(1, len(answerable)), 3
        ),
        "correct_refusals": sum(1 for row in no_answer if row["refused"]),
        "false_answers": sum(1 for row in no_answer if not row["refused"]),
        "refusal_accuracy": round(
            sum(1 for row in no_answer if row["refused"]) / max(1, len(no_answer)), 3
        ),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "limitations": "судья — та же локальная модель (самооценка завышает groundedness); "
        "контекст обрезан до 1400 символов на чанк; F-11 спрашивает долю, которой в тексте нет",
        "threshold_note": f"порог старых эвалов: {threshold}/{len(rows)}; здесь он не применяется",
    }

    report = {
        "model": args.model,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "method": "RAGAS-совместимые метрики: retrieval BM25 top-5, ответ локальной модели, судья — локальная модель",
        "summary": summary,
        "rows": rows,
    }
    out = ROOT / args.out
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\nИтог")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"\nJSON: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
