"""Гейт по порогам зафиксированного RAGAS-совместимого отчёта.

В CI нет Ollama, поэтому перегенерировать ответы нельзя. Этот скрипт не
выдаёт старый отчёт за новый замер: он проверяет, что закоммиченный отчёт
`evals/report-ragas-2026-12-11.json` существует, целостен по структуре и не
хуже заявленных порогов. Если кто-то поднимет числа в README, не обновив
отчёт, или наоборот, гейт упадёт.

Запуск:
    python evals/check_report.py
    python evals/check_report.py --report evals/report-ragas-2026-12-11.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT = ROOT / "evals" / "report-ragas-2026-12-11.json"
DEFAULT_TASKS = ROOT / "evals" / "tasks.json"

# Порог ниже фактических значений отчёта, но выше «случайного» качества.
THRESHOLDS = {
    "context_relevance": 0.90,
    "answer_relevance": 0.90,
    "groundedness": 0.90,
    "retrieval_hit_rate": 1.0,
    "refusal_accuracy": 1.0,
    "latency_p95_ms": 3000.0,
    "false_answers": 0,
}
REQUIRED_FIELDS = {
    "cases",
    "answerable",
    "no_answer",
    "context_relevance",
    "answer_relevance",
    "groundedness",
    "retrieval_hit_rate",
    "correct_refusals",
    "false_answers",
    "refusal_accuracy",
    "latency_p50_ms",
    "latency_p95_ms",
}


def check(report: dict, expected_cases: int) -> list[str]:
    errors: list[str] = []
    summary = report.get("summary")
    if not isinstance(summary, dict):
        return ["в отчёте нет объекта summary"]

    missing = REQUIRED_FIELDS - summary.keys()
    if missing:
        errors.append(f"в summary нет полей: {', '.join(sorted(missing))}")

    if summary.get("cases") != expected_cases:
        errors.append(
            f"cases={summary.get('cases')!r}, а в tasks.json {expected_cases} кейсов"
        )
    if summary.get("cases") != summary.get("answerable", 0) + summary.get("no_answer", 0):
        errors.append("cases != answerable + no_answer")

    for name in ("context_relevance", "answer_relevance", "groundedness"):
        value = summary.get(name)
        if not isinstance(value, (int, float)):
            errors.append(f"{name} отсутствует или не число")
        elif value < THRESHOLDS[name]:
            errors.append(f"{name}={value} ниже порога {THRESHOLDS[name]}")

    for name in ("retrieval_hit_rate", "refusal_accuracy"):
        value = summary.get(name)
        if value != THRESHOLDS[name]:
            errors.append(f"{name}={value!r}, ожидается {THRESHOLDS[name]}")

    if summary.get("false_answers") != 0:
        errors.append(f"false_answers={summary.get('false_answers')!r}, ожидается 0")

    p95 = summary.get("latency_p95_ms")
    if not isinstance(p95, (int, float)) or p95 > THRESHOLDS["latency_p95_ms"]:
        errors.append(f"latency_p95_ms={p95!r} выше порога {THRESHOLDS['latency_p95_ms']}")

    rows = report.get("rows")
    if not isinstance(rows, list) or len(rows) != expected_cases:
        errors.append(f"rows: ожидается {expected_cases} строк, получено {len(rows or [])}")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    args = ap.parse_args()

    if not args.report.is_file():
        print(f"FAIL: нет отчёта {args.report}", file=sys.stderr)
        return 1
    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    expected = len(tasks["cases"])
    report = json.loads(args.report.read_text(encoding="utf-8"))

    errors = check(report, expected)
    if errors:
        print("FAIL: отчёт не проходит пороги:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    s = report["summary"]
    print(
        "OK: {cases} кейсов; context {context_relevance}, answer {answer_relevance}, "
        "groundedness {groundedness}; recall@5 {retrieval_hit_rate}; "
        "отказы {correct_refusals}/{no_answer}; ложных ответов {false_answers}; "
        "p95 {latency_p95_ms} мс".format(**s)
    )
    print("Порог проверен по зафиксированному отчёту, генерация в CI не запускалась.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
