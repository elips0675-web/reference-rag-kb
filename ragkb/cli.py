"""CLI reference-проекта: index, ask, eval, metrics, serve, check.

Только стандартная библиотека: индекс, поиск, эвалы, метрики и HTTP-сервис
запускаются одной командой `python -m ragkb …` без установки зависимостей.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .core import (
    BM25,
    Answer,
    ask,
    corpus_hash,
    load_chunks,
    load_index,
    retrieve,
    save_index,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = ROOT / "corpus"
DEFAULT_INDEX = ROOT / "index.json"
TASKS = ROOT / "evals" / "tasks.json"
QUERY_LOG = ROOT / "logs" / "queries.jsonl"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def cmd_index(args: argparse.Namespace) -> int:
    corpus = Path(args.corpus)
    chunks = load_chunks(corpus)
    if not chunks:
        print(f"ОШИБКА: в {corpus} нет markdown-файлов с текстом")
        return 1
    index = BM25(chunks)
    save_index(index, corpus, Path(args.index))
    files = len({chunk.path for chunk in chunks})
    print(f"Индекс собран: {len(chunks)} чанков из {files} файлов → {args.index}")
    print(f"Средняя длина чанка: {index.avgdl:.0f} термов; словарь: {len(index.idf)}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    try:
        index = load_index(Path(args.index), Path(args.corpus))
    except (FileNotFoundError, ValueError) as error:
        print(f"ОШИБКА: {error}. Сначала выполните `index`.")
        return 1
    answer = ask(
        index,
        args.question,
        limit=args.limit,
        citation_limit=args.citations,
        multi_hop=args.multi_hop,
    )
    if args.json:
        print(json.dumps(answer.as_dict(), ensure_ascii=False, indent=2))
    else:
        prefix = "ОТКАЗ" if answer.refused else "ОТВЕТ"
        print(f"{prefix}: {answer.text}")
        for item in answer.citations:
            print(f"  — {item['citation']} (score {item['score']})")
    return 0


def expected_files(case: dict) -> list[str]:
    """Файлы, которые обязаны попасть в цитаты: одиночный или multi-hop."""
    if case.get("expect_files"):
        return list(case["expect_files"])
    if case.get("expect_file"):
        return [case["expect_file"]]
    return []


def expected_sections(case: dict) -> list[str]:
    """Разделы, которые обязаны попасть в цитаты: одиночный или multi-hop."""
    if case.get("expect_sections"):
        return list(case["expect_sections"])
    if case.get("expect_section"):
        return [case["expect_section"]]
    return []


def check_case(case: dict, answer: Answer) -> tuple[bool, list[str]]:
    """Одна точка правды: эвалы, метрики и `check` судят одинаково."""
    reasons: list[str] = []
    if case["type"] == "no_answer":
        if not answer.refused:
            reasons.append("ожидался отказ, получен ответ")
        return not reasons, reasons

    if answer.refused:
        reasons.append("ложный отказ")

    citation_paths = {item["path"] for item in answer.citations}
    citation_sections = [item["section"] for item in answer.citations]
    for path in expected_files(case):
        if path not in citation_paths:
            reasons.append(f"нет файла {path} в цитатах")
    for section in expected_sections(case):
        if not any(section in actual for actual in citation_sections):
            reasons.append(f"нет раздела «{section}» в цитатах")
    contains = case.get("contains") or []
    if contains and not any(item.lower() in answer.text.lower() for item in contains):
        reasons.append(f"в ответе нет {contains}")
    return not reasons, reasons


def run_evals(index: BM25, tasks: dict) -> tuple[list[dict], int]:
    results: list[dict] = []
    passed = 0
    for case in tasks["cases"]:
        answer = ask(
            index,
            case["question"],
            citation_limit=3 if case["type"] == "fact" else 6,
            multi_hop=case["type"] == "multi_hop",
        )
        ok, reasons = check_case(case, answer)
        if ok:
            passed += 1
        results.append({"id": case["id"], "ok": ok, "reasons": reasons, "answer": answer})
    return results, passed


def cmd_eval(args: argparse.Namespace) -> int:
    try:
        index = load_index(Path(args.index), Path(args.corpus))
    except (FileNotFoundError, ValueError) as error:
        print(f"ОШИБКА: {error}. Сначала выполните `index`.")
        return 1
    tasks = json.loads(TASKS.read_text(encoding="utf-8"))
    results, passed = run_evals(index, tasks)
    total = len(results)
    for item in results:
        mark = "OK  " if item["ok"] else "FAIL"
        suffix = "" if item["ok"] else " — " + "; ".join(item["reasons"])
        print(f"{mark} {item['id']}{suffix}")
    print(f"Итог: {passed}/{total} pass; порог {tasks['threshold']}/{total}")
    if args.check and passed < tasks["threshold"]:
        return 1
    return 0


def percentile(values: list[float], share: float) -> float:
    """Ближайший ранг: для маленьких выборок честнее интерполяции."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((share / 100) * (len(ordered) - 1)))
    return ordered[min(max(index, 0), len(ordered) - 1)]


def collect_metrics(index: BM25, tasks: dict) -> dict:
    """Эвалы + задержка + recall@5 + оценка токенов. Внешних вызовов нет."""
    results, passed = run_evals(index, tasks)
    latencies: list[float] = []
    recall_hits = 0
    recall_total = 0
    answer_chars = 0
    refusals = 0
    false_refusals = 0

    for case, result in zip(tasks["cases"], results, strict=True):
        answer: Answer = result["answer"]
        start = time.perf_counter()
        ask(index, case["question"], citation_limit=5)
        latencies.append((time.perf_counter() - start) * 1000)
        answer_chars += len(answer.text)
        if answer.refused:
            refusals += 1
            if case["type"] != "no_answer":
                false_refusals += 1
        if case["type"] == "no_answer":
            continue
        recall_total += 1
        ranked = retrieve(
            index,
            case["question"],
            5,
            multi_hop=case["type"] == "multi_hop",
        )
        retrieved = {chunk.path for _, chunk in ranked}
        if any(path in retrieved for path in expected_files(case)):
            recall_hits += 1

    total = len(results)
    return {
        "cases": total,
        "passed": passed,
        "threshold": tasks["threshold"],
        "pass_rate": round(passed / total, 3) if total else 0.0,
        "refusal_rate": round(refusals / total, 3) if total else 0.0,
        "false_refusal_rate": round(false_refusals / recall_total, 3) if recall_total else 0.0,
        "recall_at_5": round(recall_hits / recall_total, 3) if recall_total else 0.0,
        "latency_ms_p50": round(percentile(latencies, 50), 2),
        "latency_ms_p95": round(percentile(latencies, 95), 2),
        "answer_tokens_avg": round(answer_chars / 4 / total, 1) if total else 0.0,
        "external_cost_usd": 0.0,
        "chunks": len(index.chunks),
        "files": len({chunk.path for chunk in index.chunks}),
    }


def cmd_metrics(args: argparse.Namespace) -> int:
    try:
        index = load_index(Path(args.index), Path(args.corpus))
    except (FileNotFoundError, ValueError) as error:
        print(f"ОШИБКА: {error}. Сначала выполните `index`.")
        return 1
    tasks = json.loads(TASKS.read_text(encoding="utf-8"))
    metrics = collect_metrics(index, tasks)
    if args.json:
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
    else:
        print(f"Эвалы: {metrics['passed']}/{metrics['cases']} pass "
              f"(порог {metrics['threshold']}), pass rate {metrics['pass_rate']:.0%}")
        print(f"Recall@5: {metrics['recall_at_5']:.0%}; "
              f"отказы {metrics['refusal_rate']:.0%}, "
              f"ложные {metrics['false_refusal_rate']:.0%}")
        print(f"Задержка: p50 {metrics['latency_ms_p50']} мс, "
              f"p95 {metrics['latency_ms_p95']} мс")
        print(f"Ответ: ~{metrics['answer_tokens_avg']} токенов; "
              f"внешняя стоимость ${metrics['external_cost_usd']:.2f}")
        print(f"Индекс: {metrics['chunks']} чанков из {metrics['files']} файлов")
    if args.check and (
        metrics["passed"] < metrics["threshold"] or metrics["recall_at_5"] < 0.8
    ):
        return 1
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .service import serve

    try:
        index = load_index(Path(args.index), Path(args.corpus))
    except (FileNotFoundError, ValueError) as error:
        print(f"ОШИБКА: {error}. Сначала выполните `index`.")
        return 1
    return serve(
        index,
        host=args.host,
        port=args.port,
        log_path=Path(args.log) if args.log else QUERY_LOG,
    )


def cmd_check(args: argparse.Namespace) -> int:
    problems: list[str] = []
    corpus = Path(args.corpus)
    chunks = load_chunks(corpus)
    if not chunks:
        problems.append("корпус пуст")
    if any(not chunk.section for chunk in chunks):
        problems.append("есть чанки без раздела")
    try:
        index = load_index(Path(args.index), corpus)
    except (FileNotFoundError, ValueError) as error:
        problems.append(str(error))
        index = None
    tasks = json.loads(TASKS.read_text(encoding="utf-8"))
    results, passed = run_evals(index, tasks) if index else ([], 0)
    if index and passed < tasks["threshold"]:
        problems.append(f"эвалы ниже порога: {passed}/{len(results)}")
    known_failures: list[str] = []
    if index:
        for item in results:
            if item["ok"]:
                continue
            known_failures.append(f"{item['id']}: {'; '.join(item['reasons'])}")
    print(f"Корпус: {len({chunk.path for chunk in chunks})} файлов, {len(chunks)} чанков")
    print(f"Хэш корпуса: {corpus_hash(corpus)[:12]}")
    print(f"Эвалы: {passed}/{len(results)} pass (порог {tasks['threshold']})")
    if known_failures:
        # Провал выше порога — известное ограничение, а не красный гейт:
        # гейт держит порог, а не требование 25/25.
        print("Известные провалы:")
        for failure in known_failures:
            print(f"  ~ {failure}")
    if problems:
        for problem in problems:
            print(f"  ! {problem}")
        print("ПРОВЕРКА НЕ ПРОЙДЕНА")
        return 1
    print("OK: индекс свежий, цитаты и отказы в норме")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragkb", description="RAG-каркас: поиск по разделам с цитатой и отказом"
    )
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="каталог корпуса")
    parser.add_argument("--index", default=str(DEFAULT_INDEX), help="файл индекса")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="собрать индекс из корпуса")

    ask_parser = sub.add_parser("ask", help="задать вопрос")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--limit", type=int, default=5)
    ask_parser.add_argument("--citations", type=int, default=3,
                            help="сколько цитат вернуть (multi-hop — больше)")
    ask_parser.add_argument("--multi-hop", action="store_true",
                            help="разложить вопрос на аспекты и слить выдачу")
    ask_parser.add_argument("--json", action="store_true")

    eval_parser = sub.add_parser("eval", help="прогнать эвалы")
    eval_parser.add_argument("--check", action="store_true", help="exit 1 ниже порога")

    metrics_parser = sub.add_parser("metrics", help="эвалы, recall@5 и задержка")
    metrics_parser.add_argument("--json", action="store_true")
    metrics_parser.add_argument("--check", action="store_true",
                                help="exit 1 ниже порога или recall@5 < 0.8")

    serve_parser = sub.add_parser("serve", help="HTTP-сервис на стандартной библиотеке")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8080)
    serve_parser.add_argument("--log", default=None, help="JSONL-журнал запросов")

    sub.add_parser("check", help="свежесть индекса, цитаты, эвалы")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "index": cmd_index,
        "ask": cmd_ask,
        "eval": cmd_eval,
        "metrics": cmd_metrics,
        "serve": cmd_serve,
        "check": cmd_check,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
