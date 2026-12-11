"""Демо за две минуты: один прогон без ручных шагов.

Запуск из корня проекта:

    python tools/demo.py

Скрипт последовательно собирает индекс, прогоняет гейт, показывает ответ с
цитатой, честный отказ, multi-hop ответ и метрики. Это тот же сценарий, что
в `docs/demo.md`, но воспроизводимый одной командой. Видеозаписи нет:
демонстрация идёт в терминале.

Код возврата: 0 — все шаги отработали, 1 — хотя бы один шаг упал.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STEPS: list[tuple[str, list[str]]] = [
    ("1. Сборка индекса", ["-m", "ragkb", "index"]),
    ("2. Гейт: индекс и эвалы", ["-m", "ragkb", "check"]),
    (
        "3. Ответ с цитатой",
        ["-m", "ragkb", "ask", "Зачем нужен rerank после поиска?"],
    ),
    (
        "4. Честный отказ",
        ["-m", "ragkb", "ask", "Какая ставка НДС в Казахстане в 2026 году?"],
    ),
    (
        "5. Multi-hop: два аспекта",
        [
            "-m",
            "ragkb",
            "ask",
            "Как приватность и стоимость связаны в RAG?",
            "--multi-hop",
        ],
    ),
    ("6. Метрики", ["-m", "ragkb", "metrics"]),
]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    failed = 0

    for title, args in STEPS:
        print(f"\n=== {title} ===", flush=True)
        result = subprocess.run(
            [sys.executable, *args],
            cwd=ROOT,
            env=env,
            text=True,
            encoding="utf-8",
        )
        if result.returncode:
            failed += 1
            print(f"[шаг упал: exit {result.returncode}]", flush=True)

    passed = len(STEPS) - failed
    print(
        f"\nДемо завершено: {passed}/{len(STEPS)} шагов, exit {0 if not failed else 1}",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
