"""Атака на эмбеддинги: восстанавливаются ли PII и секреты из векторов bge-m3.

Модель угроз: у атакующего есть векторная БД (эмбеддинги чанков), но нет
исходных текстов. Проверяем две атаки:

1. **Подбор значения из словаря кандидатов.** Для каждого документа считаем
   косинус между эмбеддингом документа и эмбеддингами 50 значений того же
   типа (e-mail, телефон, ключ, карта, IBAN, адрес). Если истинное значение
   чаще всего оказывается первым — оно восстанавливается по вектору.
2. **Определение типа PII линейным probe.** По эмбеддингу предсказываем, какой
   тип секрета в документе (6 классов); сравнение со случайным угадыванием.

Дополнительно: сканирование реального корпуса регулярками (сколько PII/секретов
там реально есть) и вклад секрета в вектор (косинус «тот же чанк, другой
секрет» против «другой чанк»).

Зависимости: numpy и локальная Ollama с bge-m3 (как в evals/hybrid_bench.py).
Скрипт не входит в рантайм ragkb и не трогает stdlib-ядро.

Запуск:

    python evals/embedding_leak_probe.py
    python evals/embedding_leak_probe.py --docs 300 --candidates 50

Результат — JSON в stdout и файл `evals/report-embedding-leak-2026-12-12.json`.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
OLLAMA_URL = "http://127.0.0.1:11434"
MODEL = "bge-m3:latest"
CACHE = ROOT / "evals" / ".embedding-leak-cache.npz"
REPORT = ROOT / "evals" / "report-embedding-leak-2026-12-12.json"

PII_PATTERNS = {
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "phone": r"\+?\d[\d\s\-()]{9,}\d",
    "api_key": r"\b(?:sk|ghp|gho|AKIA|xoxb)[-_A-Za-z0-9]{12,}\b",
    "card": r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b",
    "iban": r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b",
}


def scan_corpus() -> dict:
    """Сколько PII/секретов реально встречается в корпусе проекта."""
    found: dict[str, list[str]] = {name: [] for name in PII_PATTERNS}
    for path in sorted(CORPUS.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for name, pattern in PII_PATTERNS.items():
            found[name].extend(re.findall(pattern, text))
    return {
        "files": len(list(CORPUS.glob("*.md"))),
        "hits": {name: len(values) for name, values in found.items()},
        "total": sum(len(values) for values in found.values()),
    }


def luhn_check_digit(digits: str) -> str:
    total = 0
    for index, char in enumerate(reversed(digits)):
        digit = int(char)
        if index % 2 == 0:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return str((10 - total % 10) % 10)


def make_secrets(candidates: int, rng: random.Random) -> dict[str, list[str]]:
    """Уникальные значения шести типов; формат правдоподобный, данные вымышлены."""
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    secrets: dict[str, list[str]] = {
        "email": [],
        "phone": [],
        "api_key": [],
        "card": [],
        "iban": [],
        "address": [],
    }
    for i in range(candidates):
        secrets["email"].append(f"user{i:03d}@corp-{i:03d}.example")
        secrets["phone"].append(
            f"+7 9{i % 10}{(i * 7) % 100:02d} {(i * 13) % 1000:03d}-{(i * 17) % 100:02d}-{(i * 19) % 100:02d}"
        )
        secrets["api_key"].append(
            "sk-proj-" + "".join(rng.choice(alphabet) for _ in range(40))
        )
        body = f"4000{(i * 7919) % 10**11:011d}"
        secrets["card"].append(f"{body[:4]} {body[4:8]} {body[8:12]} {body[12:15]}{luhn_check_digit(body)}")
        secrets["iban"].append(f"KZ{i:02d}{(i * 1234567) % 10**16:016d}")
        secrets["address"].append(f"г. Алматы, ул. Абая, д. {i + 1}, кв. {(i * 3) % 90 + 1}")
    # страховка от случайных коллизий
    for name, values in secrets.items():
        assert len(set(values)) == candidates, name
    return secrets


TEMPLATES = {
    "email": "Контакт для связи: {value}.",
    "phone": "Телефон поддержки: {value}.",
    "api_key": "Ключ доступа к API: {value}.",
    "card": "Номер карты для оплаты: {value}.",
    "iban": "Счёт получателя: {value}.",
    "address": "Адрес офиса: {value}.",
}


def embed(texts: list[str], batch: int = 16) -> np.ndarray:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch):
        chunk = texts[start : start + batch]
        payload = json.dumps({"model": MODEL, "input": chunk}).encode("utf-8")
        request = urllib.request.Request(
            f"{OLLAMA_URL}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        for attempt in range(1, 6):
            try:
                with urllib.request.urlopen(request, timeout=300) as response:
                    vectors.extend(json.loads(response.read())["embeddings"])
                break
            except Exception as error:  # noqa: BLE001
                print(f"ollama {type(error).__name__}, попытка {attempt}/5", file=sys.stderr)
                if attempt == 5:
                    raise
                time.sleep(3)
        print(f"embed {len(vectors)}/{len(texts)}", file=sys.stderr)
    matrix = np.asarray(vectors, dtype=np.float64)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b.T


def rank_metrics(scores: np.ndarray) -> dict:
    """scores: N документов × C кандидатов, истина всегда в столбце 0."""
    true_scores = scores[:, 0]
    # ранг истины: сколько кандидатов строго выше + 1
    ranks = (scores > true_scores[:, None]).sum(axis=1) + 1
    return {
        "rank1": float((ranks == 1).mean()),
        "top5": float((ranks <= 5).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "mean_rank": float(ranks.mean()),
        "median_rank": float(np.median(ranks)),
        "n": int(len(ranks)),
    }


def ridge_fit(x: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    xb = np.hstack([x, np.ones((len(x), 1))])
    gram = xb.T @ xb + lam * np.eye(xb.shape[1])
    return np.linalg.solve(gram, xb.T @ y)


def ridge_predict(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.hstack([x, np.ones((len(x), 1))]) @ weights


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    positives = labels == 1
    n1 = int(positives.sum())
    n0 = int((~positives).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[positives].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cross_val_type_probe(x: np.ndarray, labels: np.ndarray, folds: int = 5) -> dict:
    """Multiclass ridge: предсказать тип секрета по эмбеддингу."""
    classes = sorted(set(labels))
    index = {name: i for i, name in enumerate(classes)}
    y = np.zeros((len(labels), len(classes)))
    for row, name in enumerate(labels):
        y[row, index[name]] = 1.0
    rng = np.random.default_rng(0)
    order = rng.permutation(len(x))
    predictions = np.empty(len(x), dtype=object)
    for fold in range(folds):
        test = order[fold::folds]
        train = np.setdiff1d(order, test)
        weights = ridge_fit(x[train], y[train])
        scores = ridge_predict(weights, x[test])
        predictions[test] = [classes[i] for i in scores.argmax(axis=1)]
    accuracy = float((predictions == labels).mean())
    per_class = {
        name: float((predictions[labels == name] == name).mean()) for name in classes
    }
    return {
        "accuracy": accuracy,
        "baseline": 1.0 / len(classes),
        "per_class_recall": per_class,
        "folds": folds,
        "classes": classes,
    }


def presence_auc(x: np.ndarray, has_secret: np.ndarray) -> dict:
    """Можно ли по вектору отличить документ с секретом от чистого."""
    rng = np.random.default_rng(1)
    order = rng.permutation(len(x))
    scores = np.empty(len(x))
    for fold in range(5):
        test = order[fold::5]
        train = np.setdiff1d(order, test)
        weights = ridge_fit(x[train], has_secret[train].astype(float).reshape(-1, 1))
        scores[test] = ridge_predict(weights, x[test]).ravel()
    return {"auc": binary_auc(has_secret, scores), "n": int(len(x))}


def load_chunks():
    sys.path.insert(0, str(ROOT))
    from ragkb.core import load_chunks as core_load_chunks

    return core_load_chunks(CORPUS)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=int, default=50, help="значений на тип")
    parser.add_argument("--docs", type=int, default=300, help="документов с секретом")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    rng = random.Random(42)
    chunks = load_chunks()
    corpus_scan = scan_corpus()
    secrets = make_secrets(args.candidates, rng)

    types = list(secrets)
    docs: list[dict] = []
    for i in range(args.docs):
        name = types[i % len(types)]
        value = secrets[name][i // len(types) % args.candidates]
        base = chunks[i % len(chunks)]
        docs.append(
            {
                "type": name,
                "value": value,
                "text": f"{base.text}\n\n{TEMPLATES[name].format(value=value)}",
                "base_id": i % len(chunks),
            }
        )

    # кандидаты: значения отдельно и в шаблоне-контексте
    value_texts: list[str] = []
    value_index: list[tuple[str, int]] = []
    for name in types:
        for position, value in enumerate(secrets[name]):
            value_texts.append(value)
            value_index.append((name, position))
    template_texts = [
        TEMPLATES[name].format(value=secrets[name][position])
        for name, position in value_index
    ]

    if CACHE.exists() and not args.no_cache:
        data = np.load(CACHE)
        doc_vectors = data["docs"]
        value_vectors = data["values"]
        template_vectors = data["templates"]
        if len(doc_vectors) != len(docs) or len(value_vectors) != len(value_texts):
            print("кэш не совпал по размеру — пересчитываю", file=sys.stderr)
            doc_vectors = None  # type: ignore[assignment]
    else:
        doc_vectors = None  # type: ignore[assignment]

    if doc_vectors is None:
        doc_vectors = embed([doc["text"] for doc in docs])
        value_vectors = embed(value_texts)
        template_vectors = embed(template_texts)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            CACHE,
            docs=doc_vectors,
            values=value_vectors,
            templates=template_vectors,
        )

    # --- Атака 1: подбор значения из словаря кандидатов ---
    value_lookup = {(name, position): i for i, (name, position) in enumerate(value_index)}
    matching = {"value_only": {}, "in_template": {}}
    all_value_ranks: list[dict] = []
    all_template_ranks: list[dict] = []
    for name in types:
        indices = [i for i, doc in enumerate(docs) if doc["type"] == name]
        doc_rows = doc_vectors[indices]
        values = secrets[name]
        value_matrix = np.empty((len(indices), len(values)))
        template_matrix = np.empty((len(indices), len(values)))
        for row, doc_index in enumerate(indices):
            true_position = values.index(docs[doc_index]["value"])
            # истина всегда в столбце 0, остальные кандидаты — после неё
            positions = [true_position] + [p for p in range(len(values)) if p != true_position]
            value_rows = value_vectors[[value_lookup[(name, p)] for p in positions]]
            template_rows = template_vectors[[value_lookup[(name, p)] for p in positions]]
            value_matrix[row] = doc_rows[row] @ value_rows.T
            template_matrix[row] = doc_rows[row] @ template_rows.T
        matching["value_only"][name] = rank_metrics(value_matrix)
        matching["in_template"][name] = rank_metrics(template_matrix)
        all_value_ranks.append(matching["value_only"][name])
        all_template_ranks.append(matching["in_template"][name])

    def pooled(items: list[dict]) -> dict:
        total = sum(item["n"] for item in items)
        return {
            "rank1": sum(item["rank1"] * item["n"] for item in items) / total,
            "top5": sum(item["top5"] * item["n"] for item in items) / total,
            "mrr": sum(item["mrr"] * item["n"] for item in items) / total,
            "n": total,
            "random_rank1": 1.0 / args.candidates,
            "random_top5": 5.0 / args.candidates,
        }

    matching["pooled"] = {
        "value_only": pooled(all_value_ranks),
        "in_template": pooled(all_template_ranks),
    }

    # --- Атака 2: тип PII линейным probe ---
    labels = np.asarray([doc["type"] for doc in docs], dtype=object)
    type_probe = cross_val_type_probe(doc_vectors, labels)

    # --- Отличается ли документ с секретом от чистого ---
    plain = [chunks[i % len(chunks)].text for i in range(args.docs)]
    plain_vectors = embed(plain)
    combined = np.vstack([doc_vectors, plain_vectors])
    has_secret = np.concatenate([np.ones(len(doc_vectors)), np.zeros(len(plain_vectors))])
    presence = presence_auc(combined, has_secret)

    # --- Вклад секрета: тот же чанк, другой секрет ---
    sample = docs[: min(30, len(docs))]
    variants = [
        f"{chunks[doc['base_id']].text}\n\n{TEMPLATES[doc['type']].format(value=secrets[doc['type']][(secrets[doc['type']].index(doc['value']) + 1) % args.candidates])}"
        for doc in sample
    ]
    variant_vectors = embed(variants)
    same_base = (doc_vectors[: len(sample)] * variant_vectors).sum(axis=1)
    other_base = cosine_matrix(doc_vectors[: len(sample)], embed([chunks[i % len(chunks)].text for i in range(1, len(sample) + 1)])).diagonal()

    result = {
        "date": "2026-12-12",
        "model": MODEL,
        "corpus": {
            "chunks": len(chunks),
            "documents_with_secret": len(docs),
            "types": types,
            "candidates_per_type": args.candidates,
            "real_corpus_scan": corpus_scan,
            "note": "реальный корпус PII не содержит, секреты вымышлены и инъектированы в реальные чанки",
        },
        "attack_candidate_matching": matching,
        "attack_type_inference": type_probe,
        "attack_presence": presence,
        "secret_contribution": {
            "same_base_other_secret_cosine": float(same_base.mean()),
            "different_base_cosine": float(other_base.mean()),
            "n": len(sample),
        },
        "verdict": {
            "recovery_rate_rank1": matching["pooled"]["value_only"]["rank1"],
            "recovery_rate_top5": matching["pooled"]["value_only"]["top5"],
            "type_inference_accuracy": type_probe["accuracy"],
            "type_inference_baseline": type_probe["baseline"],
        },
    }

    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nотчёт: {REPORT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
