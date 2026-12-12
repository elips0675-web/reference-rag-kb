# Локальный стек ragkb

Один запуск поднимает сервис, векторное хранилище, очередь и воркер:

```
клиент → api (FastAPI, :8090) ─┬─ BM25 по corpus/ (stdlib-ядро ragkb)
                               ├─ pgvector (PostgreSQL 16, :5433) — dense top-30
                               └─ Redis (:6380) — очередь заданий и лог запросов

Ollama на хосте (:11434) ← api и worker считают эмбеддинги bge-m3
worker ← очередь ragkb:jobs ← задание ingest: чанки → векторы → pgvector
```

Слияние BM25 и dense — RRF (k=60), как в замере `evals/hybrid_bench.py`.
Если Ollama недоступна или таблица эмбеддингов пуста, поиск работает только
на BM25, а `/health` показывает `mode: bm25`.

## Требования

- Docker Desktop с WSL2 (проверено на 29.10.1, ядро 6.18).
- Ollama на хосте с моделью `bge-m3:latest`:

  ```bash
  ollama pull bge-m3
  ollama serve
  ```

  Другой адрес задаётся переменной `OLLAMA_URL`, другая модель — `EMBED_MODEL`.

## Запуск

```bash
docker compose -f stack/docker-compose.yml up -d --build
```

Первый запуск: собирается образ (fastapi, uvicorn, psycopg, redis), тянутся
образы `pgvector/pgvector:pg16` и `redis:7-alpine`, api создаёт схему и, если
таблица пуста, ставит задание `ingest`. Воркер считает эмбеддинги 74 чанков
батчами по 16 и пишет их в pgvector — на RTX 3060 это около минуты.

## Проверка

```bash
curl -s http://127.0.0.1:8090/health
curl -s -X POST http://127.0.0.1:8090/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Зачем нужен rerank после поиска?","limit":3}'
```

Ожидаемый `/health`:

```json
{
  "service": "ragkb-stack",
  "components": {
    "postgres": "ok (74 chunks)",
    "redis": "ok",
    "ollama": "ok (bge-m3:latest)"
  },
  "mode": "hybrid",
  "status": "ok"
}
```

`/ask` возвращает `mode` (`hybrid` или `bm25`), `latency_ms` и до `limit`
фрагментов с путём и разделом — это цитаты вида `файл §раздел`.

Статус индексации виден в Redis:

```bash
docker compose -f stack/docker-compose.yml exec redis redis-cli get ragkb:ingest:status
```

## Порты и данные

| Сервис | Порт на хосте | Данные |
|---|---:|---|
| api | 8090 | лог запросов в таблице `queries` |
| postgres | 5433 | том `pgdata` |
| redis | 6380 | без персистентности (`--save ""`) |

Порты выбраны смещёнными от стандартных, чтобы не конфликтовать с локальными
PostgreSQL и Redis, если они уже запущены.

## Остановка

```bash
docker compose -f stack/docker-compose.yml down          # контейнеры
docker compose -f stack/docker-compose.yml down -v       # вместе с томом pgdata
```

## Границы

- Генерации ответа нет: стек проверяет поиск и инфраструктуру. LLM-шаг
  подключается отдельно, чтобы `/health` не зависел от модели на 7–14B.
- Ollama не в compose: на этой машине Docker ограничен 8,3 ГБ, а вторая копия
  модели вытеснит всё остальное. Хостовая Ollama доступна как
  `host.docker.internal:11434`.
- Один корпус и один индекс: мультитенантность, права и обновление корпуса
  без пересборки — вне этой задачи.
