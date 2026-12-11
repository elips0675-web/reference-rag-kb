"""HTTP-сервис reference-проекта на стандартной библиотеке.

Три ручки, которых достаточно для демонстрации и smoke-теста:

- `GET /health` — живость, размер индекса;
- `POST /ask` — `{"question": "…", "limit": 5}` → ответ с цитатами или отказ;
- `GET /` — короткая HTML-страница с формой и описанием API.

Каждый запрос пишется в JSONL-журнал (`logs/queries.jsonl` по умолчанию).
Никаких фреймворков и внешних вызовов: сервис поднимается там, где есть
только Python.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .core import BM25, ask

MAX_BODY = 16 * 1024
DEFAULT_LIMIT = 5
MAX_LIMIT = 20

INDEX_HTML = """<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<title>ragkb — reference RAG</title>
<style>
  body { font: 16px/1.5 system-ui, sans-serif; max-width: 46rem; margin: 3rem auto; padding: 0 1rem; }
  code, pre { background: #f4f4f5; padding: .1rem .3rem; border-radius: .25rem; }
  pre { padding: .75rem; overflow-x: auto; }
  input[type=text] { width: 100%; padding: .5rem; font: inherit; }
  button { padding: .5rem 1rem; font: inherit; margin-top: .5rem; }
  #out { white-space: pre-wrap; margin-top: 1rem; }
</style>
<h1>ragkb</h1>
<p>Экстрактивный RAG без эмбеддингов: BM25 по разделам, ответ с цитатой
<code>файл §раздел</code> или честный отказ.</p>
<form id="f">
  <input type="text" id="q" placeholder="Сколько способов быть зелёным зря?" required>
  <label><input type="checkbox" id="mh"> multi-hop</label>
  <button>Спросить</button>
</form>
<div id="out"></div>
<h2>API</h2>
<pre>GET  /health
POST /ask   {"question": "…", "limit": 5, "multi_hop": false}
GET  /</pre>
<script>
const f = document.getElementById('f'), out = document.getElementById('out');
f.addEventListener('submit', async (event) => {
  event.preventDefault();
  out.textContent = '…';
  const response = await fetch('/ask', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      question: document.getElementById('q').value,
      multi_hop: document.getElementById('mh').checked,
    }),
  });
  const data = await response.json();
  out.textContent = data.answer + '\\n\\n' +
    (data.citations || []).map((c) => '— ' + c.citation + ' (score ' + c.score + ')').join('\\n');
});
</script>
"""


class QueryLog:
    """JSONL-журнал запросов: дописывание под замком, без ротации."""

    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        if self.path is None:
            return
        line = json.dumps(record, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _json_bytes(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def make_handler(index: BM25, log: QueryLog) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "ragkb/0.3"

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict) -> None:
            self._send(status, _json_bytes(payload), "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802 — имя задаёт http.server
            path = urlparse(self.path).path
            if path == "/health":
                self._json(
                    200,
                    {
                        "status": "ok",
                        "chunks": len(index.chunks),
                        "files": len({chunk.path for chunk in index.chunks}),
                    },
                )
                return
            if path in ("/", "/index.html"):
                self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802 — имя задаёт http.server
            if urlparse(self.path).path != "/ask":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0:
                self._json(400, {"error": "пустое тело запроса: нужен JSON"})
                return
            if length > MAX_BODY:
                self._json(413, {"error": f"тело больше {MAX_BODY} байт"})
                return
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                self._json(400, {"error": "тело не JSON"})
                return
            if not isinstance(payload, dict):
                self._json(400, {"error": "ожидался JSON-объект"})
                return
            question = str(payload.get("question") or "").strip()
            if not question:
                self._json(400, {"error": "поле question обязательно"})
                return
            try:
                limit = int(payload.get("limit", DEFAULT_LIMIT))
            except (TypeError, ValueError):
                self._json(400, {"error": "limit должен быть числом"})
                return
            limit = max(1, min(limit, MAX_LIMIT))
            multi_hop_raw = payload.get("multi_hop", False)
            if not isinstance(multi_hop_raw, bool):
                self._json(400, {"error": "multi_hop должен быть true или false"})
                return
            multi_hop = multi_hop_raw

            started = time.perf_counter()
            answer = ask(
                index,
                question,
                limit=limit,
                citation_limit=limit,
                multi_hop=multi_hop,
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            log.write(
                {
                    "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                    "question": question,
                    "limit": limit,
                    "multi_hop": multi_hop,
                    "refused": answer.refused,
                    "citations": len(answer.citations),
                    "answer_tokens": round(len(answer.text) / 4, 1),
                    "cost_usd": 0.0,
                    "latency_ms": elapsed_ms,
                }
            )
            self._json(200, answer.as_dict())

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            # Штатный журнал http.server шумит в stderr; у нас свой JSONL.
            return

    return Handler


def serve(
    index: BM25,
    host: str = "127.0.0.1",
    port: int = 8080,
    log_path: Path | None = None,
) -> int:
    """Блокирующий запуск; Ctrl+C останавливает сервер и возвращает 0."""
    log = QueryLog(log_path)
    server = ThreadingHTTPServer((host, port), make_handler(index, log))
    print(f"ragkb слушает http://{host}:{port} (журнал: {log_path or 'выключен'})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nостановлено")
    finally:
        server.server_close()
    return 0
