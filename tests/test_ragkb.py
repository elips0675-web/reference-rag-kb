"""Тесты reference-проекта: только стандартная библиотека (`unittest`).

Запуск: `python -m unittest discover -s tests -v`.
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragkb.cli import (  # noqa: E402
    TASKS,
    check_case,
    collect_metrics,
    expected_files,
    expected_sections,
    percentile,
    run_evals,
)
from ragkb.core import (  # noqa: E402
    BM25,
    Answer,
    ask,
    load_chunks,
    load_index,
    normalize,
    retrieve,
    save_index,
    split_aspects,
    split_sections,
    tokenize,
)
from ragkb.service import QueryLog, make_handler  # noqa: E402


class TokenizeTest(unittest.TestCase):
    def test_stopwords_removed_and_case_folded(self) -> None:
        tokens = tokenize("И гейт, и проверка — это не одно и то же")
        self.assertIn("гейт", tokens)
        self.assertIn("провер", tokens)
        self.assertNotIn("и", tokens)
        self.assertNotIn("это", tokens)

    def test_same_stem_for_different_endings(self) -> None:
        self.assertEqual(normalize("гейты"), normalize("гейтов"))
        self.assertEqual(normalize("устаревшим"), normalize("устаревшее"))

    def test_digits_are_kept_as_tokens(self) -> None:
        self.assertIn("2026", tokenize("план на 2026 год"))


class SplitSectionsTest(unittest.TestCase):
    def test_heading_only_section_is_kept(self) -> None:
        text = "## 1. Вступление\nтекст\n## 2. Четыре способа\n### 2.1. Первый\nтело\n"
        sections = split_sections(text)
        names = [name for name, _ in sections]
        self.assertIn("2. Четыре способа", names)
        body = dict(sections)["2. Четыре способа"]
        self.assertEqual(body, "")

    def test_frontmatter_is_stripped(self) -> None:
        text = "---\nstatus: тест\n---\n# Заголовок\nтело\n"
        sections = split_sections(text)
        self.assertEqual(sections[0][0], "Заголовок")


class ChunkingTest(unittest.TestCase):
    def test_load_chunks_reads_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.md"
            path.write_text(
                "# Документ\n\n## 1. Раздел\n\nГейт проверяет схему и контракт.\n",
                encoding="utf-8",
            )
            chunks = load_chunks(Path(tmp))
            self.assertEqual([chunk.section for chunk in chunks], ["Документ", "1. Раздел"])
            chunk = chunks[1]
            self.assertEqual(chunk.section, "1. Раздел")
            self.assertIn("провер", chunk.tokens)

    def test_empty_directory_gives_no_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_chunks(Path(tmp)), [])

    def test_navigation_section_is_skipped(self) -> None:
        # «Связи» — список ссылок, а не ответ: в индекс он не идёт (ADR-004).
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "doc.md").write_text(
                "# Документ\n\n## 1. Раздел\n\nтело\n\n## Связи\n\n- [другой](x.md)\n",
                encoding="utf-8",
            )
            sections = [chunk.section for chunk in load_chunks(Path(tmp))]
            self.assertEqual(sections, ["Документ", "1. Раздел"])


class BM25Test(unittest.TestCase):
    def _index(self) -> BM25:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.md").write_text(
                "# A\n\n## Редкий\n\nказахстан ндс ставка гейт\n", encoding="utf-8"
            )
            (Path(tmp) / "b.md").write_text(
                "# B\n\n## Частый\n\nгейт проверка файл\n", encoding="utf-8"
            )
            return BM25(load_chunks(Path(tmp)))

    def test_rare_term_has_higher_idf(self) -> None:
        index = self._index()
        self.assertGreater(index.idf["казахс"], index.idf["гейт"])

    def test_top_returns_relevant_chunk(self) -> None:
        index = self._index()
        ranked = index.top(tokenize("гейт проверка"), limit=1)
        self.assertEqual(ranked[0][1].section, "Частый")

    def test_empty_index_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BM25([])


class MultiHopTest(unittest.TestCase):
    """Разложение вопроса на аспекты и слияние выдачи (ADR-004)."""

    def _index(self) -> BM25:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "privacy.md").write_text(
                "# Заметка\n\n## 9. Права и приватность\n\n"
                "Данные не уходят к провайдеру при локальном запуске.\n",
                encoding="utf-8",
            )
            (Path(tmp) / "cost.md").write_text(
                "# Заметка\n\n## 10. Стоимость и задержка\n\n"
                "Эмбеддинг корпуса — разовая и повторная стоимость.\n",
                encoding="utf-8",
            )
            return BM25(load_chunks(Path(tmp)))

    def test_split_aspects_returns_two_parts(self) -> None:
        aspects = split_aspects("Как приватность и стоимость связаны в RAG?")
        self.assertEqual(len(aspects), 2)
        self.assertIn("приватность", aspects[0])
        self.assertIn("стоимость", aspects[1])

    def test_split_aspects_ignores_stopwords_only(self) -> None:
        self.assertEqual(split_aspects("и в на"), [])

    def test_title_boost_moves_section_up(self) -> None:
        index = self._index()
        query = tokenize("приватность")
        plain = index.top(query, limit=2, title_boost=0.0)
        boosted = index.top(query, limit=2, title_boost=3.0)
        self.assertEqual(plain[0][1].section, "9. Права и приватность")
        self.assertGreater(boosted[0][0], plain[0][0])

    def test_retrieve_multi_hop_returns_both_documents(self) -> None:
        index = self._index()
        ranked = retrieve(
            index, "Как приватность и стоимость связаны?", limit=2, multi_hop=True
        )
        paths = {chunk.path for _, chunk in ranked}
        self.assertEqual(paths, {"privacy.md", "cost.md"})

    def test_ask_multi_hop_cites_both_sections(self) -> None:
        index = self._index()
        answer = ask(
            index,
            "Как приватность и стоимость связаны?",
            citation_limit=2,
            multi_hop=True,
            min_score=0.1,
        )
        self.assertFalse(answer.refused)
        sections = {citation["section"] for citation in answer.citations}
        self.assertEqual(sections, {"9. Права и приватность", "10. Стоимость и задержка"})


class IndexFreshnessTest(unittest.TestCase):
    def test_changed_corpus_marks_index_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            document = root / "doc.md"
            document.write_text(
                "# Документ\n\n## 1. Гейты\n\nГейт проверяет контракт схемы.\n",
                encoding="utf-8",
            )
            save_index(BM25(load_chunks(root)), root, root / "index.json")
            load_index(root / "index.json", root)  # свежий — не падает
            document.write_text(
                "# Документ\n\n## 1. Гейты\n\nГейт проверяет контракт схемы и файла.\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_index(root / "index.json", root)


class RefusalTest(unittest.TestCase):
    def _index(self) -> BM25:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "doc.md").write_text(
                "# Документ\n\n## 1. Гейты\n\nГейт проверяет контракт схемы.\n",
                encoding="utf-8",
            )
            return BM25(load_chunks(Path(tmp)))

    def test_unknown_external_fact_is_refused(self) -> None:
        answer = ask(self._index(), "Какая ставка НДС в Казахстане в 2026 году?")
        self.assertTrue(answer.refused)
        self.assertEqual(answer.citations, [])

    def test_empty_question_is_refused(self) -> None:
        answer = ask(self._index(), "и в на")
        self.assertTrue(answer.refused)

    def test_known_question_is_answered_with_citation(self) -> None:
        # min_score снижен: в синтетическом корпусе из одного документа idf
        # маленький, и классический порог 2.5 недостижим по построению.
        answer = ask(self._index(), "Что проверяет гейт?", min_score=0.1)
        self.assertFalse(answer.refused)
        self.assertTrue(answer.citations)
        self.assertIn("§", answer.citations[0]["citation"])
        self.assertIn("[", answer.text)

    def test_citation_limit_controls_depth(self) -> None:
        answer = ask(self._index(), "Что проверяет гейт?", min_score=0.1, citation_limit=1)
        self.assertLessEqual(len(answer.citations), 1)


class CheckCaseTest(unittest.TestCase):
    """Одна точка правды: эвалы и метрики судят одинаково."""

    def _answer(self, *citations: tuple[str, str]) -> Answer:
        return Answer(
            False,
            "ответ [a.md §1.]",
            [
                {
                    "path": path,
                    "section": section,
                    "score": 1.0,
                    "citation": f"{path} §{section}",
                }
                for path, section in citations
            ],
        )

    def test_single_hop_needs_file_and_section(self) -> None:
        case = {
            "id": "F",
            "type": "fact",
            "question": "q",
            "expect_file": "a.md",
            "expect_section": "1.",
            "contains": ["ответ"],
        }
        ok, reasons = check_case(case, self._answer(("a.md", "1. Раздел")))
        self.assertTrue(ok, reasons)

    def test_multi_hop_requires_both_files(self) -> None:
        case = {
            "id": "MH",
            "type": "multi_hop",
            "question": "q",
            "expect_files": ["a.md", "b.md"],
            "expect_sections": ["1.", "2"],
            "contains": ["ответ"],
        }
        ok, reasons = check_case(case, self._answer(("a.md", "1. Раздел")))
        self.assertFalse(ok)
        self.assertTrue(any("b.md" in reason for reason in reasons))
        ok, reasons = check_case(
            case, self._answer(("a.md", "1. Раздел"), ("b.md", "2. Другой"))
        )
        self.assertTrue(ok, reasons)

    def test_no_answer_needs_refusal(self) -> None:
        case = {"id": "N", "type": "no_answer", "question": "q"}
        refused = Answer(True, "Не нашёл ответа в базе.", [])
        self.assertTrue(check_case(case, refused)[0])
        ok, reasons = check_case(case, self._answer(("a.md", "1. Раздел")))
        self.assertFalse(ok)
        self.assertIn("ожидался отказ", reasons[0])

    def test_helpers_normalize_single_and_multi_hop(self) -> None:
        self.assertEqual(expected_files({"expect_file": "a.md"}), ["a.md"])
        self.assertEqual(expected_files({"expect_files": ["a.md", "b.md"]}), ["a.md", "b.md"])
        self.assertEqual(expected_sections({"expect_section": "1."}), ["1."])
        self.assertEqual(expected_sections({"expect_sections": ["1.", "2"]}), ["1.", "2"])


class MetricsTest(unittest.TestCase):
    def test_percentile_bounds(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(percentile(values, 0), 1.0)
        self.assertEqual(percentile(values, 100), 4.0)
        self.assertEqual(percentile([], 95), 0.0)

    def test_metrics_on_real_index(self) -> None:
        index = load_index(ROOT / "index.json", ROOT / "corpus")
        tasks = json.loads(TASKS.read_text(encoding="utf-8"))
        metrics = collect_metrics(index, tasks)
        self.assertEqual(metrics["cases"], len(tasks["cases"]))
        self.assertGreaterEqual(metrics["passed"], tasks["threshold"])
        self.assertGreaterEqual(metrics["recall_at_5"], 0.8)
        self.assertGreaterEqual(metrics["latency_ms_p95"], metrics["latency_ms_p50"])
        self.assertEqual(metrics["external_cost_usd"], 0.0)
        self.assertEqual(metrics["files"], 4)


class ServiceTest(unittest.TestCase):
    """Смоук HTTP-сервиса: /health, /ask, / и журнал запросов."""

    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "doc.md").write_text(
                "# Документ\n\n## 1. Гейты\n\nГейт проверяет контракт схемы и файла.\n",
                encoding="utf-8",
            )
            cls.index = BM25(load_chunks(Path(tmp)))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.log_path = Path(cls.tmp.name) / "queries.jsonl"
        cls.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(cls.index, QueryLog(cls.log_path))
        )
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.tmp.cleanup()

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def _json(self, path: str, payload: dict | None = None) -> tuple[int, dict]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self._url(path),
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if payload is not None else "GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            try:
                return error.code, json.loads(error.read())
            finally:
                error.close()

    def test_health_reports_index(self) -> None:
        status, payload = self._json("/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertGreaterEqual(payload["chunks"], 1)

    def test_index_page_is_html(self) -> None:
        with urllib.request.urlopen(self._url("/"), timeout=5) as response:
            self.assertEqual(response.status, 200)
            self.assertIn("text/html", response.headers["Content-Type"])
            self.assertIn("ragkb", response.read().decode("utf-8"))

    def test_ask_returns_answer_shape_and_logs(self) -> None:
        status, payload = self._json("/ask", {"question": "Что проверяет гейт?"})
        self.assertEqual(status, 200)
        self.assertIn("refused", payload)
        self.assertIn("answer", payload)
        self.assertIsInstance(payload["citations"], list)
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[-1])
        self.assertEqual(record["question"], "Что проверяет гейт?")
        self.assertIn("latency_ms", record)
        self.assertIn("answer_tokens", record)
        self.assertIn("multi_hop", record)
        self.assertFalse(record["multi_hop"])
        self.assertEqual(record["cost_usd"], 0.0)

    def test_multi_hop_flag_is_logged(self) -> None:
        status, payload = self._json(
            "/ask", {"question": "Что проверяет гейт?", "multi_hop": True}
        )
        self.assertEqual(status, 200)
        self.assertIn("refused", payload)
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[-1])
        self.assertTrue(record["multi_hop"])

    def test_multi_hop_rejects_non_boolean(self) -> None:
        status, payload = self._json(
            "/ask", {"question": "Что проверяет гейт?", "multi_hop": "yes"}
        )
        self.assertEqual(status, 400)
        self.assertIn("multi_hop", payload["error"])

    def test_empty_question_is_400(self) -> None:
        status, payload = self._json("/ask", {"question": "  "})
        self.assertEqual(status, 400)
        self.assertIn("error", payload)

    def test_unknown_route_is_404(self) -> None:
        status, payload = self._json("/nope")
        self.assertEqual(status, 404)


class EvalThresholdTest(unittest.TestCase):
    """Интеграционный тест: индекс собран, порог эвалов достигнут."""

    def test_evals_meet_threshold(self) -> None:
        index = load_index(ROOT / "index.json", ROOT / "corpus")
        tasks = json.loads(TASKS.read_text(encoding="utf-8"))
        results, passed = run_evals(index, tasks)
        self.assertGreaterEqual(
            passed,
            tasks["threshold"],
            msg=f"провалы: {[item['id'] for item in results if not item['ok']]}",
        )


if __name__ == "__main__":
    unittest.main()
