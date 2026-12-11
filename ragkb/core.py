"""Ядро reference-проекта: чанки по заголовкам, BM25, ответ с цитатой и отказом.

Зависимостей нет — только стандартная библиотека. Это учебный каркас сценария
«вопрос → поиск чанков → ответ с цитатой `файл §раздел` → отказ, если ответа
нет».
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

WORD_RE = re.compile(r"[0-9a-zA-Zа-яА-ЯёЁ]+")

STOPWORDS = {
    "а", "без", "более", "бы", "был", "была", "были", "быть", "в", "вам",
    "вас", "весь", "во", "вот", "все", "всего", "вы", "где", "да", "даже",
    "для", "до", "его", "ее", "ей", "если", "есть", "еще", "же", "за", "здесь",
    "и", "из", "или", "им", "их", "к", "как", "какая", "какие", "какой", "когда",
    "кто", "ли", "мне", "может", "мы", "на", "над", "надо", "наш", "не", "него",
    "нее", "нет", "ни", "них", "но", "ну", "о", "об", "однако", "он", "она",
    "они", "оно", "от", "по", "под", "при", "с", "сам", "свою", "себе", "так",
    "также", "там", "те", "тем", "то", "того", "тоже", "той", "только", "том",
    "ты", "у", "уже", "хотя", "чего", "чей", "чем", "что", "чтобы", "чье",
    "эта", "эти", "это", "этот", "я",
}

# Грубая нормализация: срезаем частые русские окончания. Это не морфология,
# а дешёвый приём, чтобы «гейты» и «гейтов» попадали в один терм.
SUFFIXES = sorted(
    {
        "иями", "ями", "ами", "ыми", "ими", "ого", "его", "ому", "ему",
        "ей", "ой", "ую", "юю", "ая", "яя", "ое", "ее", "ые", "ие",
        "ых", "их", "ов", "ев", "ам", "ям", "ах", "ях", "ом", "ем", "ия",
        "ии", "ий", "ый", "а", "я", "ы", "и", "о", "е", "у", "ю",
    },
    key=len,
    reverse=True,
)


def tokenize(text: str) -> list[str]:
    """Слова в нижнем регистре без стоп-слов, нормализованные по окончанию."""
    tokens: list[str] = []
    for raw in WORD_RE.findall(text.lower()):
        if len(raw) < 2 or raw in STOPWORDS:
            continue
        tokens.append(normalize(raw))
    return tokens


def normalize(token: str) -> str:
    """Срезает окончание, затем длинные основы режет до 6 символов.

    Грубо, но дешево и предсказуемо: «владелец»/«владельца» → «владел»,
    «устаревшим»/«устаревание» → «устаре», «гейты»/«гейтов» → «гейт».
    Ограничение записано в README: это не морфология, а baseline.
    """
    for suffix in SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    return token[:6]


@dataclass
class Chunk:
    path: str
    section: str
    text: str
    tokens: list[str]

    def citation(self) -> str:
        return f"{self.path} §{self.section}" if self.section else self.path


@dataclass
class Answer:
    refused: bool
    text: str
    citations: list[dict]

    def as_dict(self) -> dict:
        return {
            "refused": self.refused,
            "answer": self.text,
            "citations": self.citations,
        }


def _strip_frontmatter(lines: list[str]) -> list[str]:
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            if lines[index].strip() == "---":
                return lines[index + 1 :]
    return lines


def split_sections(text: str) -> list[tuple[str, str]]:
    """Режет markdown на разделы по заголовкам 1–3 уровня.

    Возвращает пары (раздел, текст). Раздел — самый глубокий заголовок; если
    заголовков нет, раздел пустой. Код-блоки не вырезаются: примеры тоже
    полезны для поиска.
    """
    lines = _strip_frontmatter(text.splitlines())
    stack: dict[int, str] = {}
    buffer: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        # Раздел без текста не выбрасываем: заголовок сам может быть ответом
        # («## 3. Четыре способа быть зелёным зря»).
        if body or stack:
            sections.append((stack[max(stack)] if stack else "", body))
        buffer.clear()

    for line in lines:
        match = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
        if match:
            flush()
            level = len(match.group(1))
            stack = {key: value for key, value in stack.items() if key < level}
            stack[level] = match.group(2).strip()
        else:
            buffer.append(line)
    flush()
    return sections


# Навигационные разделы: «Связи» — список ссылок, а не ответ. В индекс они не
# идут: на вопрос «как связаны X и Y» такой раздел выигрывает по совпадению
# заголовков, но цитировать в нём нечего (ADR-004).
SKIP_SECTIONS = {"связи"}


def load_chunks(root: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root).as_posix()
        for section, body in split_sections(path.read_text(encoding="utf-8")):
            if section.strip().lower() in SKIP_SECTIONS:
                continue
            # Заголовок входит в токены: вопрос «сколько способов быть зелёным
            # зря» должен находить раздел, где ответ вынесен в название.
            tokens = tokenize(f"{section}\n{body}")
            if len(tokens) < 5 and not section:
                continue
            chunks.append(Chunk(path=rel, section=section, text=body, tokens=tokens))
    return chunks


def corpus_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.md")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


class BM25:
    """Okapi BM25 без внешних библиотек; параметры по умолчанию — классика.

    `title_boost` — вес совпадения с заголовком раздела поверх обычного BM25.
    Нужен режиму multi-hop: аспект вопроса часто назван в заголовке, а тело
    раздела отвечает на него одной строкой (`ADR-004`).
    """

    def __init__(
        self,
        chunks: list[Chunk],
        k1: float = 1.5,
        b: float = 0.75,
        title_boost: float = 0.0,
    ):
        if not chunks:
            raise ValueError("пустой индекс: нет чанков")
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.title_boost = title_boost
        self.total = len(chunks)
        self.avgdl = sum(len(chunk.tokens) for chunk in chunks) / self.total
        document_frequency: Counter[str] = Counter()
        for chunk in chunks:
            document_frequency.update(set(chunk.tokens))
        self.idf = {
            term: math.log(1 + (self.total - freq + 0.5) / (freq + 0.5))
            for term, freq in document_frequency.items()
        }
        self.terms = [Counter(chunk.tokens) for chunk in chunks]
        self.title_tokens = [set(tokenize(chunk.section)) for chunk in chunks]

    def scores(self, query: list[str], title_boost: float | None = None) -> list[float]:
        boost = self.title_boost if title_boost is None else title_boost
        query_set = set(query)
        result: list[float] = []
        for index, chunk in enumerate(self.chunks):
            frequency = self.terms[index]
            score = 0.0
            length = len(chunk.tokens)
            for term in query:
                tf = frequency.get(term)
                if not tf:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * length / self.avgdl)
                )
            if boost:
                score += boost * sum(
                    self.idf.get(term, 0.0)
                    for term in query_set & self.title_tokens[index]
                )
            result.append(score)
        return result

    def top(
        self, query: list[str], limit: int = 5, title_boost: float | None = None
    ) -> list[tuple[float, Chunk]]:
        ranked = sorted(
            zip(self.scores(query, title_boost), self.chunks, strict=True),
            key=lambda pair: pair[0],
            reverse=True,
        )
        return [(score, chunk) for score, chunk in ranked[:limit] if score > 0]


def split_aspects(question: str) -> list[str]:
    """Режет multi-hop вопрос на аспекты по союзам и точке с запятой.

    «Как приватность и стоимость связаны в RAG?» → два аспекта. Части короче
    двух термов отбрасываются: «и» само по себе — не вопрос. Это эвристика,
    а не разбор синтаксиса; ограничение записано в ADR-004.
    """
    parts = re.split(r"\s+(?:и|а также|или)\s+|;\s*", question)
    aspects = [part.strip(" ?.!…") for part in parts]
    return [aspect for aspect in aspects if tokenize(aspect)]


def retrieve(
    index: BM25,
    question: str,
    limit: int = 5,
    multi_hop: bool = False,
    title_boost: float = 1.0,
) -> list[tuple[float, Chunk]]:
    """Поиск под вопрос: обычный top-k или объединение по аспектам.

    В multi-hop режиме вопрос режется на аспекты; каждый ищется отдельно с
    усилением заголовка. Слияние — по кругу (лучший полного вопроса, лучший
    каждого аспекта, затем вторые), чтобы второй аспект не вытеснялся
    десятком похожих чанков первого. Остаток добирается по счёту.
    """
    if not multi_hop:
        return index.top(tokenize(question), limit)

    queries = [question, *split_aspects(question)]
    lists = [
        index.top(tokenize(query), limit, title_boost=0.0 if position == 0 else title_boost)
        for position, query in enumerate(queries)
    ]
    merged: dict[tuple[str, str], tuple[float, Chunk]] = {}
    order: list[tuple[str, str]] = []

    def add(score: float, chunk: Chunk) -> None:
        key = (chunk.path, chunk.section)
        if key not in merged:
            merged[key] = (score, chunk)
            order.append(key)

    for depth in range(2):
        for ranked in lists:
            if depth < len(ranked):
                add(*ranked[depth])

    if len(order) < limit:
        remaining = [
            pair
            for ranked in lists
            for pair in ranked
            if (pair[1].path, pair[1].section) not in merged
        ]
        remaining.sort(key=lambda pair: pair[0], reverse=True)
        for score, chunk in remaining:
            if len(order) >= limit:
                break
            add(score, chunk)

    return [merged[key] for key in order[:limit]]


def _line_weight(
    line: str, section: str, query: set[str], idf: dict[str, float]
) -> float:
    """Вес строки: сумма idf совпавших термов строки и её раздела.

    Редкий терм важнее частого: «казахстан» весит больше, чем «сколько».
    Заголовок раздела тоже контекст: строка таблицы наследует «Q4» из
    «Матрица моделей под 12 ГБ», даже если в самой строке этого слова нет.
    """
    matched = query & (set(tokenize(line)) | set(tokenize(section)))
    return sum(idf.get(term, 0.0) for term in matched)


def _logical_lines(text: str) -> list[str]:
    """Склеивает перенесённые строки в абзацы.

    В markdown предложение часто разорвано переводом строки: «деньги —
    владелец» / «продукта». Если брать строки по одной, ответ теряет половину
    утверждения. Строки таблиц (`|`) и пункты списков остаются отдельными.
    """
    blocks: list[str] = []
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            if current:
                blocks.append(current)
                current = None
            continue
        if current is None:
            current = line
        elif current.endswith(("|", ":", ".", "!", "?", ";", "…")):
            blocks.append(current)
            current = line
        else:
            current = f"{current} {line}"
    if current:
        blocks.append(current)
    return blocks


def _compose_answer(
    ranked: list[tuple[float, Chunk]],
    query: set[str],
    idf: dict[str, float],
    limit_lines: int = 3,
    citation_limit: int = 3,
    diversify: bool = False,
) -> str:
    """Собирает ответ из лучших абзацев top-N чанков, у каждого — цитата.

    Ответ экстрактивный: строки берутся из документов как есть, поэтому
    проверить утверждение можно по ссылке. Если совпадений нет — первая
    строка лучшего раздела. `citation_limit` расширяется для multi-hop
    вопросов, где ответ лежит в двух документах сразу.

    `diversify` берёт по одной лучшей строке из разных разделов: иначе три
    строки одного аспекта вытесняют второй, и ответ выглядит полным, хотя
    половины нет.
    """
    candidates: list[tuple[float, float, int, int, str, Chunk]] = []
    for rank, (score, chunk) in enumerate(ranked[: max(1, citation_limit)]):
        for index, line in enumerate(_logical_lines(chunk.text)):
            weight = _line_weight(line, chunk.section, query, idf)
            if weight <= 0:
                continue
            candidates.append((weight, score, -rank, -index, line, chunk))
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)

    best = ranked[0][1]
    prefix = "" if diversify else (f"§{best.section}. " if best.section else "")
    if not candidates:
        first = best.text.strip().splitlines()
        body = first[0] if first else ""
        return f"{prefix}{body} [{best.citation()}]"[:900]

    if diversify:
        selected: list[tuple[float, float, int, int, str, Chunk]] = []
        seen: set[tuple[str, str]] = set()
        for candidate in candidates:
            key = (candidate[5].path, candidate[5].section)
            if key in seen:
                continue
            seen.add(key)
            selected.append(candidate)
            if len(selected) >= limit_lines:
                break
        candidates = selected

    parts = [
        f"{line} [{chunk.citation()}]"
        for _, _, _, _, line, chunk in candidates[:limit_lines]
    ]
    return (prefix + " ".join(parts))[:900]


def ask(
    index: BM25,
    question: str,
    limit: int = 5,
    min_overlap: int = 2,
    min_score: float = 2.5,
    min_coverage: float = 0.25,
    citation_limit: int = 3,
    multi_hop: bool = False,
) -> Answer:
    query_tokens = [token for token in tokenize(question)]
    if not query_tokens:
        return Answer(True, "Пустой вопрос: уточните, что искать.", [])

    unique = set(query_tokens)
    # Числа — плохая опора для отказа: «2026» есть почти в каждом документе,
    # и вопрос про НДС Казахстана получал бы «ответ» из чужого раздела.
    alpha = {term for term in unique if not term.isdigit()}
    if not alpha:
        return Answer(True, "В вопросе нет слов для поиска: уточните запрос.", [])

    ranked = retrieve(
        index, question, max(limit, citation_limit), multi_hop=multi_hop
    )
    if not ranked:
        return Answer(True, "Не нашёл ответа в базе: ни один раздел не совпал.", [])

    best_score, best_chunk = ranked[0]
    # Совпадения считаем по top-k: ответ может цитировать соседний раздел,
    # а вопрос — называть термин, которого нет в первом чанке.
    top_terms: set[str] = set()
    for _, chunk in ranked:
        top_terms |= set(chunk.tokens)
    overlap = len(alpha & top_terms)

    # Покрытие: какая доля веса запроса вообще есть в корпусе. Незнакомые
    # термины считаются максимально редкими — вопросы про внешние факты
    # (ставки, цены, события) не должны получать ответ по одному общему слову.
    max_idf = max(index.idf.values(), default=1.0)
    query_weight = sum(index.idf.get(term, max_idf) for term in alpha)
    matched_weight = sum(index.idf.get(term, 0.0) for term in alpha & set(best_chunk.tokens))
    coverage = matched_weight / query_weight if query_weight else 0.0

    if best_score < min_score or overlap < min_overlap or coverage < min_coverage:
        return Answer(
            True,
            "Не нашёл ответа в базе. Уточните вопрос или добавьте документ в корпус.",
            [],
        )

    answer_terms = alpha
    if multi_hop:
        answer_terms = alpha | {
            term for aspect in split_aspects(question) for term in tokenize(aspect)
        }

    citations = [
        {
            "path": chunk.path,
            "section": chunk.section,
            "score": round(score, 3),
            "citation": chunk.citation(),
        }
        for score, chunk in ranked[: max(1, citation_limit)]
    ]
    return Answer(
        False,
        _compose_answer(
            ranked,
            answer_terms,
            index.idf,
            limit_lines=5 if multi_hop else 3,
            citation_limit=citation_limit,
            diversify=multi_hop,
        ),
        citations,
    )


def save_index(index: BM25, root: Path, target: Path) -> None:
    payload = {
        "version": 1,
        "corpus_hash": corpus_hash(root),
        "chunks": [
            {"path": chunk.path, "section": chunk.section, "text": chunk.text}
            for chunk in index.chunks
        ],
    }
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_index(target: Path, root: Path) -> BM25:
    payload = json.loads(target.read_text(encoding="utf-8"))
    if payload.get("corpus_hash") != corpus_hash(root):
        raise ValueError("индекс устарел: корпус изменился, пересоберите `index`")
    chunks = [
        Chunk(path=item["path"], section=item["section"], text=item["text"],
              tokens=tokenize(f"{item['section']}\n{item['text']}"))
        for item in payload["chunks"]
    ]
    return BM25(chunks)
