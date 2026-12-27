"""Biomedical query extraction, corpus-weighted relevance, and candidate retrieval."""
from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache

from .index import STOPWORDS

QUERY_STOPWORDS = STOPWORDS | set("""
we our us you your i me my please tell summarize summarise describe explain
evidence evidences current currently available exist exists existing literature
studies study research findings finding known knowledge published
effect effects affect affects affected affecting impact impacts influence influences
role roles play plays associated association associations associate
related relation relationship relationships show shows shown according regarding
also both all any each some only very however therefore thus
not no nor but if because after before over under through within without
should might must shall it they them their he she his her
does do did doing done has having
""".split())

# Contextual or directional words help ranking but should not dominate biomedical entities.
SECONDARY = set("""
patient patients participants participant individuals individual people person persons
adult adults human humans subject subjects older elderly
treatment treatments treated therapy therapeutic use uses using used
supplementation supplement supplements consumption intake administration
risk risks reduce reduces reduced reducing increase increases increased increasing
decrease decreases decreased decreasing improve improves improved improving
prevent prevents preventing cause causes caused
change changes changed changing acquisition acquire acquired
leading lead leads lead-to disease diseases
""".split())

SYNONYMS = [
    ("obesity", "obese"),
    ("calcium", "ca2"),
    ("c-reactive protein", "crp", "hscrp", "hs-crp"),
    ("apnea", "apneic", "apnoea"),
    ("vitamin d", "vitamin d3", "cholecalciferol"),
    ("preterm", "premature", "low birth weight"),
    ("diabetes", "diabetic"),
    ("hypertension", "hypertensive"),
    ("tumor", "tumour"),
    ("chronic lymphocytic leukemia", "cll"),
    ("myocardial infarction", "heart attack"),
    ("covid-19", "sars-cov-2"),
    ("alzheimer", "alzheimers"),
    ("esophagus", "oesophagus"),
    ("pediatric", "paediatric"),
    ("estrogen", "oestrogen"),
    ("hemoglobin", "haemoglobin"),
    ("leukemia", "leukaemia"),
]

_stem_db = None


def words(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    text = re.sub(r"'s\b", "", text)
    return re.findall(r"[a-z0-9]+", text)


@lru_cache(maxsize=100000)
def normalize(word: str) -> str:
    """Use SQLite's Porter tokenizer so matching agrees with the existing indexes."""
    global _stem_db
    if _stem_db is None:
        _stem_db = sqlite3.connect(":memory:", check_same_thread=False)
        _stem_db.execute("CREATE VIRTUAL TABLE s USING fts5(x, tokenize='porter unicode61')")
        _stem_db.execute("CREATE VIRTUAL TABLE sv USING fts5vocab(s, 'row')")
    _stem_db.execute("DELETE FROM s")
    _stem_db.execute("INSERT INTO s(x) VALUES (?)", (word,))
    row = _stem_db.execute("SELECT term FROM sv").fetchone()
    return row[0] if row else word


@lru_cache(maxsize=50000)
def normalized(text: str) -> tuple[str, ...]:
    return tuple(normalize(w) for w in words(text))


@dataclass(frozen=True)
class Concept:
    key: str
    variants: tuple[str, ...]
    importance: float = 1.0

    @property
    def fts(self) -> str:
        parts = ['"' + " ".join(words(v)) + '"' for v in self.variants]
        return parts[0] if len(parts) == 1 else "(" + " OR ".join(parts) + ")"


_PHRASES = []
for group in SYNONYMS:
    for phrase in group:
        _PHRASES.append((tuple(words(phrase)), group))
_PHRASES.sort(key=lambda x: -len(x[0]))


@lru_cache(maxsize=2048)
def extract(question: str) -> tuple[Concept, ...]:
    # Join named single-letter identifiers so vitamin D and vitamin A remain distinct.
    question = re.sub(
        r"\b(vitamin|hepatitis|type|interleukin)[\s-]+([a-z0-9]+)\b",
        lambda m: m.group(1) + " " + m.group(2), question, flags=re.I,
    )
    ws = words(question)
    result: list[Concept] = []
    seen = set()
    i = 0
    while i < len(ws):
        matched = None
        for phrase, group in _PHRASES:
            if tuple(ws[i:i + len(phrase)]) == phrase:
                matched = (phrase, group)
                break
        if matched:
            phrase, group = matched
            c = Concept(" ".join(words(group[0])), tuple(group))
            i += len(phrase)
        elif (ws[i] in ("vitamin", "hepatitis", "type", "interleukin")
              and i + 1 < len(ws) and ws[i + 1] not in STOPWORDS):
            phrase_text = ws[i] + " " + ws[i + 1]
            c = Concept(phrase_text, (phrase_text,))
            i += 2
        else:
            w = ws[i]
            i += 1
            if w in QUERY_STOPWORDS or (len(w) == 1 and not w.isdigit()):
                continue
            importance = 0.35 if w in SECONDARY else 1.0
            c = Concept(normalize(w), (w,), importance)
        if c.key not in seen:
            seen.add(c.key)
            result.append(c)
    if not result:
        # Preserve searches consisting only of otherwise generic terms.
        for w in dict.fromkeys(ws):
            if w not in STOPWORDS and len(w) > 1:
                result.append(Concept(normalize(w), (w,)))
    return tuple(result)


def contains_sequence(haystack: tuple[str, ...], needle: tuple[str, ...]) -> bool:
    if not needle:
        return False
    if len(needle) == 1:
        return needle[0] in haystack
    n = len(needle)
    return any(haystack[i:i + n] == needle for i in range(len(haystack) - n + 1))


def matches(c: Concept, text: str) -> bool:
    seq = normalized(text)
    return any(contains_sequence(seq, normalized(v)) for v in c.variants)


def table_name(index) -> str:
    from .compact import CompactIndex
    return "fts" if isinstance(index, CompactIndex) else "passages"


def document_count(index) -> int:
    from .compact import CompactIndex
    if isinstance(index, CompactIndex):
        return index.count()
    return int(index.db.execute("SELECT count(*) FROM documents").fetchone()[0])


def concept_frequency(index, c: Concept) -> int:
    cache = getattr(index, "_frequency_cache", None)
    count = document_count(index)
    if cache is None or cache.get("_count") != count:
        cache = {"_count": count}
        index._frequency_cache = cache
    if c.key in cache:
        return cache[c.key]
    table = table_name(index)
    try:
        if not getattr(index, "_vocab_ready", False):
            index.db.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS temp.spark_vocab USING fts5vocab(main, {table}, 'row')"
            )
            index._vocab_ready = True
        total = 0
        for v in c.variants:
            ws = words(v)
            if len(ws) == 1:
                row = index.db.execute(
                    "SELECT doc FROM temp.spark_vocab WHERE term=?", (normalize(ws[0]),)
                ).fetchone()
                total += int(row[0]) if row else 0
            else:
                # Use the least frequent component as an upper bound for a phrase.
                counts = []
                for w in ws:
                    row = index.db.execute(
                        "SELECT doc FROM temp.spark_vocab WHERE term=?", (normalize(w),)
                    ).fetchone()
                    counts.append(int(row[0]) if row else 0)
                total += min(counts) if counts else 0
    except sqlite3.OperationalError:
        total = int(index.db.execute(
            f"SELECT count(*) FROM {table} WHERE {table} MATCH ?", (c.fts,)
        ).fetchone()[0])
    cache[c.key] = min(total, max(count, total))
    return cache[c.key]


@dataclass
class Query:
    concepts: tuple[Concept, ...]
    weights: dict[str, float]

    def coverage(self, text: str) -> float:
        total = sum(self.weights.values())
        if not total:
            return 0.0
        return sum(self.weights[c.key] for c in self.concepts if matches(c, text)) / total

    def present(self, text: str) -> set[str]:
        return {c.key for c in self.concepts if matches(c, text)}


def prepare(index, question: str) -> Query:
    concepts = extract(question)
    n = max(1, document_count(index))
    weights = {}
    for c in concepts:
        df = concept_frequency(index, c)
        idf = math.log(1 + (n - min(df, n) + 0.5) / (df + 0.5))
        weights[c.key] = max(0.1, idf) * c.importance
    return Query(concepts, weights)


def index_fts(index, c: Concept) -> str:
    from .compact import CompactIndex
    if not isinstance(index, CompactIndex):
        return c.fts
    row = index.db.execute("SELECT value FROM settings WHERE key='preserve_identifiers'").fetchone()
    if row and row[0] == "1":
        return c.fts
    parts = []
    for v in c.variants:
        ws = words(v)
        if len(ws) == 2 and ws[0] in ("vitamin", "hepatitis", "type", "interleukin") and len(ws[1]) == 1 and not ws[1].isdigit():
            ws = ws[:1]
        parts.append('"' + " ".join(ws) + '"')
    return parts[0] if len(parts) == 1 else "(" + " OR ".join(parts) + ")"


def candidate_rows(index, question: str, limit: int):
    """Return (rowid, BM25 rank), preferring combinations of informative concepts."""
    q = prepare(index, question)
    if not q.concepts or limit <= 0:
        return []
    table = table_name(index)
    ranking = "bm25(fts)" if table == "fts" else "bm25(passages, 1.0, 0.5)"
    ordered = sorted(q.concepts, key=lambda c: -q.weights[c.key])
    core = [c for c in ordered if c.importance >= 1.0] or ordered
    rows = []
    seen = set()
    executed = set()

    def add(query: str, cap: int):
        if not query or query in executed or len(rows) >= limit:
            return
        executed.add(query)
        found = index.db.execute(
            f"SELECT rowid, {ranking} FROM {table} WHERE {table} MATCH ? "
            f"ORDER BY {ranking}, rowid LIMIT ?",
            (query, cap),
        ).fetchall()
        for row in found:
            if row[0] not in seen:
                rows.append(row)
                seen.add(row[0])
            if len(rows) >= limit:
                break

    add(" AND ".join(index_fts(index, c) for c in core), limit)
    if len(rows) < limit and len(core) > 2:
        # Leave out one concept at a time, starting with the least informative.
        for omitted in reversed(core[1:]):
            subset = [c for c in core if c.key != omitted.key]
            if len(subset) >= 2:
                add(" AND ".join(index_fts(index, c) for c in subset), limit)
            if len(rows) >= limit:
                break
    if len(rows) < limit and len(core) > 3:
        anchor = core[0]
        others = " OR ".join(index_fts(index, c) for c in core[1:7])
        add(f"{index_fts(index, anchor)} AND ({others})", limit)
    if len(rows) < limit and len(core) > 5:
        # Long research questions often paraphrase their sources. Retrieve pairs
        # of specific concepts, then let the evidence gate assess the whole question.
        top = core[:8]
        pairs = []
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                pairs.append((i + j, i, j))
        for _, i, j in sorted(pairs):
            add(f"{index_fts(index, top[i])} AND {index_fts(index, top[j])}", limit)
            if len(rows) >= limit:
                break
    if len(rows) < limit:
        # A single informative concept can retrieve partial evidence, which the
        # answer stage still gates. Avoid broad fallbacks over generic vocabulary.
        if len(core) == 1:
            add(index_fts(index, core[0]), limit)
        elif len(rows) == 0 and len(core) > 3:
            # Long questions may omit several terms while retaining the main entity.
            anchor = core[0]
            add(index_fts(index, anchor), limit)
    return rows


def phrase_score(q: Query, text: str) -> float:
    cs = q.concepts
    if len(cs) < 2:
        return 0.0
    seq = normalized(text)
    pairs = 0
    hits = 0
    for a, b in zip(cs, cs[1:]):
        if a.importance < 1 or b.importance < 1:
            continue
        pairs += 1
        if any(contains_sequence(seq, normalized(x) + normalized(y))
               for x in a.variants for y in b.variants):
            hits += 1
    return hits / pairs if pairs else 0.0


def assess(q: Query, hit, minimum: float = 0.5) -> tuple[bool, float, float, float]:
    if not q.concepts:
        return False, 0.0, 0.0, 0.0
    direct_set = q.present(hit.text)
    title_set = q.present(hit.title)
    combined = direct_set | title_set
    total = sum(q.weights.values())
    coverage = sum(q.weights[k] for k in combined) / total
    direct = sum(q.weights[k] for k in direct_set) / total
    title = sum(q.weights[k] for k in title_set) / total
    core = [c for c in q.concepts if c.importance >= 1.0] or list(q.concepts)
    missing = [c for c in core if c.key not in combined]
    core_total = sum(q.weights[c.key] for c in core)
    core_coverage = 1 - sum(q.weights[c.key] for c in missing) / core_total
    threshold = max(minimum, 0.78 if len(core) <= 5 else 0.68)
    accepted = core_coverage >= threshold and coverage >= minimum
    if len(core) > 6:
        # Long questions can omit descriptive wording, but must retain several
        # of their most informative biomedical concepts.
        top = sorted(core, key=lambda c: -q.weights[c.key])[:5]
        top_present = sum(c.key in combined for c in top)
        matched_core = len(core) - len(missing)
        accepted = (
            core_coverage >= max(0.45, min(minimum, 0.5))
            and top_present >= 3 and matched_core >= 4
        )
    elif core:
        anchor = max(core, key=lambda c: q.weights[c.key])
        if anchor.key not in combined:
            accepted = False
        # Short biomedical questions usually name an intervention and an outcome.
        # Both must occur in the same article.
        if len(core) <= 3 and missing:
            accepted = False
    core_direct = [c for c in core if c.key in direct_set]
    if not core_direct:
        accepted = False
    elif len(core) >= 2 and len(core_direct) == 1:
        only = core_direct[0]
        # Allow a sentence to rely on its title for context only when the sentence
        # itself contains a substantial part of the question.
        if q.weights[only.key] / core_total < 0.25:
            accepted = False
    return accepted, coverage, direct, title


def rerank(index, question: str, hits: list) -> list:
    """Order documents by weighted coverage, retaining only documents with relevant evidence."""
    q = prepare(index, question)
    groups = {}
    for h in hits:
        groups.setdefault((h.source, h.identifier), []).append(h)
    max_bm25 = max((max(0.0, h.score) for h in hits), default=0.0)
    ranked = []
    for order, group in enumerate(groups.values()):
        best = None
        for h in group:
            accepted, coverage, direct, title = assess(q, h)
            if not accepted:
                continue
            score = (
                coverage + 0.6 * direct + 0.35 * title
                + 0.25 * phrase_score(q, h.text)
                + 0.20 * phrase_score(q, h.title)
                + 0.20 * (max(0.0, h.score) / max_bm25 if max_bm25 else 0.0)
            )
            if h.text and h.text[-1] not in ".!?":
                score -= 0.3
            if best is None or score > best:
                best = score
        if best is not None:
            ranked.append((-best, order, group))
    ranked.sort(key=lambda x: (x[0], x[1]))
    first = [group[0] for _, _, group in ranked]
    rest = [h for _, _, group in ranked for h in group[1:]]
    return first + rest
