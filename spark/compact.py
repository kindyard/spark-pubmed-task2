"""Compact document-level BM25 index with block-compressed verbatim evidence."""
from __future__ import annotations

import gzip
import json
import re
import sqlite3
import xml.etree.ElementTree as ET
import zlib
from functools import lru_cache
from pathlib import Path

from .corpus import Document, _text, parse_pmc, parse_pubmed, split_sentences
from .index import Hit, STOPWORDS, tokens

APPLICATION_ID = 0x5350524B
BLOCK_SIZE = 32

COMMON = STOPWORDS | set("""
we our us they them their he she his her it its this that these those as at into
than then also both all any each more most some such only very however therefore
thus thusly has had having been being do does did not no nor but if or because
after before over under through between within without among per via are were
will would should can could may might must shall there here when where while
""".split())

FINDING = re.compile(
    r"\b(?:conclu\w*|results?|found|show(?:ed|s|n)?|demonstrat\w*|associat\w*|"
    r"increas\w*|decreas\w*|reduc\w*|improv\w*|no significant|no effect|"
    r"correlat\w*|suggest\w*|effective|ineffective|risk|however|in contrast)\b",
    re.I,
)
SAMPLE = re.compile(
    r"(?:\b[nN]\s*=\s*([\d,]+)|\b([\d,]+)\s+"
    r"(?:patients|participants|subjects|adults|children|women|men|individuals|cases|mice|rats|studies|trials)\b)"
)
STUDY = re.compile(
    r"\b(meta-analysis|systematic review|randomi[sz]ed(?: controlled)?(?: clinical)? trial|"
    r"randomi[sz]ed controlled|cohort study|prospective cohort|retrospective cohort|"
    r"case-control study|cross-sectional study|clinical trial|in vitro|animal study)\b",
    re.I,
)


def section_tag(label: str) -> str:
    s = label.lower()
    for pattern, tag in [
        (r"conclu", "conclusions"),
        (r"result|finding", "results"),
        (r"discuss", "discussion"),
        (r"method|material", "methods"),
        (r"intro|background|objective|aim|purpose", "background"),
        (r"funding|conflict|author contribution|acknowledg|data availability", "excluded"),
    ]:
        if re.search(pattern, s):
            return tag
    return "body"


def pubmed_documents(path):
    """Yield PubMed documents with abstract section labels, releasing parsed XML."""
    # The existing parser remains the source of normalized PubMed fields.
    # Read the same stream in parallel only through a custom iterator below.
    yield from _pubmed_with_sections(path)


def _pubmed_with_sections(path):
    from .corpus import PREPRINT_UI
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        root = None
        for event, el in ET.iterparse(f, events=("start", "end")):
            if root is None:
                root = el
            if event != "end" or el.tag not in ("PubmedArticle", "PubmedBookArticle"):
                continue
            if el.tag == "PubmedArticle":
                citation = el.find("MedlineCitation")
                article = citation.find("Article") if citation is not None else None
                pmid = (citation.findtext("PMID") or "").strip() if citation is not None else ""
                if article is not None and pmid.isdigit():
                    types = article.findall("./PublicationTypeList/PublicationType")
                    type_names = [_text(t) for t in types]
                    preprint = any(t.get("UI") == PREPRINT_UI or _text(t).lower() == "preprint" for t in types)
                    if not preprint:
                        title = _text(article.find("ArticleTitle"))
                        sections = []
                        for a in article.findall("./Abstract/AbstractText"):
                            value = _text(a)
                            if value:
                                label = a.get("Label") or a.get("NlmCategory") or ""
                                tag = section_tag(label) if label else "abstract"
                                sections.append((value, "abstract" if tag in ("body", "excluded") else tag))
                        year = (
                            article.findtext("./Journal/JournalIssue/PubDate/Year")
                            or article.findtext("./ArticleDate/Year") or ""
                        )
                        if not year:
                            md = article.findtext("./Journal/JournalIssue/PubDate/MedlineDate") or ""
                            m = re.search(r"\d{4}", md)
                            year = m.group(0) if m else ""
                        if title or sections:
                            d = Document("PMID", pmid, title, " ".join(s for s, _ in sections), year, type_names)
                            d.sections = sections
                            yield d
            root.clear()


def pmc_document(path, allowed, metadata_path=None):
    d = parse_pmc(path, allowed, metadata_path)
    if d is None:
        return None
    root = ET.parse(path).getroot()
    meta = root.find("./front/article-meta")
    d.linked_pmid = ""
    for a in meta.findall("article-id"):
        if a.get("pub-id-type") == "pmid":
            d.linked_pmid = (a.text or "").strip()
    body = root.find("body")
    for parent in list(body.iter()):
        previous = None
        for child in list(parent):
            if child.tag == "xref" and child.get("ref-type") == "bibr":
                tail = child.tail or ""
                if previous is None:
                    parent.text = (parent.text or "") + tail
                else:
                    previous.tail = (previous.tail or "") + tail
                parent.remove(child)
            else:
                previous = child
    sections = []

    def walk(node, tag="body"):
        if node.tag in ("ref-list", "supplementary-material", "table-wrap", "fig"):
            return
        if node.tag == "sec":
            label = (node.get("sec-type") or "") + " " + _text(node.find("title"))
            found = section_tag(label)
            if found != "body":
                tag = found
        if tag == "excluded":
            return
        if node.tag == "p":
            value = _text(node)
            if value:
                sections.append((value, tag))
            return
        for child in node:
            walk(child, tag)

    walk(body)
    d.sections = sections
    return d


def extract_context(d: Document) -> dict:
    sections = getattr(d, "sections", None) or [(d.text, "abstract" if d.source == "PMID" else "body")]
    text = d.title + " " + " ".join(s for s, _ in sections[:20])
    study = ""
    for t in d.publication_types:
        if t.lower() not in ("journal article", "research-article", "english abstract"):
            study = t
            if re.search(r"meta-analysis|systematic review|randomized|clinical trial|review", t, re.I):
                break
    if not study or study.lower() in ("comparative study", "multicenter study"):
        m = STUDY.search(text)
        if m:
            study = m.group(1).lower()
    sample = None
    for m in SAMPLE.finditer(text):
        raw = (m.group(1) or m.group(2) or "").replace(",", "")
        if raw.isdigit() and 0 < int(raw) < 1_000_000_000:
            sample = int(raw)
            break
    ctx = {}
    if study:
        ctx["study"] = study
    if sample is not None:
        ctx["n"] = sample
    linked = getattr(d, "linked_pmid", "")
    if linked:
        ctx["pmid"] = linked
    return ctx


def compact_document(d: Document, max_chars: int | None = None) -> dict:
    sections = getattr(d, "sections", None)
    if sections is None:
        sections = [(d.text, "abstract" if d.source == "PMID" else "body")]
    budget = max_chars or (650 if d.source == "PMID" else 1100)
    max_sentences = 3 if d.source == "PMID" else 5
    title_terms = set(tokens(d.title)) - COMMON
    candidates = []
    pos = 0
    for paragraph, tag in sections:
        for s in split_sentences(paragraph):
            pos += 1
            if not s:
                continue
            terms = set(tokens(s))
            score = {"conclusions": 4.0, "results": 2.5, "discussion": 1.5,
                     "abstract": 0.5, "body": 0.5, "methods": -1.0, "background": -1.5}.get(tag, 0)
            if FINDING.search(s):
                score += 1.5
            score += min(2.0, 0.4 * len(title_terms & terms))
            words = len(s.split())
            if words < 5 or len(s) > 550 or "[" in s or "]" in s:
                score -= 5
            candidates.append((score, pos, s, tag))
    total = len(candidates)
    ranked = []
    for score, pos, s, tag in candidates:
        if d.source == "PMID" and total:
            score += 1.5 * pos / total
        ranked.append((score, pos, s, tag))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    chosen = []
    used = 0
    seen = set()
    for score, pos, s, tag in ranked:
        if s in seen or len(s) > budget or used + len(s) > budget:
            continue
        chosen.append((pos, s, tag))
        seen.add(s)
        used += len(s)
        if len(chosen) >= max_sentences:
            break
    chosen.sort()
    types = [t for t in d.publication_types if t.lower() != "journal article"]
    return {
        "id": d.identifier,
        "source": d.source,
        "title": d.title,
        "year": d.year,
        "types": types,
        "passages": [[s, tag] for _, s, tag in chosen],
        "context": extract_context(d),
    }


def encode_key(source: str, identifier: str) -> int:
    if source == "PMID" and identifier.isdigit():
        return int(identifier)
    if source == "PMCID" and re.fullmatch(r"PMC\d+", identifier):
        return -int(identifier[3:])
    raise ValueError(f"invalid identifier: {source}:{identifier}")


def search_terms(text: str) -> list[str]:
    # Keep identifiers such as vitamin D, which the general tokenizer otherwise drops.
    text = re.sub(
        r"\b(vitamin|hepatitis|type|interleukin)[\s-]+([a-z])\b",
        lambda m: m.group(1) + "-" + m.group(2), text, flags=re.I,
    )
    return [t for t in tokens(text) if t not in COMMON]


def is_compact(db) -> bool:
    return db.execute("PRAGMA application_id").fetchone()[0] == APPLICATION_ID


class CompactIndex:
    def __init__(self, path, readonly=False):
        self.path = Path(path)
        if readonly:
            self.db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            existed = self.path.exists() and self.path.stat().st_size > 0
            self.db = sqlite3.connect(self.path)
            if existed and not is_compact(self.db):
                self.db.close()
                raise ValueError("refusing to modify a non-compact index; choose a new index path")
            self.db.execute("PRAGMA page_size=8192")
            self.db.execute("PRAGMA journal_mode=DELETE")
            self.db.execute("PRAGMA synchronous=NORMAL")
            self.db.execute("PRAGMA temp_store=MEMORY")
            self.db.execute("PRAGMA cache_size=-16384")
            self.db.executescript(f"""
                PRAGMA application_id={APPLICATION_ID};
                CREATE TABLE IF NOT EXISTS docs (
                    key INTEGER PRIMARY KEY,
                    id INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS blocks (
                    id INTEGER PRIMARY KEY,
                    payload BLOB NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
                    body, content='', tokenize='porter unicode61'
                );
                CREATE TABLE IF NOT EXISTS shards (
                    shard TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    status TEXT NOT NULL,
                    indexed INTEGER NOT NULL DEFAULT 0,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    raw_bytes INTEGER NOT NULL DEFAULT 0,
                    sha256 TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
            """)
            if self.count() == 0:
                self.db.execute(
                    "INSERT OR REPLACE INTO settings(key,value) VALUES ('preserve_identifiers','1')"
                )
                self.db.commit()
        self._cache = {}

    def close(self):
        self.db.close()

    def _block(self, block_id):
        if block_id in self._cache:
            return self._cache[block_id]
        row = self.db.execute("SELECT payload FROM blocks WHERE id=?", (block_id,)).fetchone()
        if row is None:
            raise KeyError(block_id)
        data = json.loads(zlib.decompress(row[0]))
        if len(self._cache) >= 128:
            self._cache.pop(next(iter(self._cache)))
        self._cache[block_id] = data
        return data

    def document(self, doc_id):
        return self._block((doc_id - 1) // BLOCK_SIZE + 1)[(doc_id - 1) % BLOCK_SIZE]

    def count(self):
        row = self.db.execute("SELECT value FROM settings WHERE key='count'").fetchone()
        return int(row[0]) if row else 0

    def add(self, docs, shard: str | None = None) -> tuple[int, int]:
        """Commit one batch atomically. Existing identifiers are skipped for safe resumption."""
        added = skipped = 0
        self._cache.clear()
        try:
            self.db.execute("BEGIN IMMEDIATE")
            count = self.count()
            pending = {}
            for d in docs:
                key = encode_key(d.source, d.identifier)
                if self.db.execute("SELECT 1 FROM docs WHERE key=?", (key,)).fetchone():
                    skipped += 1
                    continue
                c = compact_document(d)
                count += 1
                block_id = (count - 1) // BLOCK_SIZE + 1
                if block_id not in pending:
                    row = self.db.execute("SELECT payload FROM blocks WHERE id=?", (block_id,)).fetchone()
                    pending[block_id] = json.loads(zlib.decompress(row[0])) if row else []
                pending[block_id].append(c)
                self.db.execute("INSERT INTO docs(key,id) VALUES (?,?)", (key, count))
                # Repeat title terms to give titles additional weight without a second FTS column.
                title = search_terms(c["title"])
                body = title + title + search_terms(" ".join(s for s, _ in c["passages"]))
                self.db.execute("INSERT INTO fts(rowid,body) VALUES (?,?)", (count, " ".join(body)))
                added += 1
                if len(pending[block_id]) == BLOCK_SIZE:
                    self._write_block(block_id, pending.pop(block_id))
            for block_id, data in pending.items():
                self._write_block(block_id, data)
            self.db.execute("INSERT OR REPLACE INTO settings(key,value) VALUES ('count',?)", (str(count),))
            if shard is not None:
                self.db.execute(
                    "UPDATE shards SET indexed=indexed+?, skipped=skipped+? WHERE shard=?",
                    (added, skipped, shard),
                )
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        finally:
            self._cache.clear()
        return added, skipped

    def _write_block(self, block_id, data):
        raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.db.execute(
            "INSERT OR REPLACE INTO blocks(id,payload) VALUES (?,?)",
            (block_id, zlib.compress(raw, 6)),
        )

    def search(self, question: str, limit: int = 40, all_passages: bool = False) -> list[Hit]:
        from .relevance import candidate_rows, prepare, phrase_score, rerank
        rows = candidate_rows(self, question, limit)
        if not rows:
            return []
        q = prepare(self, question)
        hits = []
        for doc_id, rank in rows:
            d = self.document(doc_id)
            ps = d["passages"] or [[d["title"], "title"]]

            def passage_rank(x):
                sentence, tag = x[1]
                score = q.coverage(sentence) + 0.15 * phrase_score(q, sentence)
                if tag in ("conclusions", "results"):
                    score += 0.04
                if sentence and sentence[-1] not in ".!?":
                    score -= 0.2
                return (-score, x[0])

            ranked = sorted(enumerate(ps), key=passage_rank)
            for _, (sentence, tag) in (ranked if all_passages else ranked[:3]):
                ctx = d.get("context", {})
                hits.append(Hit(
                    d["source"], d["id"], d["title"], sentence, d["year"], d["types"],
                    -float(rank), section=tag, study_type=ctx.get("study", ""),
                    sample_size=ctx.get("n"), linked_pmid=ctx.get("pmid", ""),
                ))
        ranked_hits = rerank(self, question, hits)
        if all_passages:
            return ranked_hits
        first_count = len({(h.source, h.identifier) for h in ranked_hits})
        return ranked_hits[:max(limit, first_count)] if limit else []

    def contains(self, key: str, excerpt: str) -> bool:
        source, _, identifier = key.partition(":")
        try:
            encoded = encode_key(source, identifier)
        except ValueError:
            return False
        row = self.db.execute("SELECT id FROM docs WHERE key=?", (encoded,)).fetchone()
        if not row or not excerpt:
            return False
        d = self.document(row[0])
        return excerpt == d["title"] or any(excerpt in s for s, _ in d["passages"])
