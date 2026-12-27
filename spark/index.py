"""Prebuilt SQLite FTS5 passage index."""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .corpus import Document, passages

STOPWORDS = set("""
a an and are as at be been by can could did do does for from had has have how in into
is it its may of on or that the their these this those to was were what when where which
who why will with would about between among during than there other such using used
""".split())


def tokens(text: str) -> list[str]:
    return [
        t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
        if t not in STOPWORDS and (len(t) > 1 or t.isdigit())
    ]


@dataclass
class Hit:
    source: str
    identifier: str
    title: str
    text: str
    year: str
    publication_types: list[str]
    score: float
    section: str = ""
    study_type: str = ""
    sample_size: int | None = None
    linked_pmid: str = ""

    @property
    def record_id(self) -> str:
        return f"{self.source}: {self.identifier}"


class Index:
    def __new__(cls, path: str | Path, readonly: bool = False):
        # Existing indexes keep their original format; compact indexes open transparently.
        if cls is Index and Path(path).is_file() and Path(path).stat().st_size:
            from .compact import CompactIndex, is_compact
            db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
            try:
                compact = is_compact(db)
            finally:
                db.close()
            if compact:
                return CompactIndex(path, readonly=readonly)
        return super().__new__(cls)

    def __init__(self, path: str | Path, readonly: bool = False):
        self.path = Path(path)
        if readonly:
            uri = self.path.resolve().as_uri() + "?mode=ro&immutable=1"
            self.db = sqlite3.connect(uri, uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path)
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY,
                    source TEXT NOT NULL,
                    identifier TEXT NOT NULL,
                    title TEXT NOT NULL,
                    year TEXT NOT NULL,
                    publication_types TEXT NOT NULL,
                    license TEXT NOT NULL,
                    UNIQUE(source, identifier)
                );
                CREATE TABLE IF NOT EXISTS passage_map (
                    passage_id INTEGER PRIMARY KEY,
                    doc_id INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS passage_map_doc ON passage_map(doc_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
                    text, title, doc_id UNINDEXED,
                    tokenize='porter unicode61'
                );
            """)

    def close(self):
        self.db.close()

    def add(self, docs: Iterable[Document]) -> int:
        count = 0
        with self.db:
            for d in docs:
                if d.source not in ("PMID", "PMCID"):
                    raise ValueError(f"unsupported source {d.source}")
                old = self.db.execute(
                    "SELECT id FROM documents WHERE source=? AND identifier=?",
                    (d.source, d.identifier),
                ).fetchone()
                if old:
                    raise ValueError(f"duplicate document {d.key}")
                cur = self.db.execute(
                    "INSERT INTO documents(source,identifier,title,year,publication_types,license) "
                    "VALUES (?,?,?,?,?,?)",
                    (d.source, d.identifier, d.title, d.year, json.dumps(d.publication_types), d.license),
                )
                for passage in passages(d):
                    pc = self.db.execute(
                        "INSERT INTO passages(text,title,doc_id) VALUES (?,?,?)",
                        (passage, d.title, cur.lastrowid),
                    )
                    self.db.execute(
                        "INSERT INTO passage_map(passage_id,doc_id) VALUES (?,?)",
                        (pc.lastrowid, cur.lastrowid),
                    )
                count += 1
        return count

    def search(self, question: str, limit: int = 40) -> list[Hit]:
        from .relevance import candidate_rows, rerank
        rows = candidate_rows(self, question, limit)
        hits = []
        for passage_id, rank in rows:
            r = self.db.execute(
                """
                SELECT d.source, d.identifier, d.title, p.text, d.year, d.publication_types
                FROM passages p JOIN passage_map m ON m.passage_id = p.rowid
                JOIN documents d ON d.id = m.doc_id
                WHERE p.rowid = ?
                """,
                (passage_id,),
            ).fetchone()
            hits.append(Hit(r[0], r[1], r[2], r[3], r[4], json.loads(r[5]), -float(rank)))
        return rerank(self, question, hits)

    def contains(self, key: str, excerpt: str) -> bool:
        source, _, identifier = key.partition(":")
        row = self.db.execute(
            "SELECT id, title FROM documents WHERE source=? AND identifier=?",
            (source, identifier),
        ).fetchone()
        if not row or not excerpt:
            return False
        if excerpt == row[1]:
            return True
        # Index stores sentence passages. Support excerpts spanning consecutive sentences.
        parts = [
            r[0] for r in self.db.execute(
                "SELECT text FROM passages WHERE doc_id=? ORDER BY rowid", (row[0],)
            )
        ]
        if any(excerpt in p for p in parts):
            return True
        return excerpt in " ".join(parts)
