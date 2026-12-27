"""Streaming parsers for local PubMed baseline XML and PMC JATS XML."""
from __future__ import annotations

import gzip
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

PREPRINT_UI = "D000076942"


@dataclass
class Document:
    source: str  # "PMID" or "PMCID"
    identifier: str
    title: str
    text: str
    year: str = ""
    publication_types: list[str] = field(default_factory=list)
    license: str = ""

    @property
    def key(self) -> str:
        return f"{self.source}:{self.identifier}"

    @property
    def record_id(self) -> str:
        return f"{self.source}: {self.identifier}"


def _text(el) -> str:
    if el is None:
        return ""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _open(path):
    path = Path(path)
    return gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")


def parse_pubmed(path: str | Path) -> Iterator[Document]:
    """Yield PubMed titles and abstracts, skipping preprints."""
    with _open(path) as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag != "PubmedArticle":
                if el.tag == "PubmedBookArticle":
                    el.clear()
                continue
            citation = el.find("MedlineCitation")
            if citation is not None:
                article = citation.find("Article")
                pmid = (citation.findtext("PMID") or "").strip()
                if article is not None and pmid.isdigit():
                    types = article.findall("./PublicationTypeList/PublicationType")
                    type_names = [_text(t) for t in types]
                    is_preprint = any(
                        t.get("UI") == PREPRINT_UI or _text(t).lower() == "preprint" for t in types
                    )
                    if not is_preprint:
                        title = _text(article.find("ArticleTitle"))
                        abstract = " ".join(
                            _text(a) for a in article.findall("./Abstract/AbstractText") if _text(a)
                        )
                        year = (
                            article.findtext("./Journal/JournalIssue/PubDate/Year")
                            or article.findtext("./ArticleDate/Year")
                            or ""
                        )
                        if not year:
                            md = article.findtext("./Journal/JournalIssue/PubDate/MedlineDate") or ""
                            m = re.search(r"\d{4}", md)
                            year = m.group(0) if m else ""
                        if title or abstract:
                            yield Document("PMID", pmid, title, abstract, year, type_names)
            el.clear()


def parse_pmc(path: str | Path, allowed: set[str], metadata_path: str | Path | None = None) -> Document | None:
    """Parse PMC full-text body. Abstracts are cited through PubMed instead (SOP p. 10)."""
    root = ET.parse(path).getroot()
    meta = root.find("./front/article-meta")
    if meta is None:
        raise ValueError(f"{path}: missing article-meta")
    pmcid = ""
    for a in meta.findall("article-id"):
        if a.get("pub-id-type") in ("pmc", "pmcid", "pmc-id"):
            value = (a.text or "").strip()
            if value:
                pmcid = value if value.startswith("PMC") else "PMC" + value
                break
    if not pmcid:
        m = re.match(r"(PMC\d+)(?:\.\d+)?\.xml", Path(path).name)
        if m:
            pmcid = m.group(1)
    if pmcid not in allowed:
        raise ValueError(f"{path}: {pmcid or 'unknown PMCID'} is not in the challenge corpus")

    license_code = ""
    if metadata_path:
        md = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        if md.get("pmcid") != pmcid:
            raise ValueError(f"{metadata_path}: metadata does not match {pmcid}")
        if md.get("is_retracted"):
            return None
        license_code = md.get("license_code") or ""

    body = root.find("body")
    if body is None:
        return None
    # Remove bibliographic citation markers while retaining surrounding source text.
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
    paragraphs = []

    def walk(node):
        if node.tag in ("ref-list", "supplementary-material"):
            return
        if node.tag in ("p", "td", "th"):
            value = _text(node)
            if value:
                paragraphs.append(value)
            return
        for child in node:
            walk(child)
    walk(body)
    title = _text(meta.find("./title-group/article-title"))
    year = meta.findtext("./pub-date/year") or ""
    article_type = root.get("article-type") or ""
    return Document(
        "PMCID", pmcid, title, "\n".join(paragraphs), year,
        [article_type] if article_type else [], license_code,
    )


ABBREVIATIONS = (
    "et al.", "e.g.", "i.e.", "vs.", "fig.", "figs.", "dr.", "mr.", "ms.",
    "no.", "approx.", "cf.", "u.s.", "u.k.",
)


def split_sentences(text: str) -> list[str]:
    result = []
    for paragraph in text.splitlines():
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        start = 0
        for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9])", paragraph):
            candidate = paragraph[start:m.start()]
            if candidate.lower().endswith(ABBREVIATIONS):
                continue
            result.append(candidate.strip())
            start = m.end()
        tail = paragraph[start:].strip()
        if tail:
            result.append(tail)
    return result


def passages(doc: Document) -> Iterable[str]:
    """Store individual sentences so generated citations quote verbatim source text."""
    if doc.text:
        yield from split_sentences(doc.text)
    elif doc.title:
        yield doc.title
