#!/usr/bin/env python3
"""Measure compact indexes and project the full challenge corpus size."""
from __future__ import annotations

import argparse
import json
import sqlite3
import zlib
from collections import Counter
from pathlib import Path


def measure(directory):
    directory = Path(directory)
    path = directory / "index.sqlite"
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        counts = Counter()
        years = Counter()
        empty = Counter()
        for (payload,) in db.execute("SELECT payload FROM blocks ORDER BY id"):
            for d in json.loads(zlib.decompress(payload)):
                counts[d["source"]] += 1
                years[d["year"]] += 1
                if not d["passages"]:
                    empty[d["source"]] += 1
        total = sum(counts.values())
        size = path.stat().st_size
        state = json.loads((directory / "ingest-state.json").read_text())
        compressed = db.execute("SELECT coalesce(sum(length(payload)),0) FROM blocks").fetchone()[0]
        return {
            "directory": str(directory),
            "documents": total,
            "sources": dict(counts),
            "index_bytes": size,
            "bytes_per_article": round(size / total, 2) if total else None,
            "compressed_evidence_bytes": compressed,
            "documents_without_passages": dict(empty),
            "most_common_years": years.most_common(3),
            "peak_disk_bytes": state["peak_disk_bytes"],
            "temporary_files_remaining": (directory / ".ingest-tmp").exists(),
            "skipped_articles": state.get("skipped_articles", []),
        }
    finally:
        db.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pubmed", nargs="+", required=True)
    p.add_argument("--pmc", required=True)
    p.add_argument("--pubmed-shards", type=int, default=1306)
    p.add_argument("--pmc-count", type=int, default=532184)
    p.add_argument("--output")
    a = p.parse_args()
    pubmed = [measure(d) for d in a.pubmed]
    pmc = measure(a.pmc)
    # PubMed baseline files contain approximately 30,000 records each.
    pubmed_count = a.pubmed_shards * 30000
    mean = sum(x["index_bytes"] for x in pubmed) / sum(x["documents"] for x in pubmed)
    largest = max(x["bytes_per_article"] for x in pubmed)
    pmc_bytes = pmc["index_bytes"] / pmc["documents"] * a.pmc_count
    projected = mean * pubmed_count + pmc_bytes
    conservative = largest * pubmed_count + pmc_bytes
    result = {
        "pubmed": pubmed,
        "pmc": pmc,
        "assumptions": {
            "pubmed_shards": a.pubmed_shards,
            "estimated_pubmed_records": pubmed_count,
            "pmc_articles": a.pmc_count,
        },
        "projection": {
            "mean_pubmed_bytes_per_article": round(mean, 2),
            "pmc_bytes": round(pmc_bytes),
            "mean_total_bytes": round(projected),
            "mean_total_gib": round(projected / 1024**3, 2),
            "largest_sample_total_bytes": round(conservative),
            "largest_sample_total_gib": round(conservative / 1024**3, 2),
            "with_25_percent_margin_gib": round(conservative * 1.25 / 1024**3, 2),
        },
    }
    text = json.dumps(result, indent=2) + "\n"
    if a.output:
        Path(a.output).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
