from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .corpus import parse_pmc, parse_pubmed
from .index import Index
from .pipeline import run
from .validate import load_pmcids


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m spark", description="Offline NIH SPARK Task 2 pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("index", help="build or extend a local index from downloaded files")
    b.add_argument("--index", required=True)
    b.add_argument("--pubmed", nargs="*", default=[])
    b.add_argument("--pmc", nargs="*", default=[], help="PMC JATS XML files; adjacent matching .json metadata is used if present")
    b.add_argument("--pmcids", default="materials/Challenge_PMCIDs.txt")

    r = sub.add_parser("run", help="generate and validate responses offline")
    r.add_argument("--index", required=True)
    r.add_argument("--questions", required=True)
    r.add_argument("--output", required=True)
    r.add_argument("--team-id", required=True, help="identifier assigned by the challenge portal")
    r.add_argument("--submission-id", required=True)
    r.add_argument("--config", default=None)
    r.add_argument("--pmcids", required=True)
    r.add_argument("--identifier-field", choices=("record_id", "citation"), default=None,
                   help="override identifier_field from the configuration")

    from . import ingest
    ing = sub.add_parser("ingest", help="download and index the public corpus one shard at a time")
    ingest.add_arguments(ing)

    h = sub.add_parser("checksums", help="write SHA-256 checksums for freeze artifacts")
    h.add_argument("paths", nargs="+")
    h.add_argument("--output", required=True)

    args = p.parse_args(argv)
    if args.command == "ingest":
        return ingest.main(args)
    if args.command == "index":
        if not args.pubmed and not args.pmc:
            p.error("provide --pubmed and/or --pmc")
        allowed = load_pmcids(args.pmcids) if args.pmc else set()
        idx = Index(args.index)
        try:
            count = 0
            for path in args.pubmed:
                count += idx.add(parse_pubmed(path))
            for path in args.pmc:
                meta = Path(path).with_suffix(".json")
                doc = parse_pmc(path, allowed, meta if meta.exists() else None)
                if doc is not None:
                    count += idx.add([doc])
            print(f"Indexed {count} documents")
        finally:
            idx.close()
    elif args.command == "run":
        config = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else None
        if args.identifier_field:
            config = dict(config or {})
            config["identifier_field"] = args.identifier_field
        n = run(args.index, args.questions, args.output, args.team_id, args.submission_id,
                config, load_pmcids(args.pmcids))
        print(f"Wrote and validated {n} responses to {args.output}")
    elif args.command == "checksums":
        files = set()
        output = Path(args.output).resolve()
        for name in args.paths:
            path = Path(name)
            if not path.exists():
                p.error(f"path does not exist: {path}")
            candidates = path.rglob("*") if path.is_dir() else [path]
            for f in candidates:
                if f.is_file() and f.resolve() != output:
                    files.add(f)
        lines = []
        for f in sorted(files, key=str):
            digest = hashlib.sha256()
            with open(f, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            lines.append(f"{digest.hexdigest()}  {f}\n")
        Path(args.output).write_text("".join(lines), encoding="utf-8")
        print(f"Wrote checksums for {len(files)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
