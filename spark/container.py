"""Offline container entrypoint. Corpus acquisition is a separate, pre-deployment step."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .offline import offline

ALLOWED = {"run", "validate", "checksums", "prepare-smoke", "smoke"}


def prepare(directory: Path):
    from .compact import CompactIndex
    from .corpus import Document

    directory.mkdir(parents=True, exist_ok=True)
    db = directory / "index.sqlite"
    if db.exists():
        raise FileExistsError(f"{db} already exists")
    idx = CompactIndex(db)
    try:
        idx.add([
            Document("PMID", "101", "Vitamin D supplementation and fractures",
                     "Vitamin D supplementation reduced fractures in older adults.",
                     "2020", ["Randomized Controlled Trial"]),
            Document("PMID", "102", "Vitamin D supplementation and fractures",
                     "Vitamin D supplementation showed no significant effect on fractures in older adults.",
                     "2022", ["Observational Study"]),
            Document("PMCID", "PMC176545", "Calcium intake and bone density",
                     "Calcium intake increased bone density in older adults.",
                     "2021", ["research-article"]),
        ])
    finally:
        idx.close()
    questions = [
        {"info_need_id": "smoke1", "info_need": "How does vitamin D supplementation affect fractures?"},
        {"info_need_id": "smoke2", "info_need": "How does calcium intake affect bone density?"},
        {"info_need_id": "smoke3", "info_need": "What causes mitochondrial dysfunction in zebrafish?"},
    ]
    (directory / "questions.jsonl").write_text(
        "".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8"
    )
    (directory / "pmcids.txt").write_text("PMC176545\n", encoding="utf-8")
    for p in directory.iterdir():
        if p.is_file():
            os.chmod(p, 0o644)


def smoke():
    from .index import Index
    from .pipeline import run
    from .validate import validate_file

    with tempfile.TemporaryDirectory(prefix="spark-smoke-") as tmp:
        d = Path(tmp)
        prepare(d)
        config_path = Path(__file__).resolve().parents[1] / "config.json"
        base = json.loads(config_path.read_text(encoding="utf-8"))
        for field in ("record_id", "citation"):
            cfg = dict(base, identifier_field=field)
            out = d / f"{field}.jsonl"
            run(d / "index.sqlite", d / "questions.jsonl", out, "smoke", "smoke", cfg, {"PMC176545"})
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            assert len(rows) == 3
            assert {r[field] for r in rows[0]["references"]} == {"PMID: 101", "PMID: 102"}
            assert "reported:" in rows[0]["response_str"]
            assert rows[1]["references"][0][field] == "PMCID: PMC176545"
            assert rows[2]["response_str"] == "Unanswerable"
            idx = Index(d / "index.sqlite", readonly=True)
            try:
                report = validate_file(out, strict=True, evidence=idx.contains, identifier_field=field)
                if not report.ok:
                    raise RuntimeError("\n".join(report.errors))
            finally:
                idx.close()
    print("Offline smoke test passed for record_id and citation.")
    return 0


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args in (["--help"], ["-h"]):
        print("Offline SPARK Task 2 container.")
        print("Commands: run, validate, checksums, smoke, prepare-smoke --directory PATH")
        print("Use 'run --help' for inference options. Mount a prebuilt index; no network access is used.")
        return 0
    command = args[0]
    if command not in ALLOWED:
        print(f"Command '{command}' is not available in the offline container.", file=sys.stderr)
        return 2
    with offline():
        if command == "smoke":
            return smoke()
        if command == "prepare-smoke":
            p = argparse.ArgumentParser(prog="prepare-smoke")
            p.add_argument("--directory", required=True)
            a = p.parse_args(args[1:])
            prepare(Path(a.directory))
            return 0
        if command == "validate":
            from .validate import main as validate
            return validate(args[1:])
        if command == "run" and "--config" not in args and not any(a.startswith("--config=") for a in args):
            args += ["--config", str(Path(__file__).resolve().parents[1] / "config.json")]
        from .__main__ import main as cli
        return cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
