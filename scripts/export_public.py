#!/usr/bin/env python3
"""Copy only public source files into a new directory for publication."""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

EXCLUDED_HASHES = {'e2a8c2bfe1cc4229c21a04470609e732f8d2eff9a3253c5584b603f8756ed14b', '72f9422816689daf2b2c7f349f1717ba52198a0a2cd17ef74c6e67ae8aedaf32'}
SECRET = re.compile(
    r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
    r"AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
    r"sk-[A-Za-z0-9_-]{32,})"
)
ROOT = Path(__file__).resolve().parents[1]
FILES = ("LICENSE", "README.md", "benchmarks/retrieval.json", "Dockerfile", ".dockerignore", ".gitignore", "config.json",
         ".github/workflows/ci-docker.yml")
DIRS = ("spark", "tests", "scripts")


def public_files():
    files = [ROOT / name for name in FILES]
    for directory in DIRS:
        files.extend(p for p in (ROOT / directory).rglob("*.py") if "__pycache__" not in p.parts)
    private = {"materials", "extracted", "corpus-data", "submissions", ".git"}
    for f in files:
        rel = f.relative_to(ROOT)
        if any(part in private for part in rel.parts):
            raise ValueError(f"private directory cannot be exported: {rel}")
        if any(parent.is_symlink() for parent in f.parents if parent != ROOT and ROOT in parent.parents):
            raise ValueError(f"symlinked directory cannot be exported: {rel}")
        if f.name == "SPEC-SUMMARY.md" or f.name.startswith(("Challenge_PMCIDs", "PM_PMC_", "PM-PMC-")):
            raise ValueError(f"private challenge file cannot be exported: {rel}")
    return sorted(files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", help="new or empty directory")
    args = p.parse_args()
    dest = Path(args.destination).resolve()
    if dest == ROOT or ROOT in dest.parents:
        p.error("destination must be outside the project directory")
    if dest.exists() and any(dest.iterdir()):
        p.error("destination must be empty")
    files = public_files()
    import hashlib
    for f in files:
        if f.is_symlink() or not f.is_file():
            p.error(f"missing or unsupported file: {f}")
        text = f.read_text(encoding="utf-8")
        words = re.findall(r"[a-z0-9]+", text.lower())
        pairs = {" ".join(words[i:i + 2]) for i in range(len(words) - 1)}
        pairs.update(words)
        excluded = any(
            hashlib.sha256(pair.encode()).hexdigest() in EXCLUDED_HASHES for pair in pairs
        )
        if excluded or ("INTERNAL " + "DRAFT") in text:
            p.error(f"private or excluded content found in {f.relative_to(ROOT)}")
        if SECRET.search(text):
            p.error(f"possible secret found in {f.relative_to(ROOT)}")
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        for directory in ("materials", "extracted", "corpus-data"):
            source = ROOT / directory
            if source.is_dir():
                for private_file in source.rglob("*"):
                    if "retrieval-baseline" in private_file.relative_to(ROOT).parts:
                        continue  # Local backup of source code, not challenge data.
                    if private_file.is_file() and f.stat().st_size > 0 and private_file.stat().st_size == f.stat().st_size:
                        if hashlib.sha256(private_file.read_bytes()).hexdigest() == digest:
                            p.error(f"copy of private file cannot be exported: {f.relative_to(ROOT)}")
    for f in files:
        target = dest / f.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
    print(f"Exported {len(files)} public files to {dest}")


if __name__ == "__main__":
    main()
