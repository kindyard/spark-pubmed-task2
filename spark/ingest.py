"""Disk-bounded, resumable ingestion of the public challenge corpus."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import sqlite3
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .compact import CompactIndex, pmc_document, pubmed_documents
from .validate import load_pmcids

GIB = 1024 ** 3
MIB = 1024 ** 2
PUBMED_BASE = "https://ftp.ncbi.nlm.nih.gov/pubmed/.pubmed-spark/"
PMC_BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
ALLOWED_HOSTS = {"ftp.ncbi.nlm.nih.gov", "pmc-oa-opendata.s3.amazonaws.com"}
CHUNK = 256 * 1024
HEADROOM = 32 * MIB


class DiskLimit(RuntimeError):
    pass


class MissingObject(RuntimeError):
    pass


def check_url(url):
    p = urllib.parse.urlsplit(url)
    if p.scheme != "https" or p.hostname not in ALLOWED_HOSTS or p.username or p.password:
        raise ValueError(f"unsupported corpus URL: {url}")


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_url(url):
    check_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "SPARK-Task2-corpus-indexer/1.0"})
    return urllib.request.build_opener(SafeRedirect()).open(req, timeout=60)


def retry(fn):
    for attempt in range(3):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise MissingObject(str(e)) from e
            if e.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
        time.sleep(1 + attempt)


def fetch(url, limit=8 * MIB) -> bytes:
    def once():
        with open_url(url) as r:
            data = r.read(limit + 1)
            if len(data) > limit:
                raise ValueError(f"response exceeds {limit} bytes: {url}")
            expected = r.headers.get("Content-Length")
            if expected is not None and len(data) != int(expected):
                raise ConnectionError(f"incomplete response: {url}")
            return data
    return retry(once)


def usage(directory: Path) -> int:
    total = 0
    if not directory.exists():
        return 0
    for root, _, files in os.walk(directory):
        for name in files:
            p = Path(root) / name
            try:
                st = p.lstat()
            except FileNotFoundError:
                continue
            total += max(st.st_size, getattr(st, "st_blocks", 0) * 512)
    return total


class Guard:
    def __init__(self, directory, max_disk_gb, min_free_gb):
        if not math.isfinite(max_disk_gb) or max_disk_gb <= 0:
            raise ValueError("--max-disk-gb must be a positive finite number")
        if not math.isfinite(min_free_gb) or min_free_gb < 0:
            raise ValueError("--min-free-gb must be a non-negative finite number")
        self.directory = Path(directory)
        self.limit = int(max_disk_gb * GIB)
        self.min_free = int(min_free_gb * GIB)
        self.peak = 0

    def check(self, extra=0, reserve=0):
        used = usage(self.directory)
        self.peak = max(self.peak, used)
        free = shutil.disk_usage(self.directory).free
        if used + extra + reserve > self.limit:
            raise DiskLimit(
                f"disk limit would be exceeded: used={used}, requested={extra}, "
                f"reserve={reserve}, limit={self.limit} bytes"
            )
        if free - extra - reserve < self.min_free:
            raise DiskLimit(
                f"filesystem free space is too low: free={free}, requested={extra}, "
                f"minimum reserve={self.min_free} bytes"
            )
        return used


def atomic_json(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def list_pubmed():
    html = fetch(PUBMED_BASE).decode("utf-8")
    names = sorted(set(re.findall(r'href=["\'](pubmed\d+n\d+\.xml\.gz)["\']', html)))
    if not names:
        raise ValueError("no PubMed baseline files found in directory listing")
    return names


def pmc_versions(pmcid):
    params = urllib.parse.urlencode({"list-type": "2", "prefix": pmcid + ".", "delimiter": "/"})
    versions = []
    while True:
        root = ET.fromstring(fetch(PMC_BASE + "?" + params))
        ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for el in root.findall("s:CommonPrefixes/s:Prefix", ns):
            m = re.fullmatch(re.escape(pmcid) + r"\.(\d+)/", el.text or "")
            if m:
                versions.append(int(m.group(1)))
        truncated = root.findtext("s:IsTruncated", default="false", namespaces=ns)
        if truncated.lower() != "true":
            break
        token = root.findtext("s:NextContinuationToken", default="", namespaces=ns)
        if not token:
            raise ValueError(f"truncated S3 listing without continuation token for {pmcid}")
        params = urllib.parse.urlencode({
            "list-type": "2", "prefix": pmcid + ".", "delimiter": "/", "continuation-token": token
        })
    return sorted(versions)


def get_pmc(pmcid):
    """Return metadata and XML bytes for one preferred, non-retracted version."""
    versions = pmc_versions(pmcid)
    candidates = []
    for v in versions:
        prefix = f"{pmcid}.{v}/{pmcid}.{v}"
        try:
            raw = fetch(PMC_BASE + prefix + ".json")
        except MissingObject:
            continue
        md = json.loads(raw)
        if md.get("pmcid") != pmcid:
            raise ValueError(f"metadata mismatch for {pmcid}")
        if md.get("is_retracted"):
            return {"pmcid": pmcid, "skip": "retracted"}, b"", b""
        if md.get("xml_url"):
            candidates.append((not bool(md.get("is_manuscript")), v, prefix, raw, md))
    if not candidates:
        return {"pmcid": pmcid, "skip": "missing"}, b"", b""
    _, version, prefix, raw, md = max(candidates, key=lambda x: (x[0], x[1]))
    try:
        xml = fetch(PMC_BASE + prefix + ".xml", limit=32 * MIB)
    except MissingObject:
        return {"pmcid": pmcid, "skip": "missing"}, b"", b""
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(md["xml_url"]).query)
    expected = query.get("md5", [None])[0]
    if expected and hashlib.md5(xml).hexdigest() != expected:
        raise ValueError(f"PMC checksum mismatch for {pmcid}.{version}")
    return {
        "pmcid": pmcid, "version": version,
        "metadata_length": len(raw), "xml_length": len(xml),
    }, raw, xml


def write_record(f, header, metadata=b"", xml=b""):
    h = json.dumps(header, separators=(",", ":")).encode()
    f.write(struct.pack(">I", len(h)))
    f.write(h)
    f.write(metadata)
    f.write(xml)


def read_exact(f, n):
    data = f.read(n)
    if len(data) != n:
        raise ValueError("truncated temporary PMC shard")
    return data


def read_records(path):
    with open(path, "rb") as f:
        while True:
            size = f.read(4)
            if not size:
                return
            if len(size) != 4:
                raise ValueError("truncated temporary PMC shard")
            header = json.loads(read_exact(f, struct.unpack(">I", size)[0]))
            md = read_exact(f, header.get("metadata_length", 0))
            xml = read_exact(f, header.get("xml_length", 0))
            yield header, md, xml


class Ingester:
    def __init__(self, directory, max_disk_gb=15.0, min_free_gb=2.0,
                 pmcids=None, pmc_shard_size=50, workers=4, batch_size=250):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.guard = Guard(self.directory, max_disk_gb, min_free_gb)
        self.index_path = self.directory / "index.sqlite"
        self.state_path = self.directory / "ingest-state.json"
        self.tmp = self.directory / ".ingest-tmp"
        self.allowed = set(pmcids or [])
        if pmc_shard_size < 1 or workers < 1 or batch_size < 1:
            raise ValueError("shard size, workers, and batch size must be positive")
        self.pmc_shard_size = pmc_shard_size
        self.workers = workers
        self.batch_size = batch_size
        self.idx = None
        self.owns_index = False

    def save_state(self, status, message=""):
        completed = {}
        partial = {}
        documents = 0
        if self.idx is not None:
            documents = self.idx.count()
            for shard, source, st, indexed, skipped, raw, sha in self.idx.db.execute(
                "SELECT shard,source,status,indexed,skipped,raw_bytes,sha256 FROM shards ORDER BY rowid"
            ):
                item = {"source": source, "indexed": indexed, "skipped": skipped,
                        "raw_bytes": raw, "sha256": sha}
                (completed if st == "complete" else partial)[shard] = item
        skipped_articles = []
        if self.idx is not None:
            for (value,) in self.idx.db.execute(
                "SELECT value FROM settings WHERE key LIKE 'skipped:%' ORDER BY key"
            ):
                skipped_articles.extend(
                    {"pmcid": pmcid, "reason": reason} for pmcid, reason in json.loads(value)
                )
        used = usage(self.directory)
        self.guard.peak = max(self.guard.peak, used)
        state = {
            "version": 1,
            "index": self.index_path.name,
            "status": status,
            "message": message,
            "documents": documents,
            "max_disk_bytes": self.guard.limit,
            "peak_disk_bytes": max(self.guard.peak, getattr(self, "previous_peak", 0)),
            "completed": completed,
            "partial": partial,
            "skipped_articles": skipped_articles,
        }
        atomic_json(self.state_path, state)
        return state

    def setting(self, key, value):
        row = self.idx.db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        value = str(value)
        if row is None:
            with self.idx.db:
                self.idx.db.execute("INSERT INTO settings(key,value) VALUES (?,?)", (key, value))
        elif row[0] != value:
            raise ValueError(f"incompatible resume setting {key}: stored {row[0]}, requested {value}")

    def clean_tmp(self):
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.tmp.mkdir()

    def download_pubmed(self, name, path):
        url = PUBMED_BASE + name
        checksum = fetch(url + ".md5", limit=4096).decode("ascii")
        m = re.search(r"\b([a-fA-F0-9]{32})\b", checksum)
        if not m:
            raise ValueError(f"invalid checksum file for {name}")
        expected = m.group(1).lower()

        def once():
            path.unlink(missing_ok=True)
            md5 = hashlib.md5()
            try:
                with open_url(url) as r, open(path, "wb") as f:
                    length = r.headers.get("Content-Length")
                    if length is not None:
                        self.guard.check(int(length), HEADROOM)
                    written = 0
                    while True:
                        chunk = r.read(CHUNK)
                        if not chunk:
                            break
                        # Flush before measuring so the guard sees all downloaded bytes.
                        self.guard.check(len(chunk) + 4096, HEADROOM)
                        f.write(chunk)
                        f.flush()
                        md5.update(chunk)
                        written += len(chunk)
                    if length is not None and written != int(length):
                        raise ConnectionError(f"incomplete download: {name}")
                if md5.hexdigest() != expected:
                    raise ValueError(f"PubMed checksum mismatch for {name}")
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        retry(once)

    def download_pmc(self, ids, path):
        self.guard.check(0, HEADROOM)
        with open(path, "wb") as f, ThreadPoolExecutor(max_workers=self.workers) as pool:
            # Bound queued work and memory; write all articles into one shard file.
            for start in range(0, len(ids), self.workers):
                group = ids[start:start + self.workers]
                for header, md, xml in pool.map(get_pmc, group):
                    f.flush()
                    self.guard.check(len(md) + len(xml) + 8192, HEADROOM)
                    write_record(f, header, md, xml)
                f.flush()

    def pmc_documents(self, path, skips):
        xml_path = self.tmp / "article.xml"
        md_path = self.tmp / "article.json"
        try:
            for header, md, xml in read_records(path):
                pmcid = header["pmcid"]
                if pmcid not in self.allowed:
                    raise ValueError(f"{pmcid} is not in the challenge corpus")
                if "skip" in header:
                    skips.append((pmcid, header["skip"]))
                    continue
                self.guard.check(len(md) + len(xml) + 8192, HEADROOM)
                xml_path.write_bytes(xml)
                md_path.write_bytes(md)
                try:
                    d = pmc_document(xml_path, {pmcid}, md_path)
                finally:
                    xml_path.unlink(missing_ok=True)
                    md_path.unlink(missing_ok=True)
                if d is None:
                    skips.append((pmcid, "no body or retracted"))
                else:
                    yield d
        finally:
            xml_path.unlink(missing_ok=True)
            md_path.unlink(missing_ok=True)

    def constrain_db(self):
        db = self.idx.db
        page_size = db.execute("PRAGMA page_size").fetchone()[0]
        current = db.execute("PRAGMA page_count").fetchone()[0]
        used = self.guard.check(0, HEADROOM)
        free = shutil.disk_usage(self.directory).free
        available = min(
            self.guard.limit - used - HEADROOM,
            free - self.guard.min_free - HEADROOM,
        )
        # Reserve half of the remaining allowance for rollback-journal overhead.
        growth_pages = max(0, available // (2 * page_size))
        db.execute(f"PRAGMA max_page_count={current + growth_pages}")

    def process(self, shard, source, payload):
        row = self.idx.db.execute("SELECT status FROM shards WHERE shard=?", (shard,)).fetchone()
        if row and row[0] == "complete":
            return False
        self.guard.check(0, HEADROOM)
        with self.idx.db:
            self.idx.db.execute(
                "INSERT OR IGNORE INTO shards(shard,source,status) VALUES (?,?,'partial')",
                (shard, source),
            )
        path = self.tmp / (shard if source == "PMID" else "pmc-shard.bin")
        docs = None
        try:
            if source == "PMID":
                self.download_pubmed(payload, path)
            else:
                self.download_pmc(payload, path)
            self.guard.check()
            digest = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(CHUNK), b""):
                    digest.update(chunk)
            raw_bytes = path.stat().st_size
            with self.idx.db:
                self.idx.db.execute(
                    "UPDATE shards SET raw_bytes=?,sha256=? WHERE shard=?",
                    (raw_bytes, digest.hexdigest(), shard),
                )
            skips = []
            docs = pubmed_documents(path) if source == "PMID" else self.pmc_documents(path, skips)
            batch = []
            for d in docs:
                batch.append(d)
                if len(batch) >= self.batch_size:
                    self.constrain_db()
                    self.idx.add(batch, shard=shard)
                    batch.clear()
                    self.guard.check()
            if batch:
                self.constrain_db()
                self.idx.add(batch, shard=shard)
            if hasattr(docs, "close"):
                docs.close()
            docs = None
            # Delete raw data before marking the shard complete.
            path.unlink(missing_ok=True)
            with self.idx.db:
                if skips:
                    self.idx.db.execute(
                        "INSERT OR REPLACE INTO settings(key,value) VALUES (?,?)",
                        ("skipped:" + shard, json.dumps(skips)),
                    )
                    self.idx.db.execute(
                        "UPDATE shards SET skipped=skipped+? WHERE shard=?", (len(skips), shard)
                    )
                self.idx.db.execute("UPDATE shards SET status='complete' WHERE shard=?", (shard,))
        finally:
            if docs is not None and hasattr(docs, "close"):
                docs.close()
            path.unlink(missing_ok=True)
        self.save_state("running")
        return True

    def run(self, pubmed=(), pmc=()):
        lock_path = self.directory / ".ingest.lock"
        with open(lock_path, "a+b") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise RuntimeError(f"another ingestion process is using {self.directory}") from e
            try:
                self.clean_tmp()
                if self.state_path.exists():
                    try:
                        self.previous_peak = int(json.loads(self.state_path.read_text()).get("peak_disk_bytes", 0))
                    except (ValueError, OSError):
                        self.previous_peak = 0
                self.guard.check(0, HEADROOM)
                self.idx = CompactIndex(self.index_path)
                self.owns_index = True
                self.setting("format", "compact-v1")
                pmc = list(pmc)
                if pmc:
                    unknown = set(pmc) - self.allowed
                    if unknown:
                        raise ValueError(f"PMCIDs outside challenge corpus: {sorted(unknown)[:5]}")
                    self.setting("pmc_shard_size", self.pmc_shard_size)
                self.save_state("running")
                for name in pubmed:
                    if not re.fullmatch(r"pubmed\d+n\d+\.xml\.gz", name):
                        raise ValueError(f"invalid PubMed shard name: {name}")
                    if self.process(name, "PMID", name):
                        print(f"Completed {name}; documents={self.idx.count()}", file=sys.stderr, flush=True)
                for start in range(0, len(pmc), self.pmc_shard_size):
                    group = pmc[start:start + self.pmc_shard_size]
                    identity = hashlib.sha256("\n".join(group).encode()).hexdigest()[:20]
                    shard = "pmc-" + identity
                    if self.process(shard, "PMCID", group):
                        print(f"Completed {shard}; documents={self.idx.count()}", file=sys.stderr, flush=True)
                self.guard.check()
                return self.save_state("complete")
            except DiskLimit as e:
                self.clean_tmp()
                if self.idx is not None:
                    self.save_state("halted", str(e))
                elif self.state_path.exists():
                    state = json.loads(self.state_path.read_text(encoding="utf-8"))
                    state.update(status="halted", message=str(e), max_disk_bytes=self.guard.limit)
                    atomic_json(self.state_path, state)
                raise
            except sqlite3.OperationalError as e:
                self.clean_tmp()
                if "full" in str(e).lower():
                    if self.idx is not None:
                        self.save_state("halted", str(e))
                    raise DiskLimit(str(e)) from e
                if self.idx is not None:
                    self.save_state("failed", str(e))
                raise
            except BaseException as e:
                self.clean_tmp()
                if self.idx is not None:
                    status = "interrupted" if isinstance(e, (KeyboardInterrupt, SystemExit)) else "failed"
                    self.save_state(status, str(e))
                raise
            finally:
                if self.idx is not None:
                    self.idx.close()
                    self.idx = None
                if self.tmp.exists():
                    shutil.rmtree(self.tmp)
                if self.index_path.exists() and self.owns_index:
                    os.chmod(self.index_path, 0o644)
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def add_arguments(p):
    p.add_argument("--output-dir", required=True, help="dedicated directory for index, checkpoints, and temporary shards")
    p.add_argument("--pubmed", nargs="+", default=[], metavar="FILE",
                   help="PubMed baseline filenames, or 'all'")
    p.add_argument("--pmc", action="store_true", help="ingest PMC articles from the challenge ID list")
    p.add_argument("--pmcids", default="materials/Challenge_PMCIDs.txt")
    p.add_argument("--pmc-limit", type=int, default=None)
    p.add_argument("--pmc-offset", type=int, default=0)
    p.add_argument("--pmc-sample", action="store_true", help="spread --pmc-limit articles evenly across the ID list")
    p.add_argument("--pmc-shard-size", type=int, default=50)
    p.add_argument("--workers", type=int, default=4, help="parallel requests within one PMC shard")
    p.add_argument("--test", action="store_true", help="test mode: default disk limit 1 GiB, maximum 2 GiB")
    p.add_argument("--max-disk-gb", type=float, default=None, help="disk limit in GiB; default 15, or 1 with --test")
    p.add_argument("--min-free-gb", type=float, default=2.0, help="filesystem space to leave free")


def main(args):
    if not args.pubmed and not args.pmc:
        raise ValueError("provide --pubmed and/or --pmc")
    limit = args.max_disk_gb if args.max_disk_gb is not None else (1.0 if args.test else 15.0)
    if args.test and limit > 2:
        raise ValueError("test mode cannot exceed 2 GiB")
    if args.pmc_offset < 0 or (args.pmc_limit is not None and args.pmc_limit < 0):
        raise ValueError("PMC offset and limit must be non-negative")
    if args.workers > 16 or args.pmc_shard_size > 500:
        raise ValueError("use at most 16 workers and 500 PMC articles per shard")
    allowed = load_pmcids(args.pmcids) if args.pmc else set()
    selected = []
    if args.pmc:
        with open(args.pmcids, encoding="utf-8") as f:
            ordered = list(dict.fromkeys(line.strip() for line in f if line.strip()))
        ordered = ordered[args.pmc_offset:]
        if args.pmc_sample and args.pmc_limit is not None and args.pmc_limit < len(ordered):
            selected = [ordered[i * len(ordered) // args.pmc_limit] for i in range(args.pmc_limit)]
        elif args.pmc_limit is not None:
            selected = ordered[:args.pmc_limit]
        else:
            selected = ordered
    try:
        pubmed = list_pubmed() if args.pubmed == ["all"] else args.pubmed
        ing = Ingester(args.output_dir, limit, args.min_free_gb, allowed,
                       args.pmc_shard_size, args.workers)
        old_handler = signal.getsignal(signal.SIGTERM)

        def terminate(signum, frame):
            raise KeyboardInterrupt("terminated")

        signal.signal(signal.SIGTERM, terminate)
        try:
            state = ing.run(pubmed, selected)
        finally:
            signal.signal(signal.SIGTERM, old_handler)
    except DiskLimit as e:
        print(f"Ingestion halted: {e}. Rerun the same command to resume.", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("Ingestion interrupted. Rerun the same command to resume.", file=sys.stderr)
        return 130
    print(json.dumps({
        "status": state["status"], "documents": state["documents"],
        "completed_shards": len(state["completed"]),
        "index": str(Path(args.output_dir) / "index.sqlite"),
        "peak_disk_bytes": state["peak_disk_bytes"],
    }))
    return 0
