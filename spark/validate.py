"""Offline validator for Task 2 JSONL submissions.

This is a local checker derived from the supplied documents and sample.
It does not replace NIH's official validation script.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

PLACEHOLDER = "text excerpt not included in this demo response"
MAX_RECORDS = 1000
META_KEYS = ("team_id", "submission_id", "info_need_id", "info_need")
TOP_KEYS = {"metadata", "response_str", "sentences", "references"}
CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
REF_HEADER = re.compile(r"(?:^|\n)[ \t]*References:?[ \t]*(?:\n|$)")
ID_PART = re.compile(r"(PMID)\s*:\s*(\d+)|(PMCID)\s*:\s*(PMC\d+|\d+)")


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    records: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def _nonempty(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def parse_identifier(value: str) -> dict[str, str] | None:
    """Parse 'PMID: 123, PMCID: PMC456.' into canonical identifiers."""
    if not isinstance(value, str):
        return None
    s = value.strip()
    if s.endswith("."):
        s = s[:-1].rstrip()
    if re.fullmatch(r"PMC\d+", s):
        return {"PMCID": s}
    result: dict[str, str] = {}
    for part in s.split(","):
        m = ID_PART.fullmatch(part.strip())
        if not m:
            return None
        if m.group(1):
            key, val = "PMID", m.group(2)
        else:
            key, val = "PMCID", m.group(4)
            if not val.startswith("PMC"):
                val = "PMC" + val
        if key in result:
            return None
        result[key] = val
    return result or None


def load_pmcids(path: str | Path) -> set[str]:
    ids = set()
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            value = line.strip()
            if not re.fullmatch(r"PMC\d+", value):
                raise ValueError(f"{path}:{n}: invalid PMCID {value!r}")
            ids.add(value)
    return ids


def _pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _bad_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def loads(text: str):
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=_bad_constant)


def normalize(text: str) -> str:
    text = CITE_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([.,;:!?])", r"\1", text)


def validate_record(
    rec,
    report: Report,
    where: str = "record",
    *,
    strict: bool = False,
    pmcids: set[str] | None = None,
    evidence: Callable[[str, str], bool] | None = None,
) -> None:
    def err(msg):
        report.errors.append(f"{where}: {msg}")

    def soft(msg):
        (report.errors if strict else report.warnings).append(f"{where}: {msg}")

    if not isinstance(rec, dict):
        err("record must be a JSON object")
        return

    meta = rec.get("metadata")
    if not isinstance(meta, dict):
        err("metadata must be an object")
    else:
        for k in META_KEYS:
            if not _nonempty(meta.get(k)):
                err(f"metadata.{k} must be a non-empty string")
        extra = set(meta) - set(META_KEYS)
        if extra:
            err(f"unknown metadata fields: {sorted(extra)}")

    response = rec.get("response_str")
    if not _nonempty(response):
        err("response_str must be a non-empty string")
        return

    if response == "Unanswerable":
        extra = set(rec) - TOP_KEYS
        if extra:
            err(f"unknown top-level fields: {sorted(extra)}")
        for k in ("sentences", "references"):
            if k in rec and rec[k] != []:
                err(f"Unanswerable record must not contain {k}")
        return

    missing = TOP_KEYS - set(rec)
    extra = set(rec) - TOP_KEYS
    if missing:
        err(f"missing top-level fields: {sorted(missing)}")
    if extra:
        err(f"unknown top-level fields: {sorted(extra)}")
    if missing:
        return

    sentences, refs = rec["sentences"], rec["references"]
    if not isinstance(sentences, list) or not sentences:
        err("sentences must be a non-empty array")
        return
    if not isinstance(refs, list) or not refs:
        err("references must be a non-empty array")
        return

    header = REF_HEADER.search(response)
    if not header:
        err("response_str must contain a References section")
        body, ref_section = response, ""
    else:
        body, ref_section = response[: header.start()], response[header.end() :]

    ref_map = {}
    for i, ref in enumerate(refs, 1):
        label = f"references[{i - 1}]"
        if not isinstance(ref, dict):
            err(f"{label} must be an object")
            continue
        rid = ref.get("reference_id")
        if not _nonempty(rid) or not re.fullmatch(r"[1-9]\d*", rid):
            err(f"{label}.reference_id must be a positive integer string")
            continue
        if rid in ref_map:
            err(f"duplicate reference_id {rid}")
        ref_map[rid] = ref
        if rid != str(i):
            err(f"{label}.reference_id should be {i}")

        id_fields = [k for k in ("record_id", "citation") if k in ref]
        unknown = set(ref) - {"reference_id", "ref_excerpt", "record_id", "citation"}
        if unknown:
            err(f"{label} has unknown fields: {sorted(unknown)}")
        if len(id_fields) != 1:
            err(f"{label} must contain exactly one of record_id (sample) or citation (Task 2 PDF)")
            continue
        ids = parse_identifier(ref[id_fields[0]])
        excerpt = ref.get("ref_excerpt")
        if not _nonempty(excerpt):
            err(f"{label}.ref_excerpt must be a non-empty string")
        elif excerpt.strip() == PLACEHOLDER:
            soft(f"{label} contains the demo placeholder instead of evidence")
        if ids is None:
            err(f"{label}.{id_fields[0]} is not a valid PMID/PMCID identifier")
            continue
        if pmcids is not None and "PMCID" in ids and ids["PMCID"] not in pmcids:
            soft(f"{label}: {ids['PMCID']} is not in Challenge_PMCIDs.txt")

        entries = list(re.finditer(r"(?m)^[ \t]*\[(\d+)\][ \t]*(.*)$", ref_section))
        matching = [m.group(2) for m in entries if m.group(1) == rid]
        if header:
            if len(matching) != 1:
                err(f"References section must contain exactly one entry [{rid}]")
            else:
                entry = matching[0]
                for key, val in ids.items():
                    if key == "PMID":
                        found = re.search(rf"\bPMID\s*:\s*{val}\b", entry)
                    else:
                        num = val[3:]
                        found = re.search(rf"\bPMCID\s*:\s*(?:PMC)?{num}\b", entry)
                    if not found:
                        err(f"References entry [{rid}] does not match {key} {val}")
        if evidence is not None and _nonempty(excerpt):
            # The SOP permits a combined identifier in the sample; try each listed source.
            candidates = [f"{k}:{v}" for k, v in ids.items()]
            if not any(evidence(c, excerpt) for c in candidates):
                err(f"{label}: excerpt not found in the indexed source")

    if header:
        listed = re.findall(r"(?m)^[ \t]*\[(\d+)\]", ref_section)
        for rid in listed:
            if rid not in ref_map:
                err(f"References section lists undefined reference [{rid}]")

    inline = []
    for m in CITE_RE.finditer(body):
        inline.extend(x.strip() for x in m.group(1).split(","))
    remainder = CITE_RE.sub("", body)
    if "[" in remainder or "]" in remainder:
        soft("response body contains square brackets that are not citations")
    for rid in inline:
        if rid not in ref_map:
            err(f"inline citation [{rid}] has no reference")

    first_seen = list(dict.fromkeys(inline))
    if first_seen != [str(i) for i in range(1, len(first_seen) + 1)]:
        err("inline citations must be numbered sequentially from [1] in order of first appearance")

    used = set(inline)
    sentence_texts = []
    for i, item in enumerate(sentences, 1):
        key = f"sentence{i}"
        if not isinstance(item, dict) or set(item) != {key}:
            err(f"sentences[{i - 1}] must be an object with the single key {key}")
            continue
        sent = item[key]
        if not isinstance(sent, dict) or set(sent) != {"text", "supported_citations"}:
            err(f"{key} must contain text and supported_citations")
            continue
        text, cites = sent["text"], sent["supported_citations"]
        if not _nonempty(text):
            err(f"{key}.text must be a non-empty string")
        else:
            sentence_texts.append(text)
            if CITE_RE.search(text):
                err(f"{key}.text must not contain inline citation markers")
        if not isinstance(cites, list) or not all(isinstance(c, str) for c in cites):
            err(f"{key}.supported_citations must be an array of strings")
            continue
        if len(cites) != len(set(cites)):
            err(f"{key} contains duplicate citations")
        if not 1 <= len(cites) <= 3:
            soft(f"{key} has {len(cites)} citations; SOP p. 8 calls for 1 to 3 per factual assertion")
        for c in cites:
            used.add(c)
            if c not in ref_map:
                err(f"{key} refers to undefined reference {c}")
            elif c not in inline:
                err(f"{key} refers to reference {c}, which is absent from the response body")

    for rid in ref_map:
        if rid not in used:
            err(f"reference {rid} is never cited")

    if sentence_texts and normalize(body) != normalize(" ".join(sentence_texts)):
        soft("sentences do not match the response body")

    if re.search(r"(?m)^\s*(?:[-*•]\s+|#+\s+|\d+[.)]\s+|\|)|\*\*", body):
        soft("response body appears to contain a list, table, or markdown")
    words = len(normalize(body).split())
    if words > 100 or len(sentences) > 5:
        report.warnings.append(
            f"{where}: response has {words} words and {len(sentences)} sentences; "
            "SOP p. 7 prefers 50–100 words and typically five sentences or fewer"
        )


def validate_file(
    path: str | Path,
    *,
    strict: bool = False,
    pmcids: set[str] | None = None,
    evidence: Callable[[str, str], bool] | None = None,
    expected: dict[str, str] | None = None,
    identifier_field: str | None = None,
) -> Report:
    if identifier_field is not None and identifier_field not in ("record_id", "citation"):
        raise ValueError("identifier_field must be record_id or citation")
    report = Report()
    try:
        raw = Path(path).read_bytes()
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        report.errors.append(f"file is not valid UTF-8: {e}")
        return report
    except OSError as e:
        report.errors.append(str(e))
        return report

    seen: set[str] = set()
    run_ids: set[tuple[str, str]] = set()
    # Split only on newline; JSON strings may legally contain other Unicode separators.
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for n, line in enumerate(lines, 1):
        where = f"line {n}"
        if not line.strip():
            report.errors.append(f"{where}: blank line")
            continue
        try:
            rec = loads(line)
        except (ValueError, json.JSONDecodeError) as e:
            report.errors.append(f"{where}: invalid JSON: {e}")
            continue
        report.records += 1
        if identifier_field is not None and isinstance(rec, dict) and isinstance(rec.get("references"), list):
            for ref in rec["references"]:
                if isinstance(ref, dict) and identifier_field not in ref:
                    report.errors.append(f"{where}: reference must use configured field {identifier_field}")
        validate_record(rec, report, where, strict=strict, pmcids=pmcids, evidence=evidence)
        if isinstance(rec, dict) and isinstance(rec.get("metadata"), dict):
            m = rec["metadata"]
            qid = m.get("info_need_id")
            if isinstance(qid, str):
                if qid in seen:
                    report.errors.append(f"{where}: duplicate info_need_id {qid}")
                seen.add(qid)
                if expected is not None:
                    if qid not in expected:
                        report.errors.append(f"{where}: unexpected info_need_id {qid}")
                    elif m.get("info_need") != expected[qid]:
                        report.errors.append(f"{where}: info_need differs from the input question")
            if isinstance(m.get("team_id"), str) and isinstance(m.get("submission_id"), str):
                run_ids.add((m["team_id"], m["submission_id"]))
    if report.records == 0:
        report.errors.append("file contains no records")
    if report.records > MAX_RECORDS:
        report.errors.append(f"file contains {report.records} records; maximum is {MAX_RECORDS}")
    if len(run_ids) > 1:
        report.errors.append("file mixes multiple team_id/submission_id values")
    if expected is not None:
        missing = set(expected) - seen
        if missing:
            report.errors.append(f"missing responses for {len(missing)} questions: {sorted(missing)[:10]}")
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("submission")
    p.add_argument("--strict", action="store_true", help="reject demo placeholders and unsupported content")
    p.add_argument("--pmcids", help="Challenge_PMCIDs.txt")
    p.add_argument("--index", help="SQLite index used to verify verbatim excerpts")
    p.add_argument("--questions", help="local question JSONL; check completeness")
    p.add_argument("--identifier-field", choices=("record_id", "citation"), default=None)
    p.add_argument("--config", help="JSON configuration containing identifier_field")
    args = p.parse_args(argv)

    index = None
    try:
        from .index import Index
        from .pipeline import read_questions

        if args.index:
            index = Index(args.index, readonly=True)
        expected = None
        if args.questions:
            expected = {q["info_need_id"]: q["info_need"] for q in read_questions(args.questions)}
        field = args.identifier_field
        if field is None and args.config:
            field = json.loads(Path(args.config).read_text(encoding="utf-8")).get("identifier_field", "record_id")
        report = validate_file(
            args.submission,
            identifier_field=field,
            strict=args.strict,
            pmcids=load_pmcids(args.pmcids) if args.pmcids else None,
            evidence=index.contains if index else None,
            expected=expected,
        )
    finally:
        if index:
            index.close()
    for w in report.warnings:
        print("WARNING:", w, file=sys.stderr)
    for e in report.errors:
        print("ERROR:", e, file=sys.stderr)
    print(f"{'VALID' if report.ok else 'INVALID'}: {report.records} records, "
          f"{len(report.errors)} errors, {len(report.warnings)} warnings")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
