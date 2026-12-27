"""Deterministic extractive baseline. This is not yet a competitive synthesis system."""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path

from .conflicts import context, detect_conflicts, same_article
from .index import Hit, Index, tokens
from .offline import offline
from .relevance import assess, matches, phrase_score, prepare
from .validate import loads, validate_file

CONFLICT = re.compile(
    r"\b(?:however|in contrast|contrasting|conflicting|contradictory|controversial|"
    r"inconsistent|mixed results|no significant|did not|no association|uncertain)\b",
    re.I,
)


def read_questions(path: str | Path) -> list[dict]:
    """Read the project's local input format.

    Each line is {"info_need_id": "...", "info_need": "..."} or contains those
    fields under "metadata". The official evaluation-question format is not yet known.
    """
    questions = []
    seen = set()
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError(f"{path}:{n}: blank line")
            obj = loads(line)
            if isinstance(obj, dict) and "metadata" in obj:
                obj = obj["metadata"]
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{n}: question must be an object")
            qid, q = obj.get("info_need_id"), obj.get("info_need")
            if not isinstance(qid, str) or not qid.strip() or not isinstance(q, str) or not q.strip():
                raise ValueError(f"{path}:{n}: info_need_id and info_need are required strings")
            if qid in seen:
                raise ValueError(f"{path}:{n}: duplicate info_need_id {qid}")
            seen.add(qid)
            questions.append({"info_need_id": qid, "info_need": q})
    if not questions or len(questions) > 1000:
        raise ValueError("question file must contain between 1 and 1000 questions")
    return questions


def _overlap(query: set[str], text: str) -> float:
    return len(query & set(tokens(text))) / len(query) if query else 0.0


def _jaccard(a: str, b: str) -> float:
    x, y = set(tokens(a)), set(tokens(b))
    return len(x & y) / len(x | y) if x | y else 0.0


def _is_review(hit: Hit) -> bool:
    return any("review" in t.lower() for t in hit.publication_types)


def answer(index: Index, question: dict, team_id: str, submission_id: str,
           config: dict | None = None) -> dict:
    cfg = {
        "retrieval_limit": 60,
        "max_sentences": 5,
        "max_words": 100,
        "min_coverage": 0.5,
        "identifier_field": "record_id",
        "detect_conflicts": True,
        "include_study_context": True,
        "min_evidence_score": 0.85,
        "relative_score": 0.55,
    }
    if config:
        unknown = set(config) - set(cfg)
        if unknown:
            raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
        cfg.update(config)
    if cfg["identifier_field"] not in ("record_id", "citation"):
        raise ValueError("identifier_field must be record_id or citation")
    for key in ("detect_conflicts", "include_study_context"):
        if not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be true or false")

    metadata = {
        "team_id": team_id,
        "submission_id": submission_id,
        "info_need_id": question["info_need_id"],
        "info_need": question["info_need"],
    }
    query = prepare(index, question["info_need"])
    from .compact import CompactIndex
    if isinstance(index, CompactIndex):
        hits = index.search(question["info_need"], int(cfg["retrieval_limit"]), all_passages=True)
    else:
        hits = index.search(question["info_need"], int(cfg["retrieval_limit"]))
    candidates = []
    max_bm25 = max((max(0.0, h.score) for h in hits), default=0.0)
    for rank, h in enumerate(hits):
        text = h.text.strip()
        # Preserve verbatim evidence; skip fragments and text containing brackets.
        if not text or text[-1] not in ".!?" or "[" in text or "]" in text:
            continue
        if len(text.split()) < 5:
            continue
        accepted, coverage, direct, title = assess(query, h, float(cfg["min_coverage"]))
        if not accepted:
            continue
        ctx = context(h)
        bm25 = max(0.0, h.score) / max_bm25 if max_bm25 else 0.0
        score = (
            coverage + 0.8 * direct + 0.25 * title
            + 0.25 * phrase_score(query, text)
            + 0.15 * phrase_score(query, h.title)
            + 0.20 * bm25 + 0.10 / (1 + rank / 10)
        )
        if _is_review(h):
            score -= 0.15
        score += 0.025 * (ctx.strength - 2)
        if ctx.sample_size:
            score += min(0.08, math.log10(ctx.sample_size + 1) * 0.02)
        if ctx.year.isdigit():
            score += max(0, min(10, int(ctx.year) - 2016)) * 0.005
        if h.section in ("conclusions", "results"):
            score += 0.08
        elif h.section in ("background", "methods"):
            score -= 0.08
        if re.search(r"\b(?:aims? to|aimed to|we aimed|purpose of this|objective of this|"
                     r"further studies|future studies|to investigate|to determine whether)\b", text, re.I):
            score -= 0.25
        if score < float(cfg["min_evidence_score"]):
            continue
        candidates.append((score, rank, h))
    candidates.sort(key=lambda x: (-x[0], x[1]))
    if candidates:
        best = candidates[0][0]
        candidates = [c for c in candidates if c[0] >= best * float(cfg["relative_score"])]

    # Each selected item is (evidence, rendered sentence text).
    selected: list[tuple[Hit, str]] = []
    word_count = 0

    def rendered(h: Hit, attributed: bool = False) -> str:
        if attributed and cfg["include_study_context"]:
            return f"{context(h).label()} reported: {h.text}"
        return h.text

    def fits(items: list[tuple[Hit, str]]) -> bool:
        nonlocal word_count
        if len(selected) + len(items) > cfg["max_sentences"]:
            return False
        if word_count + sum(len(t.split()) for _, t in items) > cfg["max_words"]:
            return False
        existing = [h for h, _ in selected]
        for h, _ in items:
            if any(_jaccard(h.text, s.text) >= 0.7 for s in existing):
                return False
            existing.append(h)
        return True

    def try_add(h: Hit) -> bool:
        nonlocal word_count
        item = (h, rendered(h))
        if not fits([item]):
            return False
        selected.append(item)
        word_count += len(item[1].split())
        return True

    chosen_conflict = None
    if cfg["detect_conflicts"]:
        for conflict in detect_conflicts(candidates, question["info_need"]):
            pair = [conflict.first, conflict.second]
            # Present stronger study designs first without asserting an unsupported explanation.
            pair.sort(key=lambda h: (
                -context(h).strength,
                -(context(h).sample_size or 0),
            ))
            attributed = [(h, rendered(h, True)) for h in pair]
            plain = [(h, rendered(h, False)) for h in pair]
            for items in (attributed, plain):
                if fits(items):
                    selected.extend(items)
                    word_count += sum(len(t.split()) for _, t in items)
                    chosen_conflict = conflict
                    break
            if chosen_conflict:
                break

    # Additional excerpts should themselves address the outcome asked about.
    # Conflict detection above may retain a null finding whose outcome is in the title.
    from .focused_conflicts import covered, split_question
    split = split_question(question["info_need"])
    supporting = candidates
    if split:
        subjects, outcomes = split
        direct_outcomes = [
            c for c in candidates
            if covered(outcomes, c[2].text, minimum=0.5)
            and any(matches(subject, c[2].text + " " + c[2].title) for subject in subjects)
        ]
        if direct_outcomes:
            supporting = direct_outcomes

    if split:
        subjects, outcomes = split
        # Drop excerpts about a different exposure when direct excerpts are available.
        explicit = []
        for c in supporting:
            h = c[2]
            if any(matches(subject, h.text) for subject in subjects):
                explicit.append(c)
            elif re.match(r"\s*(?:it|this|these|the treatment|the intervention)\b", h.text, re.I):
                explicit.append(c)
        # A title alone is insufficient when the quoted sentence never identifies
        # the intervention or exposure. Preserve separately selected conflict pairs.
        supporting = explicit

    # Prefer reported findings over descriptions of study aims when findings exist.
    aim = re.compile(
        r"\b(?:aims? to|aimed to|we aimed|purpose of this|objective of this|"
        r"further studies|future studies|to investigate|to determine whether)\b", re.I
    )
    findings = [c for c in supporting if not aim.search(c[2].text)]
    if findings:
        supporting = findings

    # Preserve explicit uncertainty when no cross-article conflict was established.
    uncertainty = None
    if chosen_conflict is None:
        uncertainty = next((h for _, _, h in supporting if CONFLICT.search(h.text)), None)
    primary_limit = cfg["max_sentences"] - (1 if uncertainty is not None else 0)
    for _, _, h in supporting:
        if len(selected) >= primary_limit:
            break
        if h is uncertainty:
            continue
        if any(same_article(h, s) for s, _ in selected):
            continue
        try_add(h)
    if uncertainty is not None:
        try_add(uncertainty)
    for _, _, h in supporting:
        if len(selected) >= cfg["max_sentences"]:
            break
        try_add(h)

    if not selected:
        return {"metadata": metadata, "response_str": "Unanswerable"}

    body, sentences, references, ref_lines = [], [], [], []
    for i, (h, text) in enumerate(selected, 1):
        rid = str(i)
        body.append(f"{text[:-1]} [{rid}]{text[-1]}")
        sentences.append({f"sentence{i}": {"text": text, "supported_citations": [rid]}})
        references.append({
            "reference_id": rid,
            cfg["identifier_field"]: h.record_id,
            "ref_excerpt": h.text,
        })
        label = "Abstract excerpt" if h.source == "PMID" else "Full-text excerpt"
        if h.source == "PMID" and h.text == h.title:
            label = "Title excerpt"
        ref_lines.append(f'[{rid}] {h.record_id}. {label}: "{h.text}"')

    return {
        "metadata": metadata,
        "response_str": " ".join(body) + "\nReferences\n" + "\n".join(ref_lines),
        "sentences": sentences,
        "references": references,
    }


def run(index_path, questions_path, output_path, team_id: str, submission_id: str,
        config: dict | None = None, pmcids: set[str] | None = None) -> int:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with offline():
        questions = read_questions(questions_path)
        index = Index(index_path, readonly=True)
        fd, tmp = tempfile.mkstemp(prefix=".submission-", dir=output.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                for q in questions:
                    rec = answer(index, q, team_id, submission_id, config)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            report = validate_file(
                tmp, strict=True, pmcids=pmcids, evidence=index.contains,
                expected={q["info_need_id"]: q["info_need"] for q in questions},
            )
            if not report.ok:
                raise ValueError("generated submission failed validation:\n" + "\n".join(report.errors))
            os.replace(tmp, output)
        finally:
            index.close()
            if os.path.exists(tmp):
                os.unlink(tmp)
    return len(questions)
