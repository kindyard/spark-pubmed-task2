"""Evaluate retrieval and answers on the local real-corpus development benchmark."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spark.index import Index
from spark.offline import offline
from spark.pipeline import answer
from spark.scoring import conflict_f1


def ratio(a, b):
    return a / b if b else 0.0


def relevant(q, title, text):
    if not q["concepts"]:
        return False
    combined = (title + " " + text).lower()
    direct = text.lower()
    return (
        all(any(term in combined for term in group) for group in q["concepts"])
        and any(term in direct for group in q["concepts"] for term in group)
    )


def run_answer(index, q, config):
    captured = {}

    def tracer(frame, event, arg):
        if frame.f_code is answer.__code__:
            if event == "return":
                captured["conflict"] = frame.f_locals.get("chosen_conflict")
            return tracer
        return None

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        result = answer(index, {"info_need_id": q["id"], "info_need": q["question"]},
                        "benchmark", "benchmark", config)
    finally:
        sys.settrace(previous)
    return result, captured.get("conflict")


def lookup(index, record_id):
    source, _, identifier = record_id.partition(": ")
    from spark.compact import CompactIndex, encode_key
    if isinstance(index, CompactIndex):
        row = index.db.execute("SELECT id FROM docs WHERE key=?",
                               (encode_key(source, identifier),)).fetchone()
        return index.document(row[0])["title"]
    row = index.db.execute("SELECT title FROM documents WHERE source=? AND identifier=?",
                           (source, identifier)).fetchone()
    return row[0]


def evaluate(index, benchmark, config):
    details = []
    tp = fp = fn = 0
    total_refs = good_refs = 0
    for q in benchmark["questions"]:
        start = time.perf_counter()
        result, conflict = run_answer(index, q, config)
        elapsed = time.perf_counter() - start
        hits = index.search(q["question"], int(config.get("retrieval_limit", 60)))
        docs = []
        seen = set()
        for h in hits:
            if h.record_id not in seen:
                seen.add(h.record_id)
                docs.append(h)
        top = docs[:5]
        gold = set(q["gold"])
        refs = result.get("references", [])
        citations = []
        for ref in refs:
            rid = ref.get("record_id") or ref.get("citation")
            ok = relevant(q, lookup(index, rid), ref["ref_excerpt"])
            citations.append({"id": rid, "text": ref["ref_excerpt"], "relevant": ok})
        cited = {c["id"] for c in citations}
        total_refs += len(citations)
        good_refs += sum(c["relevant"] for c in citations)
        pair = [conflict.first.record_id, conflict.second.record_id] if conflict else []
        correct_conflict = False
        if conflict and q["category"] == "conflict":
            left, right = [set(s) for s in q["conflict_sides"]]
            correct_conflict = (
                (pair[0] in left and pair[1] in right)
                or (pair[1] in left and pair[0] in right)
            )
        if conflict and "conflict_directions" in q:
            directions = q["conflict_directions"]
            if pair[0] in directions and pair[1] in directions:
                correct_conflict = directions[pair[0]] != directions[pair[1]]
        if correct_conflict:
            tp += 1
        else:
            if conflict:
                fp += 1
            if q["category"] == "conflict":
                fn += 1
        abstained = result["response_str"] == "Unanswerable"
        details.append({
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "abstained": abstained,
            "retrieval_top5": [h.record_id for h in top],
            "retrieval_precision_at5": ratio(sum(relevant(q, h.title, h.text) for h in top), 5),
            "retrieval_recall_at5": ratio(len(gold & {h.record_id for h in top}), len(gold)),
            "citation_recall": ratio(len(gold & cited), len(gold)),
            "citations": citations,
            "conflict": pair,
            "correct_conflict": correct_conflict,
            "seconds": round(elapsed, 4),
        })
    answerable = [d for d in details if d["category"] != "unanswerable"]
    unanswerable = [d for d in details if d["category"] == "unanswerable"]

    def avg(key):
        return ratio(sum(d[key] for d in answerable), len(answerable))

    precision = ratio(good_refs, total_refs)
    recall = avg("citation_recall")
    metrics = {
        "citation_precision": precision,
        "citation_recall": recall,
        "citation_f1": ratio(2 * precision * recall, precision + recall),
        "relevant_citations": good_refs,
        "total_citations": total_refs,
        "retrieval_precision_at5": avg("retrieval_precision_at5"),
        "retrieval_recall_at5": avg("retrieval_recall_at5"),
        "answerable_answered": sum(not d["abstained"] for d in answerable),
        "answerable_total": len(answerable),
        "unanswerable_correct": sum(d["abstained"] for d in unanswerable),
        "unanswerable_total": len(unanswerable),
        "unanswerable_accuracy": ratio(sum(d["abstained"] for d in unanswerable), len(unanswerable)),
        "cca_tp": tp,
        "cca_fp": fp,
        "cca_fn": fn,
        "cca_precision": ratio(tp, tp + fp),
        "cca_recall": ratio(tp, tp + fn),
        "cca_f1": conflict_f1(tp, fp, fn),
        "mean_answer_seconds": ratio(sum(d["seconds"] for d in details), len(details)),
    }
    return {"metrics": metrics, "details": details}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True)
    p.add_argument("--benchmark", default=str(ROOT / "benchmarks" / "retrieval.json"))
    p.add_argument("--config", default=str(ROOT / "config.json"))
    p.add_argument("--output")
    args = p.parse_args()
    benchmark = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    with offline():
        index = Index(args.index, readonly=True)
        try:
            result = evaluate(index, benchmark, config)
        finally:
            index.close()
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                     encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))
    for d in result["details"]:
        print(f'\n{d["id"]} [{d["category"]}] {d["question"]} '
              f'recall={d["citation_recall"]:.2f} conflict={d["conflict"]}')
        if d["abstained"]:
            print("  Unanswerable")
        for c in d["citations"]:
            print(f'  {"+" if c["relevant"] else "-"} {c["id"]}: {c["text"]}')


if __name__ == "__main__":
    main()
