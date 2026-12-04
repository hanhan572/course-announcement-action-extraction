"""Intra-annotator consistency (same annotator, blind re-annotation). NOT inter-annotator agreement."""
from __future__ import annotations


def cohen_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum(((sum(1 for x in a if x == k) / n) * (sum(1 for y in b if y == k) / n)) for k in (0, 1))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def entity_f1(first: list[dict], second: list[dict]) -> float:
    tp = fp = fn = 0
    for r1, r2 in zip(first, second):
        s1 = {(e["type"], e["start"], e["end"]) for e in r1["entities"]}
        s2 = {(e["type"], e["start"], e["end"]) for e in r2["entities"]}
        tp += len(s1 & s2); fp += len(s2 - s1); fn += len(s1 - s2)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def _task_tuples(r: dict) -> set:
    ents = {e["entity_id"]: e for e in r["entities"]}
    out = set()
    for tr in r["task_records"]:
        t = ents[tr["task_entity_id"]]
        d = ents.get(tr["deadline_entity_id"]) if tr["deadline_entity_id"] else None
        out.add((t["start"], t["end"], (d["start"], d["end"]) if d else None, tr["deadline_normalized"]))
    return out


def task_record_f1(first: list[dict], second: list[dict]) -> float:
    """Exact match of complete task records (task span, deadline span, normalized date)."""
    tp = fp = fn = 0
    for r1, r2 in zip(first, second):
        a, b = _task_tuples(r1), _task_tuples(r2)
        tp += len(a & b); fp += len(b - a); fn += len(a - b)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def compare(primary: dict[str, dict], second: dict[str, dict]) -> dict:
    ids = sorted(set(primary) & set(second))
    a = [s["actionable"] for i in ids for s in primary[i]["sentences"]]
    b = [s["actionable"] for i in ids for s in second[i]["sentences"]]
    ok = len(a) == len(b)
    return {"n_announcements": len(ids), "sentence_kappa": cohen_kappa(a, b) if ok else None,
            "entity_span_f1": entity_f1([primary[i] for i in ids], [second[i] for i in ids]),
            "task_record_f1": task_record_f1([primary[i] for i in ids], [second[i] for i in ids]),
            "note": "intra-annotator consistency only; no independent second annotator"}
