"""Automated validation for the fixed data contract (schema 1.0)."""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, datetime
from itertools import combinations

from .records import read_jsonl, tokenize

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?(Z|[+-]\d{2}:\d{2})?$")
ENT_TYPES = {"TASK", "DEADLINE"}
SENT_KEYS = {"sentence_id", "text", "start", "end", "actionable"}
INPUT_FORBIDDEN = {"entities", "task_records"}


def _valid_norm(v) -> bool:
    if v is None:
        return True
    if not isinstance(v, str):
        return False
    try:
        if DATE_RE.match(v):
            date.fromisoformat(v); return True
        if DT_RE.match(v):
            datetime.fromisoformat(v.replace("Z", "+00:00")); return True
    except ValueError:
        return False
    return False


def _aware(v: str) -> bool:
    return bool(re.search(r"(Z|[+-]\d{2}:\d{2})$", v))


def validate_record(r: dict) -> list[str]:
    errs: list[str] = []
    for k, t in [("announcement_id", str), ("source", str), ("group_id", str), ("text", str),
                 ("sentences", list), ("entities", list), ("task_records", list)]:
        if not isinstance(r.get(k), t):
            errs.append(f"missing_or_bad_type:{k}")
    if errs:
        return errs
    text = r["text"]
    if not text.strip():
        errs.append("empty_text")
    if r["source"] not in ("synthetic", "real"):
        errs.append("bad_source")
    for k in ("posted_at", "timezone"):
        if r.get(k) is not None and not isinstance(r[k], str):
            errs.append(f"bad_type:{k}")
    if isinstance(r.get("posted_at"), str) and not _aware(r["posted_at"]):
        errs.append("posted_at_not_timezone_aware")

    sids = set()
    prev_end = 0
    for s in r["sentences"]:
        if not SENT_KEYS <= set(s):
            errs.append("sentence_missing_keys"); continue
        sids.add(s["sentence_id"])
        if text[s["start"]:s["end"]] != s["text"]:
            errs.append(f"sentence_offset_mismatch:{s['sentence_id']}")
        if s["actionable"] not in (0, 1) or isinstance(s["actionable"], bool):
            errs.append(f"bad_actionable:{s['sentence_id']}")
        if s["start"] < prev_end:
            errs.append(f"sentence_overlap:{s['sentence_id']}")
        prev_end = s["end"]

    toks = tokenize(text)
    starts = {a for _, a, _ in toks}
    ends = {b for _, _, b in toks}
    ents = {}
    spans = []
    for e in r["entities"]:
        eid = e.get("entity_id")
        if eid in ents:
            errs.append(f"duplicate_entity_id:{eid}")
        ents[eid] = e
        if e.get("type") not in ENT_TYPES:
            errs.append(f"bad_entity_type:{eid}")
        if e.get("sentence_id") not in sids:
            errs.append(f"bad_sentence_ref:{eid}")
        if text[e["start"]:e["end"]] != e.get("text"):
            errs.append(f"entity_offset_mismatch:{eid}")
        if e["start"] not in starts or e["end"] not in ends:
            errs.append(f"entity_not_token_aligned:{eid}")
        sent = next((s for s in r["sentences"] if s["sentence_id"] == e.get("sentence_id")), None)
        if sent and not (sent["start"] <= e["start"] and e["end"] <= sent["end"]):
            errs.append(f"entity_outside_sentence:{eid}")
        spans.append((e["start"], e["end"], eid))
    for (a, b, i), (c, d, j) in combinations(sorted(spans), 2):
        if a < d and c < b:
            errs.append(f"entity_overlap:{i},{j}")

    task_ids = set()
    for tr in r["task_records"]:
        t = ents.get(tr.get("task_entity_id"))
        if t is None or t["type"] != "TASK":
            errs.append(f"bad_task_ref:{tr.get('task_entity_id')}"); continue
        task_ids.add(t["entity_id"])
        did = tr.get("deadline_entity_id")
        if did is not None and (did not in ents or ents[did]["type"] != "DEADLINE"):
            errs.append(f"bad_deadline_ref:{did}")
        norm = tr.get("deadline_normalized")
        if not _valid_norm(norm):
            errs.append(f"bad_normalized_date:{norm}")
        if did is None and norm is not None:
            errs.append("normalized_without_deadline")
    for eid, e in ents.items():
        if e["type"] == "TASK" and eid not in task_ids:
            errs.append(f"task_without_record:{eid}")
        if e["type"] == "TASK":
            s = next((s for s in r["sentences"] if s["sentence_id"] == e["sentence_id"]), None)
            if s and s["actionable"] != 1:
                errs.append(f"task_in_non_actionable_sentence:{eid}")
    return errs


def validate_inputs_record(r: dict) -> list[str]:
    errs = [f"leaks:{k}" for k in INPUT_FORBIDDEN if k in r]
    for s in r.get("sentences", []):
        if "actionable" in s:
            errs.append("leaks:actionable")
        if r["text"][s["start"]:s["end"]] != s["text"]:
            errs.append("sentence_offset_mismatch")
    return errs


def validate_records(rows: list[dict]) -> dict[str, list[str]]:
    """Return {announcement_id: [errors]} for failing records, plus global checks under '__global__'."""
    bad: dict[str, list[str]] = {}
    seen = defaultdict(int)
    for i, r in enumerate(rows):
        rid = r.get("announcement_id", f"<row {i}>")
        seen[rid] += 1
        errs = validate_record(r)
        if errs:
            bad[rid] = errs
    dups = [k for k, v in seen.items() if v > 1]
    if dups:
        bad["__global__"] = [f"duplicate_announcement_id:{d}" for d in dups]
    return bad


def check_group_leakage(splits: dict[str, list[dict]]) -> list[str]:
    where: dict[str, set[str]] = defaultdict(set)
    for name, rows in splits.items():
        for r in rows:
            where[r["group_id"]].add(name)
    return [f"group_in_multiple_splits:{g}:{sorted(s)}" for g, s in where.items() if len(s) > 1]


def validate_file(path, full: bool = True) -> dict:
    rows = read_jsonl(path)
    bad = validate_records(rows) if full else {}
    return {"path": str(path), "n": len(rows), "n_invalid": len(bad), "errors": bad}
