"""Record construction, sentence splitting, tokenization and BIO derivation.

All offsets are zero-based, end-exclusive, relative to the full announcement text.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

TOKEN_RE = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]")
SENT_RE = re.compile(r"\S[^\n]*?(?:[.!?]+(?=\s|$)|(?=\n)|$)")


class SpanError(ValueError):
    """Raised when an annotation span cannot be resolved unambiguously."""


def tokenize(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def split_sentences(text: str) -> list[dict]:
    out = []
    for i, m in enumerate(SENT_RE.finditer(text)):
        out.append({"sentence_id": i, "text": m.group(), "start": m.start(), "end": m.end(), "actionable": 0})
    return out


def _find_all(hay: str, needle: str) -> list[int]:
    res, i = [], hay.find(needle)
    while i != -1:
        res.append(i)
        i = hay.find(needle, i + 1)
    return res


def _sentence_of(sentences: list[dict], start: int, end: int) -> int | None:
    for s in sentences:
        if s["start"] <= start and end <= s["end"]:
            return s["sentence_id"]
    return None


def _overlaps(a: tuple[int, int], spans: Iterable[tuple[int, int]]) -> bool:
    return any(a[0] < e and s < a[1] for s, e in spans)


def build_record(announcement_id, source, group_id, posted_at, timezone, text, tasks):
    """Build a contract-conformant record from text + task specs.

    tasks: list of dicts with keys task_text, deadline_text (or None),
    deadline_normalized (or None), optional task_occurrence / deadline_occurrence (0-based).
    Offsets are resolved programmatically. Returns (record, warnings).
    Raises SpanError when a span cannot be found.
    """
    sentences = split_sentences(text)
    entities: list[dict] = []
    records: list[dict] = []
    warnings: list[str] = []
    taken: list[tuple[int, int]] = []
    deadline_cache: dict[tuple[str, int | None], dict] = {}

    def new_entity(etype, start, end):
        sid = _sentence_of(sentences, start, end)
        if sid is None:
            raise SpanError(f"{etype} span crosses sentence boundary: {text[start:end]!r}")
        ent = {"entity_id": None, "sentence_id": sid, "type": etype, "start": start, "end": end, "text": text[start:end]}
        entities.append(ent)
        taken.append((start, end))
        return ent

    for t in tasks:
        tt = t["task_text"]
        occ = _find_all(text, tt)
        if not occ:
            raise SpanError(f"task text not found: {tt!r}")
        if t.get("task_occurrence") is None and len(occ) > 1:
            warnings.append(f"ambiguous_task_span:{tt!r}")
        cands = [o for o in occ if not _overlaps((o, o + len(tt)), taken)]
        if t.get("task_occurrence") is not None:
            cands = [occ[t["task_occurrence"]]]
        if not cands:
            raise SpanError(f"task span overlaps existing entity: {tt!r}")
        ts = cands[0]
        task_ent = new_entity("TASK", ts, ts + len(tt))

        dl_ent = None
        dl_text = t.get("deadline_text")
        if dl_text:
            key = (dl_text, t.get("deadline_occurrence"))
            if key in deadline_cache:
                dl_ent = deadline_cache[key]
            else:
                docc = _find_all(text, dl_text)
                if not docc:
                    raise SpanError(f"deadline text not found: {dl_text!r}")
                dc = [o for o in docc if not _overlaps((o, o + len(dl_text)), taken)]
                if t.get("deadline_occurrence") is not None:
                    dc = [docc[t["deadline_occurrence"]]]
                if not dc:
                    raise SpanError(f"deadline span overlaps existing entity: {dl_text!r}")
                same = [o for o in dc if _sentence_of(sentences, o, o + len(dl_text)) == task_ent["sentence_id"]]
                after = [o for o in dc if o >= task_ent["end"]]
                ds = (same or after or dc)[0]
                dl_ent = new_entity("DEADLINE", ds, ds + len(dl_text))
                deadline_cache[key] = dl_ent
        records.append({"_task": task_ent, "_dl": dl_ent, "norm": t.get("deadline_normalized") if dl_ent else None})

    entities.sort(key=lambda e: e["start"])
    for i, e in enumerate(entities, 1):
        e["entity_id"] = f"e{i}"
    for r in records:
        sid = r["_task"]["sentence_id"]
        sentences[sid]["actionable"] = 1
    task_records = [
        {"task_entity_id": r["_task"]["entity_id"],
         "deadline_entity_id": r["_dl"]["entity_id"] if r["_dl"] else None,
         "deadline_normalized": r["norm"]}
        for r in records
    ]
    rec = {
        "announcement_id": announcement_id, "source": source, "group_id": group_id,
        "posted_at": posted_at, "timezone": timezone, "text": text,
        "sentences": sentences, "entities": entities, "task_records": task_records,
    }
    return rec, warnings


def to_test_input(rec: dict) -> dict:
    """Strip every label-revealing field from a record."""
    return {
        "announcement_id": rec["announcement_id"], "source": rec["source"], "group_id": rec["group_id"],
        "posted_at": rec["posted_at"], "timezone": rec["timezone"], "text": rec["text"],
        "sentences": [{k: s[k] for k in ("sentence_id", "text", "start", "end")} for s in rec["sentences"]],
    }


def bio_labels(rec: dict) -> list[list[tuple[str, int, int, str]]]:
    """Per-sentence list of (token, start, end, BIO label) derived from character spans."""
    out = []
    ents = rec["entities"]
    for s in rec["sentences"]:
        row = []
        for tok, a, b in tokenize(rec["text"][s["start"]:s["end"]]):
            a += s["start"]; b += s["start"]
            label = "O"
            for e in ents:
                if e["start"] <= a and b <= e["end"]:
                    label = ("B-" if a == e["start"] else "I-") + e["type"]
                    break
            row.append((tok, a, b, label))
        out.append(row)
    return out


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows: Iterable[dict]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n
