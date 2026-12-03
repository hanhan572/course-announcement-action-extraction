"""Draw a stratified (by scenario family) audit sample of accepted synthetic records.

Fill in the 'correct' and 'notes' columns by hand in results/data/annotation_audit.csv.
"""
import csv
import random
from collections import defaultdict

from _common import load_cfg, p
from src.data.records import read_jsonl

cfg = load_cfg()
rows = read_jsonl(p(cfg["paths"]["interim_dir"]) / "synthetic_accepted.jsonl")
by = defaultdict(list)
for r in rows:
    by[r["_meta"]["family"]].append(r)
rng = random.Random(cfg["seed"])
out = []
for fam, rs in sorted(by.items()):
    for r in rng.sample(rs, min(5, len(rs))):
        out.append({"announcement_id": r["announcement_id"], "family": fam, "text": r["text"],
                    "tasks": "; ".join(e["text"] for e in r["entities"] if e["type"] == "TASK"),
                    "deadlines": "; ".join(e["text"] for e in r["entities"] if e["type"] == "DEADLINE"),
                    "normalized": "; ".join(str(t["deadline_normalized"]) for t in r["task_records"]),
                    "correct": "", "corrected": "", "notes": ""})
dest = p("results/data/annotation_audit.csv"); dest.parent.mkdir(parents=True, exist_ok=True)
with open(dest, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(f"wrote {len(out)} audit rows -> {dest}")
