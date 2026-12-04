"""Clean + anonymize + dedup raw announcements, and write a privacy review report.

Input : data/raw/canvas_raw.jsonl
Output: data/interim/real_clean.jsonl, data/interim/privacy_review.csv
Never send these files to an external LLM service.
"""
import csv
import json

from _common import load_cfg, p
from src.data.clean import clean_announcement, load_names
from src.data.dedup import group_ids
from src.data.records import read_jsonl, write_jsonl

cfg = load_cfg()
c = cfg["cleaning"]
names = load_names(p(c["names_file"]))
raw = read_jsonl(p(cfg["paths"]["raw_dir"]) / "canvas_raw.jsonl")

rows, report, seen = [], [], set()
for r in raw:
    text, counts = clean_announcement(r["html"], names, c["student_id_regex"])
    if len(text.split()) < 3:
        continue
    rows.append({"raw_id": r["raw_id"], "posted_at": r.get("posted_at"), "text": text})
    report.append({"raw_id": r["raw_id"], **counts, "chars": len(text), "reviewed": "", "notes": ""})

gids = group_ids([x["text"] for x in rows], "real_group", c["near_dup_threshold"], c["shingle_size"])
out = []
for i, (x, g) in enumerate(zip(rows, gids)):
    out.append({"announcement_id": f"real_{i:06d}", "source": "real", "group_id": g,
                "posted_at": x["posted_at"], "timezone": "America/New_York" if x["posted_at"] else None, "text": x["text"], "_raw_id": x["raw_id"]})
write_jsonl(p(cfg["paths"]["interim_dir"]) / "real_clean.jsonl", out)
with open(p(cfg["paths"]["interim_dir"]) / "privacy_review.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(report[0]) if report else ["raw_id"])
    w.writeheader(); w.writerows(report)
print(json.dumps({"raw": len(raw), "kept": len(out), "groups": len(set(gids))}, indent=2))
print("NEXT: manually read data/interim/real_clean.jsonl for remaining names/IDs, add missing names to "
      f"{c['names_file']}, re-run, then mark privacy_review.csv 'reviewed'.")
