"""Collect authentic announcements (read-only). Output stays local in data/raw/ (git-ignored).

  python scripts/data/collect_canvas.py api
  python scripts/data/collect_canvas.py import --src path/to/saved_announcements
  python scripts/data/collect_canvas.py pdf --src ~/Downloads   # printed Announcements_*.pdf pages
"""
import argparse
import json
from pathlib import Path

from _common import load_cfg, p
from src.data import canvas

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["api", "import", "pdf"])
ap.add_argument("--src")
a = ap.parse_args()
cfg = load_cfg()
out = p(cfg["paths"]["raw_dir"]) / "canvas_raw.jsonl"
if a.mode == "pdf":
    from collections import Counter
    from src.data.pdf_import import import_pdfs
    from src.data.records import write_jsonl
    rows = import_pdfs(Path(a.src).expanduser())
    seen, uniq = set(), []
    for r in rows:
        if r["raw_id"] not in seen:
            seen.add(r["raw_id"]); uniq.append(r)
    write_jsonl(out, uniq)
    stats = {"imported": len(uniq), "duplicates_dropped": len(rows) - len(uniq), "per_course": dict(Counter(r["course_ref"] for r in uniq))}
else:
    stats = canvas.collect(cfg["canvas"], out) if a.mode == "api" else canvas.import_exports(p(a.src), out)
(p(cfg["paths"]["raw_dir"]) / "collection_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))
print(f"Target ~{cfg['canvas']['target_count']}. If fewer are usable, document the actual count.")
