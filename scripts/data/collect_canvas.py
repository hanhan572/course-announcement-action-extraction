"""Collect authentic announcements (read-only). Output stays local in data/raw/ (git-ignored).

  python scripts/data/collect_canvas.py api
  python scripts/data/collect_canvas.py import --src path/to/saved_announcements
"""
import argparse
import json

from _common import load_cfg, p
from src.data import canvas

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["api", "import"])
ap.add_argument("--src")
a = ap.parse_args()
cfg = load_cfg()
out = p(cfg["paths"]["raw_dir"]) / "canvas_raw.jsonl"
stats = canvas.collect(cfg["canvas"], out) if a.mode == "api" else canvas.import_exports(p(a.src), out)
(p(cfg["paths"]["raw_dir"]) / "collection_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))
print(f"Target ~{cfg['canvas']['target_count']}. If fewer are usable, document the actual count.")
