"""Export confirmed human annotations and compute intra-annotator consistency.

Output: data/interim/real_gold_all.jsonl, results/data_sealed/intra_annotator.json (git-ignored).
"""
import json

from _common import load_cfg, p
from src.data.agreement import compare
from src.data.records import read_jsonl, write_jsonl
from src.data.validate import validate_records

cfg = load_cfg()
interim = p(cfg["paths"]["interim_dir"])
ann = [r for r in read_jsonl(interim / "real_annotations.jsonl") if r.get("_confirmed_by_human")]
bad = validate_records(ann)
assert not bad, f"invalid annotations: {list(bad)[:5]}"
n = write_jsonl(interim / "real_gold_all.jsonl", ann)
print(f"exported {n} human-confirmed authentic records")

re_path = interim / "real_reannotations.jsonl"
if re_path.exists():
    res = compare({r["announcement_id"]: r for r in ann}, {r["announcement_id"]: r for r in read_jsonl(re_path)})
    out = p("results/data_sealed/intra_annotator.json"); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2)); print(res)
