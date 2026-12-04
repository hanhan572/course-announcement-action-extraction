"""Group-aware split + processed files + release manifest.

Inputs : data/interim/synthetic_accepted.jsonl, data/interim/real_gold_all.jsonl
Outputs: data/processed/{train,validation,test_inputs,test_gold}.jsonl, docs/data_release_manifest.json
"""
import json

from _common import load_cfg, p
from src.data.dedup import cross_contamination
from src.data.records import read_jsonl
from src.data.split import build_release

cfg = load_cfg()
interim = p(cfg["paths"]["interim_dir"])
syn = read_jsonl(interim / "synthetic_accepted.jsonl")
gold = interim / "real_gold_all.jsonl"
real = read_jsonl(gold) if gold.exists() else []
if not real:
    print("WARNING: no human-confirmed real annotations yet; writing PROVISIONAL release (empty test files).")
m = build_release(cfg, syn, real, p(cfg["paths"]["processed_dir"]), p("docs/data_release_manifest.json"))

# near-duplicate contamination between synthetic and real test
c = cfg["cleaning"]
contam = cross_contamination([r["text"] for r in syn], [r["text"] for r in real], c["near_dup_threshold"], c["shingle_size"])
m["validation_results"]["synthetic_vs_real_near_duplicates"] = len(contam)
p("docs/data_release_manifest.json").write_text(json.dumps(m, indent=2))
print(json.dumps(m["counts"], indent=2)); print(m["validation_results"])
assert not m["validation_results"]["cross_split_group_leakage"], "group leakage!"
