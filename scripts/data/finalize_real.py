"""Export confirmed human annotations and compute intra-annotator consistency.

Output: data/interim/real_gold_all.jsonl, results/data_sealed/intra_annotator.json (git-ignored).
"""
import json
import sys

from _common import load_cfg, p
from src.data.agreement import compare
from src.data.records import read_jsonl, write_jsonl
from src.data.validate import validate_records

cfg = load_cfg()
interim = p(cfg["paths"]["interim_dir"])
ann = [r for r in read_jsonl(interim / "real_annotations.jsonl") if r.get("_confirmed_by_human")]
if "--include-llm-only" in sys.argv:
    # Unreviewed LLM labels. They are NOT human ground truth and are marked _label_source=llm_only.
    from src.data.records import build_record
    have = {r["announcement_id"] for r in ann}
    clean = {r["announcement_id"]: r for r in read_jsonl(interim / "real_clean.jsonl")}
    for pr in read_jsonl(interim / "real_llm_preannotations.jsonl"):
        if pr["announcement_id"] in have:
            continue
        c = clean[pr["announcement_id"]]
        rec, _ = build_record(c["announcement_id"], "real", c["group_id"], c["posted_at"], c["timezone"], c["text"], pr["tasks"])
        rec["_label_source"] = "llm_only"
        ann.append(rec)
from collections import Counter
print("label sources:", dict(Counter(r.get("_label_source", "human") for r in ann)))
bad = validate_records(ann)
assert not bad, f"invalid annotations: {list(bad)[:5]}"
n = write_jsonl(interim / "real_gold_all.jsonl", ann)
print(f"exported {n} human-confirmed authentic records")

re_path = interim / "real_reannotations.jsonl"
if re_path.exists():
    pre = interim / "real_annotations_preadjudication.jsonl"   # consistency is always measured BEFORE adjudication
    first = read_jsonl(pre) if pre.exists() else ann
    res = compare({r["announcement_id"]: r for r in first}, {r["announcement_id"]: r for r in read_jsonl(re_path)})
    out = p("results/data_sealed/intra_annotator.json"); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2)); print(res)
