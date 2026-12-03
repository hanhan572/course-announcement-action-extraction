"""Validate all processed datasets and fixtures. Exit code 1 on any failure."""
import sys

from _common import load_cfg, p
from src.data.records import read_jsonl
from src.data.split import sha256
from src.data.validate import check_group_leakage, validate_inputs_record, validate_records

cfg = load_cfg()
proc = p(cfg["paths"]["processed_dir"])
fail = 0
splits = {}
for name in ("train", "validation", "test_gold"):
    f = proc / f"{name}.jsonl"
    if not f.exists():
        print(f"SKIP {name} (not present locally)"); continue
    rows = read_jsonl(f); splits[name] = rows
    bad = validate_records(rows)
    print(f"{name}: {len(rows)} records, {len(bad)} invalid"); fail += len(bad)
f = proc / "test_inputs.jsonl"
if f.exists():
    bad = [(r["announcement_id"], validate_inputs_record(r)) for r in read_jsonl(f)]
    bad = [b for b in bad if b[1]]
    print(f"test_inputs: {len(bad)} invalid / leaking"); fail += len(bad)
leak = check_group_leakage(splits)
print("group leakage:", leak or "none"); fail += len(leak)
fx = p("data/fixtures/fixtures.jsonl")
if fx.exists():
    bad = validate_records(read_jsonl(fx)); print(f"fixtures: {len(bad)} invalid"); fail += len(bad)
import json  # noqa: E402
mf = p("docs/data_release_manifest.json")
if mf.exists():
    for n, h in json.loads(mf.read_text())["file_hashes"].items():
        fp = p(h["path"])
        if fp.exists() and sha256(fp) != h["sha256"]:
            print(f"HASH MISMATCH {n}"); fail += 1
sys.exit(1 if fail else 0)
