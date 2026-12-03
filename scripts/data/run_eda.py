"""EDA. Synthetic-only stats are public; real label-based EDA goes to results/data_sealed/ (git-ignored)
and must not influence model or generation decisions.

  python scripts/data/run_eda.py synthetic
  python scripts/data/run_eda.py all        # includes authentic test gold (sealed output)
"""
import sys

from _common import load_cfg, p
from src.data.eda import summarize
from src.data.records import read_jsonl

cfg = load_cfg()
proc = p(cfg["paths"]["processed_dir"])
splits = {"train": read_jsonl(proc / "train.jsonl"), "validation": read_jsonl(proc / "validation.jsonl")}
if (sys.argv[1] if len(sys.argv) > 1 else "synthetic") == "all":
    splits["real_test"] = read_jsonl(proc / "test_gold.jsonl")
    out = p("results/data_sealed")
else:
    out = p("results/data")
print(summarize(splits, out).to_string()); print("figures ->", out)
