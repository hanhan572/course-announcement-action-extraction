"""Synthetic data generation (pilot -> validate -> scale).

  python scripts/data/synthetic.py generate --batches 6          # pilot via API
  python scripts/data/synthetic.py process                       # parse + validate + stats
  python scripts/data/synthetic.py generate --batches 700        # scale (resumes automatically)
  python scripts/data/synthetic.py emit-prompts --batches 700    # manual fallback (no API)
  python scripts/data/synthetic.py import-responses --dir data/interim/manual_responses
Outputs go to data/interim/ (raw responses, accepted, rejected, stats).
"""
import argparse
import json
from datetime import datetime

from _common import load_cfg, p
from src.data import generate as g
from src.data.records import write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["generate", "process", "emit-prompts", "import-responses"])
ap.add_argument("--batches", type=int)
ap.add_argument("--dir")
ap.add_argument("--model", default="manual-unknown", help="model that produced manual responses")
a = ap.parse_args()
cfg = load_cfg()
s = cfg["synthetic"]
interim = p(cfg["paths"]["interim_dir"])
raw, fail = interim / "synthetic_raw.jsonl", interim / "synthetic_failed.jsonl"
n_batches = a.batches or s["pilot_calls"]

if a.cmd == "generate":
    g.generate(cfg, g.plan_batches(cfg, n_batches), raw, fail)
    print("raw responses:", len(g.done_ids(raw)))
elif a.cmd == "emit-prompts":
    out = interim / "manual_prompts"; out.mkdir(parents=True, exist_ok=True)
    plan = g.plan_batches(cfg, n_batches)
    for b in plan:
        (out / f"{b['batch_id']}.txt").write_text(g.SYSTEM + "\n\n" + g.render_prompt(b, len(b["posted_at"])), encoding="utf-8")
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"wrote {len(plan)} prompts to {out}. Paste each into an LLM, save reply as <batch_id>.json in data/interim/manual_responses/")
elif a.cmd == "import-responses":
    plan = {b["batch_id"]: b for b in json.loads((interim / "manual_prompts" / "plan.json").read_text())}
    done = g.done_ids(raw)
    for f in sorted(p(a.dir).glob("*.json")):
        b = plan[f.stem]
        if b["batch_id"] in done:
            continue
        row = {**b, "provider": "manual-import", "model": a.model,
               "usage": None, "generated_at": datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat(),
               "response_text": f.read_text(encoding="utf-8")}
        with open(raw, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("imported; run `process`. Record the real model name in docs/llm_usage/evelyn.md")
else:
    acc, rej, stats = g.process(raw)
    rows = [json.loads(l) for l in raw.read_text().splitlines() if l.strip()]
    tin = sum((r["usage"] or {}).get("input", 0) for r in rows)
    tout = sum((r["usage"] or {}).get("output", 0) for r in rows)
    pr = s["price_per_mtok"]
    stats.update({"api_calls": len(rows), "input_tokens": tin, "output_tokens": tout,
                  "est_cost_usd": round(tin / 1e6 * pr["input"] + tout / 1e6 * pr["output"], 4),
                  "models": sorted({r["model"] for r in rows}), "prompt_version": s["prompt_version"]})
    write_jsonl(interim / "synthetic_accepted.jsonl", acc)
    write_jsonl(interim / "synthetic_rejected.jsonl", rej)
    (interim / "synthetic_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print("Manually audit a stratified sample: python scripts/data/audit_sample.py")
