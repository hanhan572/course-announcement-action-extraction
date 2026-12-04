"""Group-aware splitting, manifest and hashing."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from .records import read_jsonl, to_test_input, write_jsonl
from .validate import check_group_leakage, validate_records


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def group_split(rows: list[dict], val_fraction: float, seed: int):
    groups = sorted({r["group_id"] for r in rows})
    random.Random(seed).shuffle(groups)
    target = val_fraction * len(rows)
    size = {g: 0 for g in groups}
    for r in rows:
        size[r["group_id"]] += 1
    val_groups, acc = set(), 0
    for g in groups:
        if acc >= target:
            break
        val_groups.add(g); acc += size[g]
    train = [r for r in rows if r["group_id"] not in val_groups]
    val = [r for r in rows if r["group_id"] in val_groups]
    return train, val


def strip_meta(rows):
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


def build_release(cfg: dict, synthetic: list[dict], real: list[dict], processed: Path, manifest_path: Path):
    train, val = group_split(strip_meta(synthetic), cfg["split"]["val_fraction"], cfg["split"]["seed"])
    real = strip_meta(real)
    n_train = write_jsonl(processed / "train.jsonl", train)
    n_val = write_jsonl(processed / "validation.jsonl", val)
    n_in = write_jsonl(processed / "test_inputs.jsonl", [to_test_input(r) for r in real])
    n_gold = write_jsonl(processed / "test_gold.jsonl", real)
    splits = {"train": train, "validation": val, "test": real}
    validation = {
        "record_errors": {k: len(validate_records(v)) for k, v in splits.items()},
        "cross_split_group_leakage": check_group_leakage(splits),
    }
    files = {n: {"path": str((processed / n).as_posix()), "sha256": sha256(processed / n)}
             for n in ("train.jsonl", "validation.jsonl", "test_inputs.jsonl", "test_gold.jsonl")}
    manifest = {
        "dataset_version": cfg["dataset_version"], "schema_version": cfg["schema_version"],
        "split_seed": cfg["split"]["seed"],
        "counts": {"train": n_train, "validation": n_val, "test_inputs": n_in, "test_gold": n_gold},
        "group_counts": {k: len({r["group_id"] for r in v}) for k, v in splits.items()},
        "file_hashes": files, "validation_results": validation,
        "data_access_restrictions": {
            "train/validation": "synthetic; published in this repo",
            "test_inputs": "authentic Canvas text (heuristically anonymized); published in this repo (data/processed/test_inputs.jsonl) by the owner's decision",
            "test_gold": "authentic labels; kept OFF main in branch sealed/test-gold; to be opened by Jacey only after both model families are frozen (procedural isolation)",
        },
        "locating_datasets": "train/validation/test_inputs are in data/processed/ on main. test_gold.jsonl is only in the "
                             "git branch sealed/test-gold (see docs/handoff_evelyn.md).",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
