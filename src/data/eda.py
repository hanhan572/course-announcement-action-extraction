"""Descriptive statistics and English-language figures."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .records import tokenize

EXPLICIT_RE = re.compile(r"\d{1,2}[/-]\d{1,2}|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b\s*\d{1,2}", re.I)
OPTIONAL_RE = re.compile(r"\b(optional|may|recommend\w*|encouraged|not required)\b", re.I)
NEG_RE = re.compile(r"\b(no need|do not need|don't need|not required|need not|won't need)\b", re.I)


def deadline_kind(rec, tr) -> str:
    if tr["deadline_entity_id"] is None:
        return "missing"
    if tr["deadline_normalized"] is None:
        return "ambiguous"
    ent = next(e for e in rec["entities"] if e["entity_id"] == tr["deadline_entity_id"])
    return "explicit" if EXPLICIT_RE.search(ent["text"]) else "relative"


def per_announcement(rows: list[dict]) -> pd.DataFrame:
    out = []
    for r in rows:
        tasks = [e for e in r["entities"] if e["type"] == "TASK"]
        dls = [e for e in r["entities"] if e["type"] == "DEADLINE"]
        kinds = [deadline_kind(r, tr) for tr in r["task_records"]]
        out.append({
            "source": r["source"], "n_chars": len(r["text"]), "n_tokens": len(tokenize(r["text"])),
            "n_sentences": len(r["sentences"]), "n_actionable": sum(s["actionable"] for s in r["sentences"]),
            "n_tasks": len(tasks), "n_deadlines": len(dls),
            "task_len": [len(tokenize(e["text"])) for e in tasks], "deadline_len": [len(tokenize(e["text"])) for e in dls],
            "sent_len": [len(tokenize(s["text"])) for s in r["sentences"]],
            "kinds": kinds, "has_optional": bool(OPTIONAL_RE.search(r["text"])), "has_negation": bool(NEG_RE.search(r["text"])),
        })
    return pd.DataFrame(out)


def summarize(splits: dict[str, list[dict]], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, frames = [], {}
    for name, recs in splits.items():
        df = per_announcement(recs)
        frames[name] = df
        kinds = pd.Series([k for ks in df["kinds"] for k in ks]) if len(df) else pd.Series(dtype=str)
        rows.append({
            "split": name, "n_announcements": len(df),
            "n_sentences": int(df["n_sentences"].sum()), "actionable_rate": df["n_actionable"].sum() / max(1, df["n_sentences"].sum()),
            "mean_chars": df["n_chars"].mean(), "mean_tasks": df["n_tasks"].mean(), "mean_deadlines": df["n_deadlines"].mean(),
            "tasks_missing_deadline": int((kinds == "missing").sum()), "explicit": int((kinds == "explicit").sum()),
            "relative": int((kinds == "relative").sum()), "ambiguous": int((kinds == "ambiguous").sum()),
            "optional_mentions": int(df["has_optional"].sum()), "negation_mentions": int(df["has_negation"].sum()),
        })
    pd.DataFrame(rows).to_csv(out_dir / "split_statistics.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "dataset_summary.csv", index=False)
    _figures(frames, out_dir)
    return pd.DataFrame(rows)


def _figures(frames: dict[str, pd.DataFrame], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(frames)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(names, [len(frames[n]) for n in names]); ax.set_ylabel("Announcements"); ax.set_title("Dataset size by split")
    fig.tight_layout(); fig.savefig(out / "fig01_dataset_sizes.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(names, [frames[n]["n_actionable"].sum() / max(1, frames[n]["n_sentences"].sum()) for n in names])
    ax.set_ylabel("Fraction of sentences actionable"); ax.set_title("Actionable vs informational")
    fig.tight_layout(); fig.savefig(out / "fig02_action_label_distribution.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for n in names:
        ax.hist(frames[n]["n_tokens"], bins=30, alpha=0.5, label=n, density=True)
    ax.set_xlabel("Tokens per announcement"); ax.set_ylabel("Density"); ax.legend(); ax.set_title("Announcement length")
    fig.tight_layout(); fig.savefig(out / "fig03_announcement_lengths.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for n in names:
        vc = frames[n]["n_tasks"].value_counts(normalize=True).sort_index()
        ax.plot(vc.index, vc.values, marker="o", label=n)
    ax.set_xlabel("Tasks per announcement"); ax.set_ylabel("Fraction"); ax.legend(); ax.set_title("Tasks per announcement")
    fig.tight_layout(); fig.savefig(out / "fig04_tasks_per_announcement.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    cats = ["explicit", "relative", "ambiguous", "missing"]
    w = 0.8 / max(1, len(names))
    for i, n in enumerate(names):
        ks = pd.Series([k for x in frames[n]["kinds"] for k in x])
        tot = max(1, len(ks))
        ax.bar([j + i * w for j in range(4)], [(ks == c).sum() / tot for c in cats], w, label=n)
    ax.set_xticks([j + w * (len(names) - 1) / 2 for j in range(4)]); ax.set_xticklabels(cats)
    ax.set_ylabel("Fraction of tasks"); ax.legend(); ax.set_title("Deadline types")
    fig.tight_layout(); fig.savefig(out / "fig05_deadline_types.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for n in names:
        sl = [x for l in frames[n]["task_len"] for x in l]
        if sl:
            ax.hist(sl, bins=range(1, 15), alpha=0.5, label=n, density=True)
    ax.set_xlabel("TASK span length (tokens)"); ax.legend(); ax.set_title("Synthetic vs authentic task span length")
    fig.tight_layout(); fig.savefig(out / "fig06_domain_comparison.png", dpi=150); plt.close(fig)
