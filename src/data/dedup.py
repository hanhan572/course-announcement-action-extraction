"""Exact and near-duplicate detection (shingle Jaccard + union-find grouping)."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def exact_hash(t: str) -> str:
    return hashlib.sha256(norm_text(t).encode()).hexdigest()


def shingles(t: str, k: int = 3) -> set[str]:
    w = re.findall(r"\w+", t.lower())
    if len(w) <= k:
        return {" ".join(w)}
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def near_dup_pairs(texts: list[str], threshold: float = 0.8, k: int = 3) -> list[tuple[int, int, float]]:
    sh = [shingles(t, k) for t in texts]
    index = defaultdict(list)
    for i, s in enumerate(sh):
        for g in s:
            index[g].append(i)
    pairs = {}
    for i, s in enumerate(sh):
        cand = defaultdict(int)
        for g in s:
            for j in index[g]:
                if j > i:
                    cand[j] += 1
        for j in cand:
            sim = jaccard(s, sh[j])
            if sim >= threshold:
                pairs[(i, j)] = sim
    return [(i, j, s) for (i, j), s in sorted(pairs.items())]


def group_ids(texts: list[str], prefix: str, threshold: float = 0.8, k: int = 3) -> list[str]:
    """Union exact + near duplicates; return one group id per text."""
    parent = list(range(len(texts)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    seen = {}
    for i, t in enumerate(texts):
        h = exact_hash(t)
        if h in seen:
            union(i, seen[h])
        else:
            seen[h] = i
    for i, j, _ in near_dup_pairs(texts, threshold, k):
        union(i, j)
    roots, out = {}, []
    for i in range(len(texts)):
        r = find(i)
        roots.setdefault(r, f"{prefix}_{len(roots):06d}")
        out.append(roots[r])
    return out


def cross_contamination(train_texts, test_texts, threshold=0.8, k=3):
    """Pairs (train_idx, test_idx, sim) with near-duplicate overlap across sets."""
    allt = list(train_texts) + list(test_texts)
    n = len(train_texts)
    return [(i, j - n, s) for i, j, s in near_dup_pairs(allt, threshold, k) if i < n <= j]
