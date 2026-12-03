"""Authorized, read-only Canvas collection (GET requests only, personal access token)."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import requests


class CanvasClient:
    def __init__(self, base_url=None, token=None, timeout=30, max_retries=5):
        self.base = (base_url or os.environ.get("CANVAS_BASE_URL", "")).rstrip("/")
        self.token = token or os.environ.get("CANVAS_TOKEN", "")
        if not self.base or not self.token:
            raise RuntimeError("Set CANVAS_BASE_URL and CANVAS_TOKEN (see .env.example).")
        self.timeout, self.max_retries = timeout, max_retries
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {self.token}"

    def _get(self, url, params=None):
        for attempt in range(self.max_retries):
            try:
                r = self.s.get(url, params=params, timeout=self.timeout)
            except requests.RequestException:
                time.sleep(2 ** attempt); continue
            remaining = r.headers.get("X-Rate-Limit-Remaining")
            if r.status_code in (403, 429) and ("rate" in r.text.lower() or remaining == "0"):
                time.sleep(5 * (attempt + 1)); continue
            if r.status_code >= 500:
                time.sleep(2 ** attempt); continue
            r.raise_for_status()
            if remaining is not None and float(remaining) < 50:
                time.sleep(1)
            return r
        raise RuntimeError(f"Canvas request failed after retries: {url}")

    def paginate(self, path, params=None):
        url, params = f"{self.base}{path}", params or {}
        while url:
            r = self._get(url, params)
            yield from r.json()
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
            url, params = (m.group(1) if m else None), None

    def courses(self):
        return list(self.paginate("/api/v1/courses", {"enrollment_state": "active", "per_page": 100}))

    def announcements(self, course_id, start_date, end_date, per_page=50):
        return list(self.paginate("/api/v1/announcements", {
            "context_codes[]": f"course_{course_id}", "start_date": start_date,
            "end_date": end_date, "per_page": per_page, "active_only": "true"}))


def collect(cfg: dict, out_path: Path) -> dict:
    """Write raw announcements (minimal metadata) to out_path (JSONL, local only)."""
    c = CanvasClient(timeout=cfg["timeout_s"], max_retries=cfg["max_retries"])
    ids = cfg.get("course_ids") or [x["id"] for x in c.courses()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = {"courses": len(ids), "per_course": {}, "total": 0}
    with open(out_path, "w", encoding="utf-8") as f:
        for cid in ids:
            try:
                anns = c.announcements(cid, cfg["start_date"], cfg["end_date"], cfg["per_page"])
            except requests.HTTPError as e:
                stats["per_course"][str(cid)] = f"error:{e.response.status_code}"; continue
            for a in anns:
                f.write(json.dumps({
                    "raw_id": f"canvas_{a['id']}", "course_ref": f"course_{cid}",
                    "posted_at": a.get("posted_at") or a.get("created_at"),
                    "html": a.get("message", "")}, ensure_ascii=False) + "\n")
            stats["per_course"][str(cid)] = len(anns)
            stats["total"] += len(anns)
    return stats


def import_exports(src_dir: Path, out_path: Path) -> dict:
    """Fallback: import manually saved announcements (.html/.txt/.json) from an authorized export."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for p in sorted(src_dir.rglob("*")):
            if p.suffix.lower() in (".html", ".htm", ".txt"):
                rows = [{"raw_id": f"import_{p.stem}", "posted_at": None, "html": p.read_text(encoding="utf-8", errors="replace")}]
            elif p.suffix.lower() == ".json":
                d = json.loads(p.read_text(encoding="utf-8"))
                d = d if isinstance(d, list) else [d]
                rows = [{"raw_id": f"import_{p.stem}_{i}", "posted_at": x.get("posted_at"),
                         "html": x.get("message") or x.get("html") or x.get("text", "")} for i, x in enumerate(d)]
            else:
                continue
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    return {"imported": n}
