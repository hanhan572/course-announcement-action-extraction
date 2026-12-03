"""Parse Canvas 'Announcements' page prints (PDF) into raw announcement records.

Each announcement is: [initials] / title / "(https://canvas.../discussion_topics/ID) N Sections" / body / "Posted on:" / date.
The page prints dates in the viewer's profile timezone, so posted_at is localized with `display_tz` (assumption, documented).
"""
from __future__ import annotations

import re
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

NOISE = [
    re.compile(r"^\d{1,2}/\d{1,2}/\d{2}, \d{1,2}:\d{2} [AP]M$"),
    re.compile(r"^Announcements:"),
    re.compile(r"^https?://\S+/announcements$"),
    re.compile(r"^\d+/\d+$"),
    re.compile(r"^How do you like BetterCampus\?$"),
    re.compile(r"^(All|Search\.\.\.|Mark All as Read|External Feeds|Reply)$"),
    re.compile(r"^\(\d+ Users?\)$"),
    re.compile(r"^[A-Z]{2,3}$"),            # author initials badge
]
URL_LINE = re.compile(r"^\(https?://[^)\s]*discussion_topics/(\d+)\)\s*(All Sections|\d+ Sections?)?\s*$")
URL_START = re.compile(r"^\(https?://\S*discussion_topics/(\d+)\)")
DATE_RE = re.compile(r"^[A-Z][a-z]{2} \d{1,2}, \d{4}, \d{1,2}:\d{2} [AP]M$")


def pdf_text(path: Path) -> str:
    return subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True, check=True).stdout


def parse_announcements(text: str, display_tz: str = "America/New_York") -> list[dict]:
    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if l and not any(p.match(l) for p in NOISE)]
    out, block = [], []
    i = 0
    while i < len(lines):
        if lines[i] == "Posted on:" and i + 1 < len(lines) and DATE_RE.match(lines[i + 1]):
            dt = datetime.strptime(lines[i + 1], "%b %d, %Y, %I:%M %p").replace(tzinfo=ZoneInfo(display_tz))
            rec = _block(block)
            if rec:
                rec["posted_at"] = dt.isoformat()
                out.append(rec)
            block, i = [], i + 2
            continue
        block.append(lines[i]); i += 1
    return out


def _block(block: list[str]) -> dict | None:
    for k, l in enumerate(block):
        m = URL_START.match(l)
        if m:
            title = " ".join(block[:k]).strip()
            rest = block[k + 1:]
            # URL line may carry "All Sections"/"N Sections" trailer or wrap onto the next line
            tail = re.sub(r"^\(https?://\S*\)\s*", "", l)
            if tail and not re.fullmatch(r"(All Sections|\d+ Sections?)", tail):
                rest = [tail] + rest
            body = " ".join(rest).strip()
            body = re.sub(r"\s+", " ", body)
            if len(body.split()) < 3:
                return None
            return {"discussion_id": m.group(1), "title": title, "body": body}
    return None


def import_pdfs(src_dir: Path, display_tz: str = "America/New_York") -> list[dict]:
    rows = []
    for f in sorted(src_dir.glob("Announcements_*.pdf")):
        course = re.sub(r"^Announcements_\s*", "", f.stem)
        for j, a in enumerate(parse_announcements(pdf_text(f), display_tz)):
            rows.append({"raw_id": f"pdf_{a['discussion_id']}", "course_ref": course, "posted_at": a["posted_at"],
                         "title": a["title"], "html": a["body"]})
    return rows
