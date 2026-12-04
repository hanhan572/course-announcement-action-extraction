"""HTML-to-text conversion, whitespace normalization and PII redaction for real announcements.

Redaction is heuristic. Every cleaned record is written with a review report so a human
must confirm privacy before annotation (see scripts/data/clean_real.py).
"""
from __future__ import annotations

import html
import re
from pathlib import Path

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\")]+", re.I)
GREETING_RE = re.compile(r"\b(Dear|Hi|Hello|Hey|Professor|Prof\.|Dr\.|Mr\.|Ms\.|Mrs\.)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)")
INLINE_SIGNOFF_RE = re.compile(r"\b(Best(?: regards)?|Thanks|Thank you|Regards|Sincerely|Cheers|Best wishes)[,!.]?\s+(?:Prof(?:essor|\.)?\s+|Dr\.\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*$")
SIGNOFF_RE = re.compile(r"(?im)^(best|thanks|thank you|regards|sincerely|cheers)[,!]?\s*\n+\s*([A-Z][\w.\- ]{1,40})\s*$")


def html_to_text(raw: str) -> str:
    if "<" not in raw:
        return html.unescape(raw)
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(raw, "html.parser")
    for t in soup(["script", "style"]):
        t.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for li in soup.find_all("li"):
        li.insert_before("\n- ")
    for p in soup.find_all(["p", "div", "h1", "h2", "h3", "h4", "ul", "ol", "tr"]):
        p.insert_before("\n")
        p.append("\n")
    return soup.get_text()


def normalize_whitespace(t: str) -> str:
    t = t.replace(" ", " ").replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def load_names(path) -> list[str]:
    p = Path(path)
    if not p.exists():
        return []
    return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def redact(text: str, names: list[str], student_id_regex: str = r"\b\d{7,10}\b") -> tuple[str, dict]:
    counts = {"EMAIL": 0, "PRIVATE_URL": 0, "STUDENT_ID": 0, "PERSON": 0}

    def sub(pattern, repl, key, s, flags=0):
        s, n = re.subn(pattern, repl, s, flags=flags)
        counts[key] += n
        return s

    text = sub(EMAIL_RE.pattern, "[EMAIL]", "EMAIL", text)
    text = sub(URL_RE.pattern, "[PRIVATE_URL]", "PRIVATE_URL", text, re.I)
    text = sub(student_id_regex, "[STUDENT_ID]", "STUDENT_ID", text)
    for n in sorted(names, key=len, reverse=True):
        text = sub(r"\b" + re.escape(n) + r"\b", "[PERSON]", "PERSON", text, re.I)
    text, n = GREETING_RE.subn(lambda m: f"{m.group(1)} [PERSON]", text)
    counts["PERSON"] += n
    text, n = SIGNOFF_RE.subn(lambda m: f"{m.group(1)}\n[PERSON]", text)
    counts["PERSON"] += n
    text, n = INLINE_SIGNOFF_RE.subn(lambda m: f"{m.group(1)} [PERSON]", text)
    counts["PERSON"] += n
    return text, counts


def clean_announcement(raw_html: str, names: list[str], student_id_regex: str) -> tuple[str, dict]:
    text = normalize_whitespace(html_to_text(raw_html))
    return redact(text, names, student_id_regex)
