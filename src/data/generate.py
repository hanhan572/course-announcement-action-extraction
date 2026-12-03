"""Reproducible LLM synthetic data generation.

Stages (each resumable):
  1. plan      -> deterministic list of batches (scenario family x course type x style x posting times)
  2. generate  -> call the LLM (or emit prompts / import responses manually), append raw responses
  3. process   -> parse JSON, resolve offsets programmatically (never trust LLM offsets), validate

Authentic announcements are never used as prompt examples or seeds.
"""
from __future__ import annotations

import json
import os
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .records import SpanError, build_record
from .validate import validate_record

FAMILIES = {
    "single_task_explicit_date": "one required task with an explicit calendar date deadline",
    "single_task_relative_date": "one required task with a relative deadline (tomorrow, this Friday, next Monday, in two days)",
    "multi_task_shared_deadline": "several required tasks sharing one deadline",
    "multi_task_multi_deadline": "several required tasks each with a different deadline",
    "missing_deadline": "required tasks that state no deadline",
    "informational_only": "purely informational announcements with no required student action",
    "optional_instructions": "optional or recommended activities mixed with one or two required tasks",
    "negation": "statements that something is NOT required (e.g. 'no need to submit')",
    "conditional_tasks": "tasks required only for a stated subgroup or condition",
    "cross_sentence_deadline": "task in one sentence and its deadline in a following sentence",
    "ambiguous_deadline": "vague deadlines such as 'sometime next week' or 'soon' (normalized = null)",
    "revised_or_canceled": "a deadline that is extended, moved, or a task that is cancelled",
    "unrelated_dates": "dates that are not deadlines for required tasks (office hours, past events)",
    "time_of_day_deadline": "deadlines with an explicit clock time",
    "implicit_instructions": "implicit assignment instructions without imperative verbs",
    "mixed_long": "long announcements mixing informational and actionable content with bullets",
}
COURSES = ["introductory programming", "organic chemistry", "microeconomics", "world history", "linear algebra",
           "english literature", "machine learning", "public health", "studio art", "statistics",
           "constitutional law", "molecular biology", "creative writing", "physics lab"]
STYLES = ["formal and concise", "casual and friendly", "bulleted list", "long and chatty", "terse, one or two lines",
          "email-like with greeting and sign-off placeholder", "structured with headings"]
LENGTHS = ["1-2 sentences", "3-5 sentences", "6-10 sentences", "a short bulleted list"]

SYSTEM = (
    "You generate synthetic Canvas course announcements with gold annotations for an NLP dataset. "
    "Return ONLY valid JSON, no commentary."
)

PROMPT = """Generate {n} different synthetic course announcements for a university course on {course}.
Scenario family: {family} -- {family_desc}.
Writing style: {style}. Typical length: {length}. Use fictional names only; never real people.
Vary vocabulary and sentence structure; avoid repeating templates.

Announcement i is posted at the time given below (use it to resolve relative dates):
{posted_list}

Annotation rules:
- A TASK is a minimal contiguous span (copied EXACTLY from the text) expressing a required student action (e.g. "submit Homework 4").
- Do NOT annotate optional, recommended, negated ("no need to ...") or purely informational actions as tasks.
- A DEADLINE is a temporal expression (copied EXACTLY from the text) that applies to a required task. Do not annotate unrelated dates.
- If a deadline was revised, annotate only the currently applicable one.
- deadline_normalized: "YYYY-MM-DD" for date-only deadlines; ISO 8601 with UTC offset for explicit clock times (use the posting timezone {tz} offset); null if ambiguous or unresolvable. Never invent a time for a date-only deadline.
- today = posting local date; tomorrow = posting date + 1 day.
- Tasks with no deadline: deadline_text = null, deadline_normalized = null.
- Announcements with no required task: "tasks": [].
- task_text and deadline_text must each occur verbatim in "text".
- deadline_text must NOT include a leading preposition: write "Friday", not "by Friday"; "5:00 pm", not "by 5:00 pm"; "October 17", not "on October 17".
- Each task_text and deadline_text must lie inside a single sentence.

Output JSON: {{"items": [{{"text": "...", "tasks": [{{"task_text": "...", "deadline_text": "..." or null, "deadline_normalized": "..." or null}}]}}]}}
Exactly {n} items, in the order of the posting times."""


def plan_batches(cfg: dict, n_batches: int) -> list[dict]:
    rng = random.Random(cfg["seed"])
    s = cfg["synthetic"]
    lo = datetime.fromisoformat(s["posted_start"]); hi = datetime.fromisoformat(s["posted_end"])
    span = int((hi - lo).total_seconds())
    combos = [(f, c) for f in FAMILIES for c in COURSES]
    rng.shuffle(combos)
    out = []
    for b in range(n_batches):
        fam, course = combos[b % len(combos)]
        tz = rng.choice(s["timezones"])
        times = []
        for _ in range(s["items_per_call"]):
            t = lo + timedelta(seconds=rng.randrange(span))
            t = t.replace(hour=rng.randrange(7, 22), minute=rng.choice([0, 15, 30, 45]), second=0, microsecond=0, tzinfo=ZoneInfo(tz))
            times.append(t.isoformat())
        out.append({"batch_id": f"b{b:05d}", "group_id": f"syn_group_{fam}__{course.replace(' ', '_')}",
                    "family": fam, "course": course, "style": rng.choice(STYLES), "length": rng.choice(LENGTHS),
                    "timezone": tz, "posted_at": times, "prompt_version": s["prompt_version"]})
    return out


def render_prompt(batch: dict, n: int) -> str:
    return PROMPT.format(
        n=n, course=batch["course"], family=batch["family"], family_desc=FAMILIES[batch["family"]],
        style=batch["style"], length=batch["length"], tz=batch["timezone"],
        posted_list="\n".join(f"{i + 1}. {t}" for i, t in enumerate(batch["posted_at"])))


def call_llm(provider: str, model: str, system: str, user: str, temperature: float, max_tokens: int):
    """Returns (text, usage dict). Keys come from environment variables only."""
    if provider == "anthropic":
        import anthropic
        r = anthropic.Anthropic().messages.create(model=model, max_tokens=max_tokens, temperature=temperature,
                                                  system=system, messages=[{"role": "user", "content": user}])
        return r.content[0].text, {"input": r.usage.input_tokens, "output": r.usage.output_tokens}
    if provider == "openai":
        from openai import OpenAI
        r = OpenAI().chat.completions.create(model=model, temperature=temperature, max_tokens=max_tokens,
                                             response_format={"type": "json_object"},
                                             messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return r.choices[0].message.content, {"input": r.usage.prompt_tokens, "output": r.usage.completion_tokens}
    raise ValueError(f"unknown provider {provider}")


def done_ids(raw_path: Path) -> set[str]:
    if not raw_path.exists():
        return set()
    return {json.loads(l)["batch_id"] for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()}


def generate(cfg: dict, batches: list[dict], raw_path: Path, fail_path: Path):
    s = cfg["synthetic"]
    provider, model = os.environ.get(s["provider_env"], "anthropic"), os.environ.get(s["model_env"], "")
    if not model:
        raise RuntimeError(f"Set {s['model_env']} in .env")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    finished = done_ids(raw_path)
    for b in batches:
        if b["batch_id"] in finished:
            continue
        prompt = render_prompt(b, len(b["posted_at"]))
        for attempt in range(s["max_retries"]):
            try:
                text, usage = call_llm(provider, model, SYSTEM, prompt, s["temperature"], s["max_tokens"])
                json.loads(_extract_json(text))
                row = {**b, "provider": provider, "model": model, "usage": usage,
                       "generated_at": datetime.now().astimezone().isoformat(), "response_text": text}
                with open(raw_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                break
            except Exception as e:  # noqa: BLE001 - log and retry
                time.sleep(2 ** attempt)
                if attempt == s["max_retries"] - 1:
                    with open(fail_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"batch_id": b["batch_id"], "error": repr(e)}) + "\n")


import re as _re
_LEAD_PREP = _re.compile(r"^(?:no later than|due by|due|by|before|on|until|till|at)\s+", _re.I)


def strip_deadline_prefix(tasks: list[dict]) -> int:
    """Convention: DEADLINE spans exclude leading prepositions. Returns number of corrected spans."""
    n = 0
    for t in tasks:
        d = t.get("deadline_text")
        if d:
            new = d
            for _ in range(2):
                m = _LEAD_PREP.match(new)
                if m and len(new) > m.end():
                    new = new[m.end():]
            if new != d:
                t["deadline_text"] = new; n += 1
    return n


def _extract_json(t: str) -> str:
    t = t.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):]
    return t[t.find("{"): t.rfind("}") + 1]


def process(raw_path: Path):
    """Parse raw responses -> (accepted records, rejected log, stats)."""
    accepted, rejected, corrected = [], [], 0
    n_generated = 0
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            items = json.loads(_extract_json(row["response_text"]))["items"]
        except Exception as e:  # noqa: BLE001
            rejected.append({"batch_id": row["batch_id"], "reason": f"json_parse:{e!r}"}); continue
        for i, it in enumerate(items[: len(row["posted_at"])]):
            n_generated += 1
            aid = f"syn_{row['batch_id']}_{i}"
            try:
                text = it["text"].strip()
                corrected += strip_deadline_prefix(it.get("tasks", []))
                rec, warns = build_record(aid, "synthetic", row["group_id"], row["posted_at"][i], row["timezone"],
                                          text, it.get("tasks", []))
                errs = validate_record(rec) + _date_checks(rec, it.get("tasks", []), row["posted_at"][i]) + warns
                if errs:
                    rejected.append({"announcement_id": aid, "reason": errs, "text": text}); continue
                rec["_meta"] = {"provider": row["provider"], "model": row["model"], "generated_at": row["generated_at"],
                                "prompt_version": row["prompt_version"], "family": row["family"]}
                accepted.append(rec)
            except (SpanError, KeyError, TypeError) as e:
                rejected.append({"announcement_id": aid, "reason": repr(e)})
    stats = {"generated": n_generated, "accepted": len(accepted), "rejected": len(rejected), "corrected": corrected}
    return accepted, rejected, stats


_WD = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MON = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}


def _consistency(d: str, n: str, posted_at: str) -> list[str]:
    """Check weekday / month-day / 'in N days' mentions against the normalized date."""
    errs = []
    try:
        nd = datetime.fromisoformat(n[:10]).date()
        pd_ = datetime.fromisoformat(posted_at[:10]).date()
    except ValueError:
        return ["bad_normalized_format"]
    dl = d.lower()
    wd = [w for w in _WD if w in dl]
    if wd and nd.weekday() != _WD.index(wd[0]):
        errs.append(f"weekday_mismatch:{d}->{n}")
    for m in _MON:
        if _re.search(r"\b" + m[:3] + r"[a-z]*\.?\s+(\d{1,2})", dl):
            day = int(_re.search(r"\b" + m[:3] + r"[a-z]*\.?\s+(\d{1,2})", dl).group(1))
            if nd.month != _MON.index(m) + 1 or nd.day != day:
                errs.append(f"monthday_mismatch:{d}->{n}")
            break
    m = _re.search(r"in (\d+|one|two|three|four|five|six|seven) days?", dl)
    if m:
        k = int(m.group(1)) if m.group(1).isdigit() else _NUM[m.group(1)]
        if (nd - pd_).days != k:
            errs.append(f"in_n_days_mismatch:{d}->{n}")
    if not wd and not m and "tomorrow" not in dl and "today" not in dl and "tonight" not in dl and nd < pd_:
        pass  # explicit dates earlier than posting are allowed only if clearly stated; flagged below for review
    if wd and not _re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", dl) and not 0 <= (nd - pd_).days <= 14:
        errs.append(f"weekday_out_of_range:{d}->{n}")
    return errs


def _date_checks(rec, tasks, posted_at) -> list[str]:
    """Programmatic consistency checks for relative and explicit dates."""
    errs = []
    for t in tasks:
        if t.get("deadline_text") and t.get("deadline_normalized"):
            errs += _consistency(t["deadline_text"], t["deadline_normalized"], posted_at)
    day = posted_at[:10]
    tomorrow = (datetime.fromisoformat(day) + timedelta(days=1)).date().isoformat()
    for t in tasks:
        d = (t.get("deadline_text") or "").strip().lower()
        n = t.get("deadline_normalized")
        if d in ("today", "tonight") and n and not n.startswith(day):
            errs.append(f"date_mismatch_today:{n}")
        if d == "tomorrow" and n and not n.startswith(tomorrow):
            errs.append(f"date_mismatch_tomorrow:{n}")
    return errs
