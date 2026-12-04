# Prompt for Codex: LLM pre-annotation of authentic announcements

Paste everything below the line into Codex, run from the repository root (`course-announcement-action-extraction`).
Prerequisite: `data/interim/real_clean.jsonl` exists locally (git-ignored). Do NOT re-run `clean_real.py` (it would change IDs).

---

You are helping with a graduate NLP project (Duke IDS703). Work only inside this repository. Use Python 3.11+ with the existing `.venv` if present.

## Goal
Pre-annotate the ~290 anonymized authentic course announcements in `data/interim/real_clean.jsonl` (one JSON object per line: `announcement_id`, `group_id`, `posted_at`, `timezone`, `text`). Write one line per announcement to `data/interim/real_llm_preannotations.jsonl`:

```json
{"announcement_id": "real_000000", "tasks": [
  {"task_text": "submit Homework 4", "deadline_text": "December 8", "deadline_normalized": "2026-12-08"}
]}
```

`tasks` is `[]` when the announcement has no required student action. These are PRE-annotations that a human will review; they are not ground truth. Do not write to `real_annotations.jsonl`.

## Read first
- `docs/annotation_guidelines.md` and `docs/data_contract.md` (follow them exactly).
- `src/data/records.py` (`build_record`) and `src/data/validate.py` (`validate_record`).

## Annotation rules (summary)
- TASK = minimal contiguous span, copied EXACTLY from the text, expressing a REQUIRED student action (e.g. "submit Homework 4"). Not optional, recommended, negated ("no need to ..."), or purely informational items. Conditional requirements for a subgroup are tasks; keep the span to the contiguous action.
- DEADLINE = temporal expression, copied EXACTLY from the text, that applies to a required task. Exclude leading prepositions: "Friday", not "by Friday". Unrelated dates (office hours, past events) are not deadlines. If a deadline was revised, use the current one. A deadline may be in a different sentence than its task. Several tasks may share one deadline string.
- `deadline_text` null when no deadline. A span must lie inside ONE sentence (sentences end at . ! ? or newline) and must not overlap other spans.
- `deadline_normalized`: `YYYY-MM-DD` for date-only; ISO 8601 with offset only when a clock time is stated (use the record's `timezone`, handle daylight saving); `null` if ambiguous or unresolvable ("soon", "sometime next week", a bare date without a resolvable year). today = local date of `posted_at`; tomorrow = +1 day. Resolve a weekday to the next occurrence strictly after the posting date only when unambiguous. Never invent a time for a date-only deadline.
- Titles are not in `text`. Placeholders like [PERSON], [EMAIL], [PRIVATE_URL] must stay as they are.

## Procedure
1. Process announcements in batches (for example 10 per step). Read each text yourself and decide the annotation; do NOT write rule-based or regex heuristics that guess labels, and do not call any external API.
2. After each batch, validate: for every record call `build_record(...)` with the clean record's fields and your `tasks`, then `validate_record(...)`. Fix any `SpanError`/errors by correcting the span text, not by skipping.
3. Append finished lines to `data/interim/real_llm_preannotations.jsonl`; make the script resumable (skip IDs already written).
4. At the end print: number of announcements, number with at least one task, number of tasks, number of tasks with a deadline, number with `deadline_normalized == null`, and any IDs you were unsure about (list them in `data/interim/real_llm_preannotation_uncertain.txt`).
5. Do not modify any other file. Do not commit. Do not print announcement texts into any log that is committed.

## Honesty
Do not claim these labels are human-verified. Report anything you could not annotate.
