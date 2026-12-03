# Data Contract (schema 1.0)

All datasets are JSON Lines, one announcement per line. Implemented and enforced by `src/data/records.py` and `src/data/validate.py`.

## Record

```json
{
  "announcement_id": "syn_000001", "source": "synthetic", "group_id": "syn_group_000001",
  "posted_at": "2026-12-03T09:00:00-05:00", "timezone": "America/New_York",
  "text": "Please submit Homework 4 by December 8.",
  "sentences": [{"sentence_id": 0, "text": "Please submit Homework 4 by December 8.", "start": 0, "end": 39, "actionable": 1}],
  "entities": [
    {"entity_id": "e1", "sentence_id": 0, "type": "TASK", "start": 7, "end": 24, "text": "submit Homework 4"},
    {"entity_id": "e2", "sentence_id": 0, "type": "DEADLINE", "start": 28, "end": 38, "text": "December 8"}],
  "task_records": [{"task_entity_id": "e1", "deadline_entity_id": "e2", "deadline_normalized": "2026-12-08"}]
}
```

## Rules

- Offsets are zero-based, end-exclusive, relative to the full announcement text; sentence/entity text equals `text[start:end]`.
- `announcement_id` is globally unique; `source` is `synthetic` or `real`; `group_id` groups duplicate/related announcements and a group never crosses splits.
- `posted_at` is timezone-aware ISO 8601 or null; `timezone` is an IANA id or null.
- `actionable` is integer 0/1. Entity types: `TASK`, `DEADLINE`. Entities must not overlap, belong to exactly one sentence, and align with token boundaries.
- Task records may link entities across sentences. No deadline -> `deadline_entity_id = null`. Ambiguous/unresolvable -> `deadline_normalized = null`.
- Date-only deadlines: `YYYY-MM-DD`. Explicit times: timezone-aware ISO 8601 when timezone known, otherwise timezone-free ISO datetime. Never invent a time for a date-only deadline.
- Every required task appears in `task_records`. Optional or negated actions are not tasks.

## Tokenization and BIO

Regex `r"\w+(?:['’]\w+)*|[^\w\s]"` with full-announcement offsets (`src.data.records.tokenize`).
Labels: `O, B-TASK, I-TASK, B-DEADLINE, I-DEADLINE`, derived from character spans by `src.data.records.bio_labels`.
All models use the supplied sentence boundaries.

## Files

- `data/processed/train.jsonl`, `validation.jsonl`: synthetic, fully annotated.
- `data/processed/test_inputs.jsonl`: authentic, label-free (id, source, group_id, text, posted_at, timezone, sentence boundaries only).
- `data/processed/test_gold.jsonl`: authentic, fully annotated. Sealed until models are frozen.
