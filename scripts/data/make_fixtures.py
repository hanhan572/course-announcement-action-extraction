"""Create validated artificial fixtures in data/fixtures/fixtures.jsonl (offsets resolved programmatically)."""
from _common import load_cfg, p  # noqa: F401
from src.data.records import build_record, write_jsonl
from src.data.validate import validate_record

TZ, T0 = "America/New_York", "2026-12-03T09:00:00-05:00"
CASES = [
    ("Please submit Homework 4 by December 8.",
     [dict(task_text="submit Homework 4", deadline_text="December 8", deadline_normalized="2026-12-08")]),
    ("Lecture slides are now available.", []),
    ("Complete the survey.", [dict(task_text="Complete the survey", deadline_text=None, deadline_normalized=None)]),
    ("Submit Homework 3 and complete the survey by Monday, December 7.",
     [dict(task_text="Submit Homework 3", deadline_text="Monday, December 7", deadline_normalized="2026-12-07"),
      dict(task_text="complete the survey", deadline_text="Monday, December 7", deadline_normalized="2026-12-07")]),
    ("Please finish the quiz. It is due tomorrow.",
     [dict(task_text="finish the quiz", deadline_text="tomorrow", deadline_normalized="2026-12-04")]),
    ("You may attend the optional review session. You do not need to submit the worksheet.", []),
    ("Submit the essay sometime next week.",
     [dict(task_text="Submit the essay", deadline_text="sometime next week", deadline_normalized=None)]),
]
rows = []
for i, (text, tasks) in enumerate(CASES):
    rec, w = build_record(f"fixture_{i:03d}", "synthetic", f"fixture_group_{i:03d}", T0, TZ, text, tasks)
    errs = validate_record(rec)
    assert not errs and not w, (text, errs, w)
    rows.append(rec)
n = write_jsonl(p("data/fixtures/fixtures.jsonl"), rows)
print(f"wrote {n} validated fixtures")
