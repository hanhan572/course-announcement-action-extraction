import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.clean import redact
from src.data.dedup import group_ids
from src.data.records import SpanError, bio_labels, build_record, to_test_input
from src.data.split import group_split
from src.data.validate import check_group_leakage, validate_inputs_record, validate_record

TXT = "Please submit Homework 4 by December 8."


def rec(text=TXT, tasks=None):
    tasks = tasks or [dict(task_text="submit Homework 4", deadline_text="December 8", deadline_normalized="2026-12-08")]
    r, w = build_record("a1", "synthetic", "g1", "2026-12-03T09:00:00-05:00", "America/New_York", text, tasks)
    return r, w


def test_contract_example_offsets():
    r, w = rec()
    assert (r["entities"][0]["start"], r["entities"][0]["end"]) == (7, 24)
    assert (r["entities"][1]["start"], r["entities"][1]["end"]) == (28, 38)
    assert r["sentences"][0]["end"] == 39 and r["sentences"][0]["actionable"] == 1
    assert validate_record(r) == [] and w == []


def test_bio():
    r, _ = rec()
    labels = [l for _, _, _, l in bio_labels(r)[0]]
    assert labels == ["O", "B-TASK", "I-TASK", "I-TASK", "O", "B-DEADLINE", "I-DEADLINE", "O"]


def test_shared_deadline_and_cross_sentence():
    r, _ = rec("Submit Homework 3 and complete the survey by Monday.", [
        dict(task_text="Submit Homework 3", deadline_text="Monday", deadline_normalized="2026-12-07"),
        dict(task_text="complete the survey", deadline_text="Monday", deadline_normalized="2026-12-07")])
    assert len([e for e in r["entities"] if e["type"] == "DEADLINE"]) == 1
    assert validate_record(r) == []
    r, _ = rec("Please finish the quiz. It is due tomorrow.",
               [dict(task_text="finish the quiz", deadline_text="tomorrow", deadline_normalized="2026-12-04")])
    assert [s["actionable"] for s in r["sentences"]] == [1, 0] and validate_record(r) == []


def test_missing_text_raises():
    try:
        rec(tasks=[dict(task_text="nonexistent", deadline_text=None, deadline_normalized=None)])
        assert False
    except SpanError:
        pass


def test_validator_catches_corruption():
    r, _ = rec()
    bad = copy.deepcopy(r); bad["entities"][0]["end"] += 1
    assert validate_record(bad)
    bad = copy.deepcopy(r); bad["task_records"][0]["deadline_normalized"] = "12/08/2026"
    assert validate_record(bad)


def test_test_inputs_have_no_labels():
    r, _ = rec()
    ti = to_test_input(r)
    assert validate_inputs_record(ti) == []
    assert "entities" not in ti and "actionable" not in ti["sentences"][0]


def test_group_split_no_leakage_and_deterministic():
    rows = [{"announcement_id": str(i), "group_id": f"g{i % 10}"} for i in range(100)]
    a = group_split(rows, 0.2, 42); b = group_split(rows, 0.2, 42)
    assert a == b and not check_group_leakage({"train": a[0], "val": a[1]})


def test_dedup_groups():
    g = group_ids(["Submit HW 4 by Friday please.", "submit hw 4 by friday please.", "Lecture slides posted."], "g")
    assert g[0] == g[1] != g[2]


def test_redaction():
    t, c = redact("Email me at jane@duke.edu or see https://canvas.duke.edu/x. Dear Smith, ID 12345678. Ask Bob Lee.", ["Bob Lee"])
    assert "[EMAIL]" in t and "[PRIVATE_URL]" in t and "[STUDENT_ID]" in t and "Bob Lee" not in t
