"""Local Streamlit annotation tool for authentic announcements.

  streamlit run scripts/data/annotate_app.py

Reads data/interim/real_clean.jsonl. Progress is saved to data/interim/real_annotations.jsonl
(or real_reannotations.jsonl in blind re-annotation mode). Every label requires a human click
on "Confirm & save"; suggestions are only pre-fills.
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.data.records import SpanError, build_record, read_jsonl, split_sentences  # noqa: E402
from src.data.validate import validate_record  # noqa: E402

INTERIM = ROOT / "data/interim"
SUGGEST = re.compile(r"\b(please|must|submit|complete|turn in|upload|read|sign up|register|bring|finish|due|should)\b", re.I)

st.set_page_config(page_title="Announcement annotator", layout="wide")
mode = st.sidebar.radio("Pass", ["primary", "blind re-annotation (10% subset)"])
BLIND = mode.startswith("blind")
mk = "b" if BLIND else "p"   # widget keys differ per mode so primary pre-fills can never leak into blind mode
src = read_jsonl(INTERIM / "real_clean.jsonl")
if BLIND:
    st.sidebar.warning("BLIND mode: no pre-filled labels. Annotate from the text alone; do not look at your earlier labels.")
    ids = sorted(r["announcement_id"] for r in src)
    keep = set(random.Random(42).sample(ids, max(1, len(ids) // 10)))
    src = [r for r in src if r["announcement_id"] in keep]
    store = INTERIM / "real_reannotations.jsonl"
else:
    store = INTERIM / "real_annotations.jsonl"


def load_store() -> dict:
    return {r["announcement_id"]: r for r in read_jsonl(store)} if store.exists() else {}


def save(rec):
    d = load_store(); d[rec["announcement_id"]] = rec
    store.write_text("\n".join(json.dumps(v, ensure_ascii=False) for v in d.values()) + "\n", encoding="utf-8")


PRE_PATH = INTERIM / "real_llm_preannotations.jsonl"
PRE = {r["announcement_id"]: r for r in read_jsonl(PRE_PATH)} if PRE_PATH.exists() else {}
done = load_store()


def _specs_from_saved(rec: dict) -> list[dict]:
    """Turn an already-confirmed record back into task specs (incl. occurrence index) for prefilling."""
    ents = {e["entity_id"]: e for e in rec["entities"]}
    txt, out = rec["text"], []
    for tr in rec["task_records"]:
        t = ents[tr["task_entity_id"]]
        d = ents.get(tr["deadline_entity_id"]) if tr["deadline_entity_id"] else None

        def occ(e):
            k, i = 0, txt.find(e["text"])
            while i != -1 and i < e["start"]:
                k += 1; i = txt.find(e["text"], i + 1)
            return k
        out.append({"task_text": t["text"], "task_occ": occ(t), "deadline_text": d["text"] if d else None,
                    "deadline_occ": occ(d) if d else 0, "deadline_normalized": tr["deadline_normalized"]})
    return out


st.sidebar.write(f"Confirmed: {len(done)} / {len(src)}")
only_todo = st.sidebar.checkbox("Only unannotated", True)
if not BLIND:
    st.sidebar.caption("For adjudication: untick \"Only unannotated\" and pick the ADJUDICATION filter.")
UNC_PATH = INTERIM / "real_llm_preannotation_uncertain.txt"
UNC = set(UNC_PATH.read_text().split()) if UNC_PATH.exists() else set()


def _problem_ids() -> set:
    bad = set()
    for aid_, pr in PRE.items():
        r_ = next((x for x in src if x["announcement_id"] == aid_), None)
        if r_ is None:
            continue
        try:
            rec_, w_ = build_record(aid_, "real", r_["group_id"], r_["posted_at"], r_["timezone"], r_["text"], pr["tasks"])
            if validate_record(rec_) or w_:
                bad.add(aid_)
        except SpanError:
            bad.add(aid_)
    return bad


flt = "All" if BLIND else st.sidebar.radio("Filter", ["All", "LLM uncertain", "Validation errors / warnings", "LLM found NO task", "LLM found tasks", "ADJUDICATION: blind-pass disagreements"])
if flt == "LLM uncertain":
    keep_ids = UNC
elif flt == "Validation errors / warnings":
    keep_ids = _problem_ids()
elif flt == "LLM found NO task":
    keep_ids = {k for k, v in PRE.items() if not v["tasks"]}
elif flt.startswith("ADJUDICATION"):
    _bd = INTERIM / "blind_disagreements.txt"
    keep_ids = set(_bd.read_text().split()) if _bd.exists() else set()
elif flt == "LLM found tasks":
    keep_ids = {k for k, v in PRE.items() if v["tasks"]}
else:
    keep_ids = None
view = [r for r in src if not (only_todo and r["announcement_id"] in done) and (keep_ids is None or r["announcement_id"] in keep_ids)]
st.sidebar.write(f"In this view: {len(view)}")
if not view:
    st.success("All announcements annotated in this pass."); st.stop()
if "_next_item" in st.session_state:          # set by "Confirm & save" to jump to the next announcement
    st.session_state["item"] = st.session_state.pop("_next_item")
st.session_state["item"] = max(1, min(int(st.session_state.get("item", 1)), len(view)))
idx = st.sidebar.number_input("Item", 1, len(view), key="item") - 1
rec_in = view[idx]
aid = rec_in["announcement_id"]
st.subheader(f"{aid}  (group {rec_in['group_id']})")
st.text_area("Text (read-only)", rec_in["text"], height=220, disabled=True, key=f"t_{mk}_{aid}")

if not BLIND and (INTERIM / "real_reannotations.jsonl").exists():
    _bl = {r["announcement_id"]: r for r in read_jsonl(INTERIM / "real_reannotations.jsonl")}
    if aid in _bl and flt.startswith("ADJUDICATION"):
        _e = {e["entity_id"]: e["text"] for e in _bl[aid]["entities"]}
        st.warning("Blind-pass labels for this announcement (your earlier independent annotation)")
        st.json({"actionable_sentences": [s_["sentence_id"] for s_ in _bl[aid]["sentences"] if s_["actionable"]],
                 "tasks": [{"task": _e[t["task_entity_id"]], "deadline": _e.get(t["deadline_entity_id"]), "normalized": t["deadline_normalized"]} for t in _bl[aid]["task_records"]]})

saved = done.get(aid) if not BLIND else None
if saved:
    st.success("Showing your SAVED annotation for this announcement (not the LLM pre-fill). Edit if needed and Confirm & save to overwrite.")
sents = split_sentences(rec_in["text"])
st.markdown("**Sentences — tick the ones that are actionable (a concrete required student action)**")
act = {}
for s in sents:
    if saved:
        _dflt = bool(next((x["actionable"] for x in saved["sentences"] if x["sentence_id"] == s["sentence_id"]), 0))
    elif aid in PRE and not BLIND:
        _dflt = any(t["task_text"] in s["text"] for t in PRE[aid]["tasks"])
    else:
        _dflt = bool(SUGGEST.search(s["text"])) and not BLIND
    act[s["sentence_id"]] = st.checkbox(f"[{s['sentence_id']}] {s['text']}", value=_dflt, key=f"a_{mk}_{aid}_{s['sentence_id']}")

pre_tasks = _specs_from_saved(saved) if saved else (PRE[aid]["tasks"] if (aid in PRE and not BLIND) else [])
if pre_tasks and not saved:
    st.info("Fields are pre-filled by an LLM. Check every span against the text, fix errors, then Confirm & save.")
n = st.number_input("Number of required tasks", 0, 10, len(pre_tasks) if pre_tasks else sum(act.values()), key=f"n_{mk}_{aid}")
tasks = []
for i in range(int(n)):
    c = st.columns([3, 1, 3, 1, 2, 1, 1])
    pt = pre_tasks[i] if i < len(pre_tasks) else {}
    tt = c[0].text_input(f"Task {i + 1} span (exact text)", value=pt.get("task_text") or "", key=f"tt_{mk}_{aid}_{i}")
    to = c[1].number_input("occ", 0, 9, int(pt.get("task_occ", 0)), key=f"to_{mk}_{aid}_{i}")
    dt = c[2].text_input("Deadline span (exact, blank = none)", value=pt.get("deadline_text") or "", key=f"dt_{mk}_{aid}_{i}")
    do = c[3].number_input("occ ", 0, 9, int(pt.get("deadline_occ", 0)), key=f"do_{mk}_{aid}_{i}")
    nm = c[4].text_input("Normalized (YYYY-MM-DD / ISO)", value=pt.get("deadline_normalized") or "", key=f"nm_{mk}_{aid}_{i}")
    c[5].write("ambiguous?"); amb = c[5].checkbox("", key=f"amb_{mk}_{aid}_{i}")
    if tt:
        tasks.append({"task_text": tt, "task_occurrence": int(to), "deadline_text": dt or None,
                      "deadline_occurrence": int(do) if dt else None,
                      "deadline_normalized": None if (amb or not nm or not dt) else nm})

if st.button("Preview / validate"):
    try:
        rec, w = build_record(aid, "real", rec_in["group_id"], rec_in["posted_at"], rec_in["timezone"], rec_in["text"], tasks)
        errs = validate_record(rec)
        st.json({"warnings": w, "errors": errs, "entities": rec["entities"], "task_records": rec["task_records"]})
    except SpanError as e:
        st.error(str(e))

if st.button("Confirm & save", type="primary"):
    try:
        rec, w = build_record(aid, "real", rec_in["group_id"], rec_in["posted_at"], rec_in["timezone"], rec_in["text"], tasks)
        # honour manual actionable ticks (a sentence can be actionable without a task span only if ticked)
        for s in rec["sentences"]:
            s["actionable"] = 1 if (act.get(s["sentence_id"]) or s["actionable"]) else 0
        errs = validate_record(rec)
        if errs:
            st.error(errs)
        else:
            rec["_confirmed_by_human"] = True
            rec["_label_source"] = ("llm_preannotation_human_adjudicated" if saved else "llm_preannotation_human_reviewed") if (aid in PRE and not BLIND) else "human"
            if not only_todo:
                st.session_state["_next_item"] = idx + 2   # view does not shrink when "Only unannotated" is off
            save(rec); st.toast(f"Saved {aid}: {len(rec['task_records'])} task(s)", icon="✅"); st.rerun()
    except SpanError as e:
        st.error(str(e))
