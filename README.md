# Course Announcement Action Extraction

IDS703 (Duke) final project, Custom Track. Converts Canvas course announcements into structured student to-do lists
(action classification, TASK/DEADLINE span extraction, date normalization).

**Research question:** Can NLP models trained on LLM-generated synthetic data generalize to authentic course announcements?

Team: Evelyn Wang (Stage 1, data), Royce Zhang (Stage 2, classical NLP + evaluation), Jacey Dai (Stage 3, neural NLP + integration).

## Setup (Python 3.11)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-data.txt
cp .env.example .env   # fill in locally; never commit
```

## Data

See `docs/data_contract.md`, `docs/annotation_guidelines.md`, `docs/data_card.md`, `docs/dataset_report.md`
and the one-time handoff in `docs/handoff_evelyn.md`.

Data pipeline (all scripts in `scripts/data/`):

```bash
python scripts/data/make_fixtures.py                # validated artificial fixtures
python scripts/data/collect_canvas.py api           # or: import --src <dir>
python scripts/data/clean_real.py                   # clean, anonymize, dedup, privacy report
python scripts/data/synthetic.py generate --batches 6 && python scripts/data/synthetic.py process   # pilot
python scripts/data/synthetic.py generate --batches 700 && python scripts/data/synthetic.py process # scale
python scripts/data/audit_sample.py                 # manual audit sample
streamlit run scripts/data/annotate_app.py          # human annotation of real data
python scripts/data/finalize_real.py
python scripts/data/build_release.py                # split + manifest
python scripts/data/run_eda.py synthetic
python scripts/data/validate_all.py && pytest tests/data
```

Raw/intermediate Canvas data (`data/raw`, `data/interim`, `data/sealed`) is git-ignored. The anonymized authentic `data/processed/test_inputs.jsonl` is in the repo; `test_gold.jsonl` lives only in branch `sealed/test-gold` until models are frozen.
