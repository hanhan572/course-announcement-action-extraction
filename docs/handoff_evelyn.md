# Handoff: Evelyn -> Royce (one-time)

STATUS: TEMPLATE. Fill every TODO from real results before handing off.

- Repository URL: TODO
- Branch / commit: `main` @ TODO
- Counts (from `data_release_manifest.json`): train TODO, validation TODO, test TODO
- Paths: `data/processed/train.jsonl`, `validation.jsonl`; label-free `test_inputs.jsonl` via TODO channel
- Restricted data access: TODO (course-approved private location). No credentials in this repo.
- Install: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- Validate: `python scripts/data/validate_all.py && pytest tests/data`
- Reproduce synthetic data: see `README.md` (needs your own LLM key; outputs already provided)
- Test-label isolation: Royce uses train/validation + `test_inputs.jsonl` only; Jacey opens `test_gold.jsonl` only after freezing models. Procedural (honor-system) isolation unless TODO.
- References: `docs/data_contract.md`, `docs/annotation_guidelines.md`, `docs/data_card.md`
- Assumptions and limitations: TODO (see data card)
- Finished deliverables: TODO
