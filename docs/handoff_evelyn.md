# Handoff: Evelyn -> Royce (one-time)

- **Repository:** https://github.com/hanhan572/course-announcement-action-extraction
- **Branch / commit:** `main`, tag `stage1-data-final` (`git log -1 stage1-data-final`). Note: only `test_gold.jsonl` changed after the earlier tag `stage1-data-complete` (10 adjudicated announcements); train, validation and test_inputs are identical
- **Counts (`docs/data_release_manifest.json`):** train 870, validation 218 (synthetic); test 290 (authentic); groups 176 / 44 / 282
- **Paths:** `data/processed/train.jsonl`, `data/processed/validation.jsonl` are in the repo.
- **Restricted data:** the authentic `test_inputs.jsonl` (label-free) and `test_gold.jsonl` are NOT in the repo (git-ignored). Evelyn shares `test_inputs.jsonl` with Royce through a private course-approved channel (the link is sent directly to Royce and is deliberately not stored in this public repo) and `test_gold.jsonl` only with Jacey after the models are frozen. Check integrity with the SHA-256 values in the manifest.
- **Install:** `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- **Validate:** `python scripts/data/validate_all.py && pytest tests/data` (skips files that are not present locally)
- **Reproduce synthetic data:** `python scripts/data/synthetic.py process` needs raw responses; regenerating needs an LLM key or the manual-import flow (see `README.md`). The released files are the reference; do not regenerate them.
- **Test-label isolation:** procedural, not technical. Royce uses train/validation and `test_inputs.jsonl` only; Jacey opens `test_gold.jsonl` only after freezing both model families. Do not tune on the test set. Document this honestly as held-out evaluation by workflow, not a technically blind test.
- **Data contract / policy:** `docs/data_contract.md`, `docs/annotation_guidelines.md`, `docs/data_card.md`
- **Assumptions:** shared tokenizer regex and BIO labels in `src/data/records.py`; sentence boundaries are supplied; DEADLINE spans exclude leading prepositions ("Friday", not "by Friday"); weekday deadlines resolve to the next occurrence strictly after the posting date; timestamps use America/New_York.
- **Known limitations:** see `docs/data_card.md` (LLM-generated train labels, small 290-record test set, LLM pre-annotated then human-reviewed test labels (10 adjudicated after a blind check), low intra-annotator agreement on a 29-record blind subset (noisy test labels), heuristic anonymization, expected domain shift).
- **Finished deliverables:** repo, data contract, annotation guidelines, validated train/validation/test files, manifest with hashes, synthetic EDA (`results/data/`), data card, dataset report, contribution and LLM usage logs.
