# Final Submission Checklist

## Official deliverables

| # | Deliverable | Status | Location |
|---|---|---|---|
| 1 | Slide deck, 5–10 slides | Done: 10 slides (PDF); each member made their own section | submitted separately; materials: [`presentation/materials_index.md`](../presentation/materials_index.md) |
| 2 | Presentation video, 5–10 minutes | In progress: one segment per member (about 7.5 minutes in total), to be combined | submitted separately (YouTube link or file upload) |
| 3 | All project code | Done | this repository (`main`) |
| 4 | Work process, contributions and LLM usage document | Done | [`docs/final_contributions.md`](final_contributions.md) |

Verify the exact Canvas deadline and submission format before submitting.

## Stage 3 technical checklist

- [x] Repository, handoffs, data contract, annotation guidelines and manifests reviewed
- [x] Release hashes (train, validation, test_inputs; test_gold after the freezes) match `data_release_manifest.json`
- [x] Existing Stage 1 and Stage 2 tests pass
- [x] Neural preprocessing (shared tokenizer, BIO conversion, offset-preserving decoding, round-trip tests)
- [x] Vocabulary from training text plus the GloVe word list only
- [x] GloVe 6B-100d embeddings with documented source, license and download script
- [x] BiLSTM action classifier; BiLSTM BIO tagger; dropout; early stopping; validation checkpointing
- [x] Validation search, threshold and inference-policy selection, embedding ablation (validation only)
- [x] Neural freeze (`docs/model_freeze_neural.json`) committed and pushed before the gold branch was fetched
- [x] Label-free authentic BiLSTM predictions validated; baseline predictions verified against their manifest
- [x] All three models scored with the shared evaluator on synthetic validation and authentic test
- [x] Classification, strict span, complete-record and normalization metrics with denominators
- [x] Paired group-level bootstrap intervals
- [x] Synthetic-to-real comparison, error analysis, final figures (`results/final/`)
- [x] End-to-end CLI and Streamlit demo for all three models
- [x] Neural report, final analysis, contributions, LLM logs, README, reproduction script
- [x] No credentials, raw Canvas data, or authentic gold committed (`test_gold.jsonl` stays git-ignored)
- [x] Slides (Stage 4)
- [ ] Video: combine the three segments and submit (Stage 4)
- [x] Presentation-stage note in `final_contributions.md` section 5
