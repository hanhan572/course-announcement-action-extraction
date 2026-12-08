# Stage 3 handoff from Jacey to the team (technical work complete)

- **Repository:** https://github.com/hanhan572/course-announcement-action-extraction, branch `main`
  (Stage 3 merged from `feature/neural-nlp-integration`).
- **Neural freeze commit:** `12e92ce` (pushed before the authentic labels were fetched).
- **Data:** dataset v0.1.0, tag `stage1-data-final`: 870 train and 218 validation synthetic announcements,
  290 authentic test announcements; all SHA-256 hashes verified, including the sealed gold (`57d5aba3…`).
- **Models:** keyword rules and TF-IDF + logistic regression (Royce, frozen), GloVe 6B-100d + BiLSTM classifier and
  BiLSTM BIO tagger (Jacey, frozen); all share the linker, normalizer and evaluator.

## Main results (authentic test)

| Model | Action F1 | Span F1 | Task-record F1 | Complete-record acc. |
|---|---:|---:|---:|---:|
| Keyword rules | 0.552 | 0.280 | 0.193 | 0.583 |
| TF-IDF + LogReg | 0.494 | 0.201 | 0.120 | 0.624 |
| GloVe + BiLSTM | 0.518 | 0.145 | 0.063 | 0.569 |

Synthetic validation: action F1 0.92–0.97, record F1 0.76–0.83. Conclusion: training on LLM-generated data alone
transfers partially for sentence classification and poorly for exact to-do extraction; keyword rules transfer
best, the BiLSTM worst. Authentic labels are noisy (blind re-annotation task-record F1 0.08).

## Where things are

* Reports: `docs/final_analysis.md`, `docs/neural_report.md`, `docs/baseline_report.md`
* Official contributions + LLM document: `docs/final_contributions.md` (section 5 covers the presentation stage)
* Figures and tables: `results/final/` (fig01–fig07, CSVs, `error_examples.md`, `metric_definitions.md`)
* Presentation guide: `presentation/materials_index.md`; checklist: `docs/final_submission_checklist.md`
* Demo: `streamlit run src/pipeline/demo_app.py` or `python -m src.pipeline.cli --model bilstm --text "..."`
* Reproduction: `python -m scripts.integration.reproduce_experiments` (see README for data access)

## Known limitations

Large synthetic-to-real shift; small single-institution test set; single-annotator authentic labels with low
agreement; rule-based linking/normalization; supplied sentence boundaries; single neural seed. Erratum on the
freeze wording: `neural_report.md` §5.

## Remaining work (presentation only)

1. Build the 5–10 slide deck (suggested outline in `presentation/materials_index.md`).
2. Record the 5–10 minute video, including the demo.
3. Add a short factual note on slide/video work to `docs/final_contributions.md` section 5.
4. Submit on Canvas after checking the exact deadline.
