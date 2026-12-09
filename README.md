# Course Announcement Action Extraction

IDS703 Natural Language Processing (Duke University) final project, Custom Track.
**Team:** Evelyn Wang (Stage 1, data) · Royce Zhang (Stage 2, classical NLP and evaluation) · Jacey Dai (Stage 3,
neural NLP and integration).

Course announcements mix general updates with required actions and deadlines. This system turns an announcement
into a structured to-do list: actionable-sentence classification, TASK/DEADLINE span extraction, task–deadline
linking and date normalization.

**Research question:** Can NLP models trained on LLM-generated synthetic data generalize to authentic course
announcements?

## Dataset

| Split | Source | Announcements | Groups | Sentences | Gold tasks |
|---|---|---:|---:|---:|---:|
| Train | LLM-generated (Claude Sonnet 5.5) | 870 | 176 | 3,699 | 1,022 |
| Validation | LLM-generated | 218 | 44 | 918 | 267 |
| Test | authentic Canvas announcements, 20 courses, anonymized | 290 | 282 | 1,567 | 194 |

Synthetic data is used for all training and model selection; authentic data only for the final test. See
[data contract](docs/data_contract.md), [annotation guidelines](docs/annotation_guidelines.md),
[data card](docs/data_card.md) and [dataset report](docs/dataset_report.md).

## System and models

![architecture](results/final/fig07_system_architecture.png)

1. **Keyword rules**: obligation/imperative cues and an action-verb lexicon, with optional/negation exclusions.
2. **TF-IDF + logistic regression**: word 1–2-gram TF-IDF sentence classifier.
3. **GloVe + BiLSTM**: GloVe 6B-100d embeddings, BiLSTM sentence classifier and announcement-level BiLSTM BIO
   tagger (`O, B/I-TASK, B/I-DEADLINE`) with dropout and early stopping.

All three share the rule-based linker, date normalizer, prediction validator and evaluator
(`src/postprocessing/`, `src/evaluation/`). Reports: [baseline](docs/baseline_report.md),
[neural](docs/neural_report.md), [final analysis](docs/final_analysis.md).

## Main results (authentic test, 290 announcements)

| Model | Action P | Action R | Action F1 | TASK F1 | DEADLINE F1 | Span F1 | Task-record F1 | Complete-record acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Keyword rules | **0.620** | 0.497 | **0.552** | **0.239** | **0.403** | **0.280** | **0.193** | 0.583 |
| TF-IDF + LogReg | 0.557 | 0.444 | 0.494 | 0.150 | 0.337 | 0.201 | 0.120 | **0.624** |
| GloVe + BiLSTM | 0.522 | **0.513** | 0.518 | 0.111 | 0.250 | 0.145 | 0.063 | 0.569 |

On synthetic validation the same models reach action F1 0.92–0.97 and task-record F1 0.76–0.83. All three drop
sharply on authentic announcements; the keyword rules transfer best for extraction and the BiLSTM worst
(paired group bootstrap intervals in `results/final/`). Complete-record accuracy is inflated by the 181 test
announcements without any gold task. Authentic labels have low intra-annotator agreement, so absolute test
scores are noisy. Discussion: [final analysis](docs/final_analysis.md).

## Repository structure

```
configs/            data.yaml, baselines.yaml, neural.yaml
data/processed/     train.jsonl, validation.jsonl, test_inputs.jsonl  (test_gold.jsonl: sealed branch, git-ignored)
src/data/           records, tokenizer, BIO derivation, validation, splitting (Stage 1)
src/baselines/      keyword rules, TF-IDF + LogReg, rule extraction (Stage 2)
src/postprocessing/ shared linker and date normalizer (Stage 2)
src/evaluation/     shared prediction validator and evaluator (Stage 2)
src/neural/         vocabulary/GloVe, preprocessing, BiLSTM models, training, inference (Stage 3)
src/pipeline/       unified 3-model system, CLI, Streamlit demo (Stage 3)
scripts/            data/, baselines/, neural/, integration/ entry points
tests/              data/, baselines/, neural/, integration/
models/             frozen baseline and neural artifacts
results/            data/ (EDA), baselines/, neural/, final/ (comparison, CIs, errors, figures)
docs/               contracts, reports, freezes, handoffs, contributions, LLM usage, checklist
presentation/       materials index for the slides and video
```

## Installation

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.neural.prepare_embeddings      # GloVe 6B-100d -> data/embeddings/ (~860 MB download, git-ignored)
```

## Data access

`train.jsonl`, `validation.jsonl` and the label-free `test_inputs.jsonl` are on `main`. Authentic labels are
kept in the `sealed/test-gold` branch and are only needed for final scoring:

```bash
git fetch origin refs/heads/sealed/test-gold:refs/remotes/origin/sealed/test-gold
git show origin/sealed/test-gold:data/processed/test_gold.jsonl > data/processed/test_gold.jsonl
shasum -a 256 data/processed/test_gold.jsonl     # must equal docs/data_release_manifest.json (57d5aba3…)
```

Raw Canvas exports are never committed. Do not redistribute the authentic text beyond this repository.

## Reproduction

```bash
python scripts/data/validate_all.py && python -m pytest -q tests          # data contract + all tests
python -m scripts.baselines.run train --run-dir ../baseline-reproduction  # Stage 2, synthetic only
python -m scripts.neural.run train --run-dir ../neural-reproduction       # Stage 3, synthetic only
python -m scripts.baselines.run test && python -m scripts.neural.run test # label-free authentic inference (frozen)
python -m scripts.integration.evaluate_all                                # needs test_gold.jsonl
python -m scripts.integration.domain_shift
python -m scripts.integration.error_analysis
python -m scripts.integration.make_figures
```

Or all at once (never overwrites frozen artifacts; final scoring runs only if the gold file is present):

```bash
python -m scripts.integration.reproduce_experiments
```

Synthetic data regeneration (Stage 1) needs an LLM and is not part of the default reproduction; see
`docs/handoff_evelyn.md`.

## Demo

```bash
streamlit run src/pipeline/demo_app.py
python -m src.pipeline.cli --model bilstm --posted-at 2026-12-03T09:00:00-05:00 --timezone America/New_York \
  --text "Please submit Homework 4 by December 8 at 11:59 PM. Lecture slides are posted."
```

Choose `keyword_rule`, `tfidf_logreg` or `bilstm`. Demo text is split with the Stage 1 sentence splitter;
benchmark scores use the supplied sentence boundaries. Use invented examples for public demos.

## Limitations

Large synthetic-to-real shift; small authentic test set from 20 courses; single-annotator, LLM-pre-annotated
authentic labels with low intra-annotator agreement; rule-based linking and normalization; supplied sentence
boundaries; one seed for the neural models. See [final analysis §12](docs/final_analysis.md).

## Final Presentation

The final presentation consists of a 10-slide deck and a combined
video covering the contributions of all three team members.

The slides and video are submitted separately through Canvas.

- Evelyn Wang: slides 1–4, research motivation and dataset construction.
- Royce Zhang: slides 5–6, classical baselines and evaluation.
- Jacey Dai: slides 7–10, neural models, final results, and demonstration.

See the [presentation materials index](presentation/materials_index.md)
and [final contributions and LLM usage](docs/final_contributions.md).

## Documentation

[Final contributions and LLM usage](docs/final_contributions.md) (official deliverable) ·
[submission checklist](docs/final_submission_checklist.md) · handoffs: [Evelyn](docs/handoff_evelyn.md),
[Royce](docs/handoff_royce.md), [Jacey](docs/handoff_jacey.md) · freezes:
[baselines](docs/model_freeze_baselines.json), [neural](docs/model_freeze_neural.json) ·
[presentation materials](presentation/materials_index.md)
