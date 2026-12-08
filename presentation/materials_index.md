# Presentation Materials Index

Repository materials used for the final slides and video. The final deck has 10 slides: Evelyn presents
slides 1–4, Royce slides 5–6 and Jacey slides 7–10; the slides and video are submitted separately.

## Figures

| Use | File |
|---|---|
| Dataset sizes / label distribution / lengths (synthetic) | `results/data/fig01_dataset_sizes.png`, `fig02_action_label_distribution.png`, `fig03_announcement_lengths.png` |
| Tasks per announcement, deadline types | `results/data/fig04_tasks_per_announcement.png`, `fig05_deadline_types.png` |
| TF-IDF features, baseline confusion matrices | `results/baselines/fig03_tfidf_features.png`, `fig02_confusion_matrices.png` |
| BiLSTM learning curves | `results/neural/fig01_classifier_learning_curves.png`, `fig02_tagger_learning_curves.png` |
| System architecture | `results/final/fig07_system_architecture.png` |
| Main comparison (classification / spans / records) | `results/final/fig01_model_classification_comparison.png`, `fig02_span_f1_comparison.png`, `fig03_complete_record_comparison.png` |
| Synthetic → real drop | `results/final/fig04_synthetic_real_generalization.png` |
| Test confusion matrices | `results/final/fig05_test_confusion_matrices.png` |
| Error categories | `results/final/fig06_error_category_distribution.png` |

Tables: `results/final/model_comparison.csv`, `validation_test_comparison.csv`, `bootstrap_ci.csv`,
`paired_bootstrap_differences.csv`, `domain_shift_statistics.csv`, `error_category_summary.csv`.
Error examples: `results/final/error_examples.md`.

## Original suggested structure (planning draft; the final deck has 10 slides)

| Slide | Content | Suggested presenter |
|---|---|---|
| 1 | Problem and motivation; example announcement → to-do list | Evelyn |
| 2 | Research question; synthetic train / authentic test design; sequential workflow and sealed labels | Evelyn |
| 3 | Dataset construction and annotation: 870/218 synthetic, 290 authentic; LLM pre-annotation + review; agreement 0.34 kappa | Evelyn |
| 4 | Classical baselines: keyword rules, TF-IDF + LogReg, shared extraction/linking/normalization | Royce |
| 5 | Neural model: GloVe, BiLSTM classifier, announcement-level BIO tagger, dropout/early stopping, ablation | Jacey |
| 6 | Main results: synthetic validation vs authentic test table | Jacey |
| 7 | Generalization and error analysis: drop of 0.6–0.7 record F1, domain statistics, error categories | Jacey / Royce |
| 8 | Live demo, limitations, conclusion | all |

## Evidence-based key messages

* On synthetic validation all models look strong (action F1 0.92–0.97, record F1 0.76–0.83).
* On authentic announcements action F1 falls to 0.49–0.55 and record F1 to 0.06–0.19.
* Keyword rules transfer best for spans and records; the BiLSTM is best on synthetic classification but worst on
  authentic extraction (intervals exclude zero for span and record F1 vs keyword rules).
* Authentic announcements are twice as long, have far fewer tasks (38% vs 90% of announcements) and fewer
  deadlines (41% vs 92% of tasks); training-vocabulary OOV is 14% vs 3%.
* Authentic labels are themselves uncertain (blind re-annotation task-record F1 0.08), so the size of the gap is
  uncertain too.
* Do not claim the neural model is better, that synthetic data is better than authentic data (not tested), or
  that any difference is statistically significant beyond what `paired_bootstrap_differences.csv` shows.

## Demo

```bash
streamlit run src/pipeline/demo_app.py
```

Built-in invented examples cover multiple tasks with informational and optional content, a relative and
cross-sentence deadline, and missing and ambiguous deadlines. Switch the model selector to show that the three
models disagree. Do not show authentic course announcements publicly.

## Key limitations to state

Domain shift, 290-announcement test set from 20 courses, single annotator with low agreement, rule-based
normalization and linking, supplied sentence boundaries, single neural seed.
