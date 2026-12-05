# Classical Baseline Report

## Research question and data

Can models trained on LLM-generated synthetic announcements generalize to authentic course announcements? The keyword classifier provides an inspectable reference. TF-IDF logistic regression tests whether sparse learned features improve sentence classification. Both models use the same rules for extracting entities and assembling task records. This lets us measure gains in sentence classification and extraction separately.

Evelyn's release is dataset v0.1.0, schema 1.0, tag **stage1-data-final**. The synthetic training split contains 870 announcements, 176 groups, and 3,699 sentences (920 actionable). Validation contains 218 announcements, 44 groups, and 918 sentences (257 actionable). The pipeline verifies SHA-256 hashes against the release manifest and checks group disjointness. Stage 2 used synthetic training and validation for all development and selection, then produced 290 label-free authentic predictions per model after freezing. Authentic scoring is part of Stage 3.

## Models and feature selection

**Keyword rules.** The classifier looks for an imperative or an obligation followed by a configured action verb or phrase. It also recognizes some assignment-due constructions. It scopes exclusions to clauses using optional, negated, and informational cues, and keeps required clauses when the same sentence contains an optional clause. A condition can restrict who is required to act. The lexicon and patterns in [baselines.yaml](../configs/baselines.yaml) were developed from synthetic examples. Trigger and exclusion logic is deterministic, which makes individual decisions traceable to the text.

**TF-IDF logistic regression.** The scikit-learn Pipeline lowercases the supplied sentences, applies the shared token regex, and computes L2-normalized sublinear TF-IDF. Term frequency represents how much a term occurs within a sentence. Inverse document frequency downweights terms that occur across many training sentences. Logistic regression maps weighted features to a binary probability through a linear log-odds score. Feature coefficients show which terms move that score up or down. Fixed n-grams capture some local negation, while unseen language, longer dependencies, and cross-sentence references remain difficult.

The search used word unigrams or unigrams plus bigrams, minimum document frequency 1 or 2, no class weighting or balanced weighting, and C values 0.5, 2, 8, and 32. Each of the 32 fitted pipelines was evaluated at thresholds 0.25, 0.35, 0.45, 0.50, 0.55, 0.65, and 0.75 (224 settings). The selection criterion was positive-class F1 on synthetic validation. Ties favored higher precision, then a threshold nearer 0.50, then the first configuration in grid order. The selected training-only fit uses unigrams and bigrams, min_df 1, balanced weights, C 32, liblinear, seed 42, and threshold 0.65. The pipeline vocabulary and IDF were fitted on training data only.

## Shared extraction and normalization

The shared classical extractor proposes TASK spans within predicted actionable sentences. It finds verb phrases or implicit assignment instructions, separates coordinated tasks when each has its own object, and stops at temporal, clause, or explanatory boundaries. DEADLINE candidates use temporal patterns and contextual cues. They can come from informational sentences near a task. The linker handles shared trailing dates, separate local deadlines, deadline headers, short cross-sentence references, and common revisions. It uses the original spans and their sentence IDs, with lexical overlap, coordination, and proximity within three sentences. It preserves tasks with no linked deadline.

The normalizer uses the announcement's local posting date and IANA timezone. Weekdays, including the recognized “this” and “next” forms, use the first occurrence strictly after posting. Stage 2 defines an unambiguous missing year as a valid on-or-after posting date within 183 days, including a year rollover. Numeric slash dates use U.S. month/day order. Explicit dates retain date-only precision. Datetime output uses an explicit numeric, UTC/GMT, or recognized U.S. offset when present, otherwise the IANA zone or posting offset if available. Clock times without a resolvable date, ambiguous or nonexistent DST wall times, vague dates, and calendar references with insufficient context normalize to null.

## Evaluation

- Sentence scores treat actionable as positive. Accuracy uses all sentences. The confusion matrix is **[[TN, FP], [FN, TP]]**, with gold labels as rows.
- Entity scores use exact matches on announcement ID, type, start, and end. Overall micro and per-type precision, recall, F1, and counts are available. Partial overlap earns zero exact-span credit.
- A complete record matches the announcement ID, TASK span, DEADLINE span or null, and canonical normalized date or null. Aware datetimes are compared as UTC instants. Date-only strings and timezone-free datetimes retain their own precision and timezone status. Record precision, recall, and F1 use strict record matches across announcements.
- Complete task-record accuracy is the fraction of announcements with the entire record collection correct. The evaluator also reports the fraction on the subset with at least one gold task (196 validation announcements).
- Deadline normalization is conditional on exact DEADLINE span matches. Resolvable accuracy counts exact normalized values over matched spans with a single non-null gold value. Ambiguous accuracy counts exact spans with an explicit predicted null over matched spans with a null gold value. Missing predicted links count as unresolved and earn zero ambiguous credit. Missing or conflicting gold normalization values are counted separately. Zero denominators yield 0.0 with the denominator retained in the output.

## Synthetic validation results

| Metric | Keyword rules | TF-IDF logistic regression |
|---|---:|---:|
| Action precision | 0.922 | 0.957 |
| Action recall | 0.926 | 0.957 |
| Action F1 | 0.924 | 0.957 |
| Action accuracy | 0.958 | 0.976 |
| Strict entity micro F1 | 0.900 | 0.899 |
| Strict TASK F1 | 0.875 | 0.883 |
| Strict DEADLINE F1 | 0.931 | 0.918 |
| Complete record precision | 0.815 | 0.858 |
| Complete record recall | 0.824 | 0.794 |
| Complete record F1 | 0.819 | 0.825 |
| Announcement record exact-match accuracy | 163/218 (0.748) | 169/218 (0.775) |
| Exact match on gold-task announcements | 143/196 (0.730) | 147/196 (0.750) |
| Correct date on matched resolvable spans | 185/185 | 179/179 |
| Correct null on matched ambiguous spans | 23/23 | 23/23 |

The rule confusion matrix is **[[641, 20], [19, 238]]**. The TF-IDF matrix is **[[650, 11], [11, 246]]**. TF-IDF gains 3.3 points of sentence F1 but about 0.6 points of complete-record F1. The TF-IDF version has higher record precision and lower record recall. The conditional normalization scores apply to 208 and 202 of the 237 gold DEADLINE spans.

The strongest positive TF-IDF features include **by** (+17.59), **your** (+16.74), **please** (+11.82), **submit** (+10.26), and **must** (+9.54). Negative features include **is** (−7.87), **will** (−6.72), **- the** (−6.39), **no** (−5.89), and **not** (−4.94). The bullet-related bigram suggests sensitivity to writing format. Coefficients describe the fitted model's behavior on this feature representation.

The selected fit took about 0.05 seconds in the recorded run. Inference was timed over the same 918 validation sentences for each classifier as the median of 11 warmed, batched calls. Exact timings for this machine are in [training_run.json](../results/baselines/training_run.json). These timings cover classification, excluding JSON I/O and shared extraction.

### Qualitative validation errors

- The rules miss some less common expressions of obligation. For example, “Then I'll need you to submit your outline” is positive in **syn_b00004_3**.
- In **syn_b00153_0**, TF-IDF misses the telegraphic “Epidemiology case study due Tuesday” line. Sentence-level bag-of-n-grams also sometimes flags a deadline-only sentence as required when its task appears elsewhere.
- The shared extractor splits “Pick one memoir from the list and write a half-page response” in **syn_b00007_3** into two tasks. Gold treats it as one contiguous span. This affects exact TASK and complete-record scoring even when the sentence is detected.
- Linking and normalization have limited coverage for distant references, complex group deadlines and revisions, implied dates, and formatting that disrupts sentence boundaries. The authentic labels also have documented low intra-annotator agreement. See the [data card](data_card.md).

## Reproduction and artifacts

Run from the repository root with Python 3.11.

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-data.txt -r requirements-baselines.txt
python scripts/data/validate_all.py
python -m pytest -q tests/data tests/baselines
python -m scripts.baselines.run train --run-dir ../baseline-reproduction
python -m scripts.baselines.run test
~~~

The reproduction command uses a separate destination for synthetic artifacts. The test command checks the frozen model, data, configuration and code before performing label-free prediction. The frozen files are [model_freeze_baselines.json](model_freeze_baselines.json), [tfidf_logreg.joblib](../models/baselines/tfidf_logreg.joblib), and [baselines.yaml](../configs/baselines.yaml). Load the joblib file only from a trusted checkout.

The first local freeze attempt at 09:01:55 UTC on 2026-12-05 had CSV line endings flagged by Git's whitespace check. The CSVs were regenerated with LF separators before the committed freeze and before authentic inference. The validation predictions and metric JSON were byte-identical, and the selected settings were identical. The pre-inference rerun serialized a new joblib file with a different SHA-256. The committed manifest records the exact artifact used on authentic inputs.

The [test prediction manifest](../results/baselines/test_prediction_manifest.json) records hashes and validation for the 290 predictions from each model. [Validation F1](../results/baselines/fig01_validation_f1.png), [confusion matrices](../results/baselines/fig02_confusion_matrices.png), and [coefficients](../results/baselines/fig03_tfidf_features.png) are available as figures. The [metrics CSV](../results/baselines/validation_metrics.csv), [search results](../results/baselines/tfidf_validation_search.csv), and [coefficients CSV](../results/baselines/tfidf_coefficients.csv) contain the underlying values.
