# Classical baselines

## Data and model selection

We compared keyword rules and TF-IDF logistic regression on LLM-generated synthetic announcements. Both feed the same extractor and task-record builder, giving Stage 3 a reference for testing transfer to authentic announcements. Dataset v0.1.0 (schema 1.0, tag `stage1-data-final`) has 870 synthetic training announcements across 176 groups (3,699 sentences, 920 actionable) and 218 validation announcements across 44 groups (918 sentences, 257 actionable). The pipeline checks release SHA-256 hashes and group disjointness. Development and selection used the synthetic splits. After freezing, each model predicted on 290 authentic inputs. Stage 3 handles authentic scoring.

**Keyword rules.** Deterministic rules match imperatives, obligation cues with action verbs, and some assignment-due constructions. Exclusions for optional, negated, and informational language apply within each clause, so a mixed sentence can still contain a required action. Conditions can restrict who must act. The lexicon and patterns were developed on synthetic examples. [Baseline configuration](../configs/baselines.yaml)

**TF-IDF logistic regression.** The scikit-learn pipeline lowercases sentences, applies the shared token regex, and fits L2-normalized sublinear TF-IDF on training data. The grid crossed word unigrams versus unigrams and bigrams, `min_df` of 1 or 2, uniform versus balanced weights, and `C` of 0.5, 2, 8, or 32. We evaluated each of 32 fits at thresholds 0.25, 0.35, 0.45, 0.50, 0.55, 0.65, and 0.75 (224 settings). Selection maximized positive-class validation F1, breaking ties by higher precision, proximity to 0.50, then grid order. The selected training-only fit used unigrams and bigrams, `min_df=1`, balanced weights, `C=32`, `liblinear`, seed 42, and threshold 0.65. [Search results](../results/baselines/tfidf_validation_search.csv)

## Shared extraction and scoring

The extractor proposes TASK spans in predicted actionable sentences, using verb phrases and implicit instructions. It splits coordinated tasks with separate objects and stops spans at temporal, clause, or explanatory boundaries. Temporal patterns and context can identify DEADLINE spans in nearby informational sentences. The linker uses original spans, sentence IDs, lexical overlap, and coordination within three sentences to handle shared or separate deadlines, headers, and common revisions. Unlinked tasks keep a null deadline.

Normalization uses the local posting date and IANA timezone. Weekdays, including recognized “this” and “next” forms, resolve to the first occurrence strictly after posting. Missing years resolve to a valid date on or after posting within 183 days, allowing rollover. Slash dates use U.S. month/day order. Date-only values retain their precision. Datetimes use the explicit numeric, UTC/GMT, or recognized U.S. offset when present, then the IANA zone or posting offset if available. Vague dates, insufficient context, times without a resolvable date, and ambiguous or nonexistent DST wall times return null.

Entities match exactly by announcement, type, and offsets. A complete record also requires the correct TASK span, DEADLINE span or null, and canonical date or null. Aware datetimes compare as UTC instants. Date-only and timezone-free values retain their precision and timezone status. Announcement accuracy requires the whole record collection to match, with a separate score for the 196 validation announcements containing gold tasks. Normalization is scored on exact deadline-span matches. Resolvable spans have one non-null gold value, and ambiguous spans require an explicit predicted null for credit. Missing predicted links count as unresolved. Missing or conflicting gold values are counted separately. Zero denominators are reported with a score of 0.0.

## Synthetic validation results

| Metric | Keyword rules | TF-IDF logistic regression |
|---|---:|---:|
| Action precision | 0.922 | 0.957 |
| Action recall | 0.926 | 0.957 |
| Action F1 | 0.9243 | 0.9572 |
| Action accuracy | 0.958 | 0.976 |
| Strict entity micro F1 | 0.9004 | 0.8994 |
| Strict TASK F1 | 0.875 | 0.883 |
| Strict DEADLINE F1 | 0.931 | 0.918 |
| Complete record precision | 0.815 | 0.858 |
| Complete record recall | 0.824 | 0.794 |
| Complete record F1 | 0.8194 | 0.8249 |
| Announcement record exact match | 163/218 (0.7477) | 169/218 (0.7752) |
| Exact match on gold-task announcements | 143/196 (0.7296) | 147/196 (0.7500) |
| Correct date on matched resolvable spans | 185/185 | 179/179 |
| Correct null on matched ambiguous spans | 23/23 | 23/23 |

With gold labels as rows and actionable as positive, confusion matrices use `[[TN, FP], [FN, TP]]`. They are `[[641, 20], [19, 238]]` for rules and `[[650, 11], [11, 246]]` for TF-IDF. TF-IDF gained 3.3 points of action F1 and about 0.6 points of record F1, with higher record precision and lower recall. The normalization scores cover 208 and 202 of 237 gold DEADLINE spans, respectively.

Top positive coefficients include `by` (+17.59), `your` (+16.74), `please` (+11.82), `submit` (+10.26), and `must` (+9.54). Negative features include `is` (−7.87), `will` (−6.72), `- the` (−6.39), `no` (−5.89), and `not` (−4.94). The bullet bigram suggests sensitivity to formatting. The selected fit took about 0.05 seconds. Classifier-only inference was timed on the same 918 validation sentences using the median of 11 warmed batches, excluding I/O and extraction. [Coefficients](../results/baselines/tfidf_coefficients.csv) · [Timing](../results/baselines/training_run.json)

- The rules missed “Then I'll need you to submit your outline” (`syn_b00004_3`). TF-IDF missed “Epidemiology case study due Tuesday” (`syn_b00153_0`) and sometimes flagged deadline-only sentences when their task appeared elsewhere. Sparse n-grams can miss longer dependencies and unfamiliar wording.
- The extractor split “Pick one memoir from the list and write a half-page response” into two tasks where gold used one span (`syn_b00007_3`). Distant references, complex group deadlines and revisions, implied dates, and disrupted sentence boundaries also limit extraction. The authentic annotation audit found low intra-annotator agreement. [Data card](data_card.md)

## Reproduction

Use the [handoff commands](handoff_royce.md#reproduce-the-baselines) to run validation in a separate directory and verify frozen authentic inference. The first local freeze attempt (2026-12-05, 09:01:55 UTC) flagged CSV line endings. Regenerating with LF before the committed freeze and authentic inference preserved the selected settings and left validation predictions and metric JSON byte-identical. The rerun serialized a joblib with a different SHA-256. The [freeze manifest](model_freeze_baselines.json) records the artifact used.

[Metrics CSV](../results/baselines/validation_metrics.csv) · [Validation F1](../results/baselines/fig01_validation_f1.png) · [Confusion matrices](../results/baselines/fig02_confusion_matrices.png) · [Coefficient plot](../results/baselines/fig03_tfidf_features.png) · [Test prediction manifest](../results/baselines/test_prediction_manifest.json)
