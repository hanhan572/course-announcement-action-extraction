# Metric definitions

All numbers in `results/final/` come from Royce's shared evaluator `src.evaluation.metrics.evaluate`, applied
unchanged to all three models on the same gold files. No separate evaluator was written in Stage 3.

| Metric | Definition | Denominator |
|---|---|---|
| Action precision / recall / F1 | Sentence-level, actionable = positive class, using the supplied sentence boundaries. | Precision: predicted actionable sentences; recall: gold actionable sentences |
| Action accuracy | Correct sentence labels / all sentences. Confusion matrix is `[[TN, FP], [FN, TP]]`, gold as rows. | All sentences |
| Strict span P/R/F1 (TASK, DEADLINE, overall) | An entity counts only if `(announcement_id, type, start, end)` matches a gold entity exactly. Partial overlap earns nothing. Overall is micro-averaged over both types. | Predicted / gold entities |
| Task-record P/R/F1 | A record is `(announcement_id, task start/end, deadline start/end or null, normalized deadline or null)`; aware datetimes compared as UTC instants. | Predicted / gold records |
| Complete task-record accuracy | Share of announcements whose entire predicted record set equals the gold set (an announcement with no gold and no predicted tasks counts as correct). | All announcements |
| Complete task-record accuracy (gold-task subset) | Same, restricted to announcements with at least one gold task. | Announcements with ≥1 gold task |
| Deadline normalization accuracy | Among DEADLINE spans that match gold exactly and have one non-null gold value, share with the identical predicted normalized value. Ambiguous (gold null) spans are scored separately; unresolved predictions are counted. | Matched resolvable gold deadline spans |

Denominators for every split and model are in `metric_denominators.csv`.

## Confidence intervals

`bootstrap_ci.csv` gives 95% percentile intervals from 1,000 paired bootstrap resamples of the authentic test
set at the `group_id` level (282 groups; duplicate announcements stay together), seed 42.
`paired_bootstrap_differences.csv` uses the same resamples for every model and reports the BiLSTM minus
baseline difference. An interval that excludes zero is reported as such; it is not a formal hypothesis test
with multiple-comparison correction, and the intervals do not account for gold-label noise (see
`docs/data_card.md`: low intra-annotator agreement on the authentic labels).

## Comparability

Classification, span and record metrics measure different stages and are not interchangeable. A model with
higher action F1 can still have lower record F1, because records also require exact spans, correct linking
and correct normalization. Synthetic validation numbers (`validation_*_metrics.json`) and authentic test
numbers (`test_*_metrics.json`) use the same definitions; their difference is reported in
`validation_test_comparison.csv`.
