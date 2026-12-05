# Final Analysis

Internal research artifact and presentation reference. All numbers come from files in `results/final/`
produced by Royce's shared evaluator; nothing was tuned after the authentic labels were opened.

## 1. Objective

Turn Canvas course announcements into structured to-do lists: decide which sentences ask students to do
something, extract the TASK and DEADLINE spans, link them, and normalize the deadline to a date or datetime.

## 2. Research question

*Can NLP models trained on LLM-generated synthetic data generalize to authentic course announcements?*

## 3. Experimental design

Following Prof. Sakaguchi's feedback, all training and model selection used LLM-generated synthetic
announcements; authentic announcements were used only as a held-out test set. Work was sequential (Evelyn →
Royce → Jacey). Each model family was frozen on synthetic validation before the authentic labels were read:
baselines on 2026-12-05 09:02 UTC (`model_freeze_baselines.json`), BiLSTM in commit `12e92ce`
(`model_freeze_neural.json`), after which the `sealed/test-gold` file was retrieved and its SHA-256 matched the
release manifest (`57d5aba3…`). The isolation is procedural, not technical (see the erratum in
`neural_report.md` §5).

## 4. Data (actual counts)

| Split | Source | Announcements | Groups | Sentences | Actionable sentences | Gold tasks |
|---|---|---:|---:|---:|---:|---:|
| Train | synthetic (Claude Sonnet 5.5) | 870 | 176 | 3,699 | 920 | 1,022 |
| Validation | synthetic | 218 | 44 | 918 | 257 | 267 |
| Test | authentic Canvas, 20 courses | 290 | 282 | 1,567 | 187 | 194 |

The synthetic target of 3,000 was reduced to ~1,000 (1,088 accepted). Authentic labels were LLM pre-annotated
and reviewed by one annotator; a blind re-annotation of 29 announcements gave sentence kappa 0.34 and task-record
F1 0.08 (`data_card.md`).

## 5. Models

1. **Keyword rules** (Royce): imperative/obligation cues + action-verb lexicon with clause-scoped exclusion of
   optional, negated and informational cues.
2. **TF-IDF + logistic regression** (Royce): word 1–2-gram sublinear TF-IDF, balanced class weights, C = 32,
   threshold 0.65.
3. **GloVe + BiLSTM** (Jacey): GloVe 6B-100d, BiLSTM sentence classifier (threshold 0.70) and announcement-level
   BiLSTM BIO tagger; TASK spans in sentences the classifier rejects are dropped (validation-selected policy).
   Details: `neural_report.md`.

Models 1 and 2 share Royce's rule-based span extractor; model 3 extracts spans with its own tagger.

## 6. Shared post-processing

All three models call the same `build_task_records` linker (local coordination, nearby references, revision
cues, up to three sentences away) and `normalize_deadline` (posting-date-relative, weekday = next occurrence
after posting, conservative nulls). DEADLINE spans that the linker attaches to no task are dropped for all three.

## 7. Evaluation

Royce's `src.evaluation.metrics.evaluate` for every model: sentence P/R/F1 (actionable positive), strict span
P/R/F1 by exact `(id, type, start, end)`, strict record P/R/F1, complete-record accuracy per announcement, and
normalization accuracy on exactly matched deadline spans. 95% intervals: 1,000 paired bootstrap resamples over
the 282 authentic groups. Definitions and denominators: `results/final/metric_definitions.md`,
`results/final/metric_denominators.csv`.

## 8. Results

### Authentic test (main table, `results/final/model_comparison.csv`)

| Model | Action P | Action R | Action F1 | TASK F1 | DEADLINE F1 | Span F1 | Record F1 | Complete-record acc. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Keyword rules | **0.620** | 0.497 | **0.552** | **0.239** | **0.403** | **0.280** | **0.193** | 0.583 (169/290) |
| TF-IDF + LogReg | 0.557 | 0.444 | 0.494 | 0.150 | 0.337 | 0.201 | 0.120 | **0.624** (181/290) |
| GloVe + BiLSTM | 0.522 | **0.513** | 0.518 | 0.111 | 0.250 | 0.145 | 0.063 | 0.569 (165/290) |

95% CIs (`bootstrap_ci.csv`): action F1 0.47–0.62 / 0.42–0.56 / 0.43–0.59; span F1 0.22–0.34 / 0.13–0.27 /
0.09–0.20; record F1 0.14–0.24 / 0.07–0.17 / 0.03–0.10 (keyword / TF-IDF / BiLSTM).

Complete-record accuracy is dominated by the 181 announcements with no gold task, where predicting nothing is
correct. On the 109 announcements that contain at least one gold task, exact-match counts are 9 (keyword),
5 (TF-IDF) and 4 (BiLSTM). TF-IDF's higher overall accuracy comes from predicting few tasks (73 predicted vs 194
gold). Deadline normalization is accurate when a span is matched (15/17, 10/11, 10/11) but very few deadline
spans are matched (24, 17 and 15 of 76).

### Synthetic validation (same evaluator)

| Model | Action F1 | Span F1 | Record F1 | Complete-record acc. |
|---|---:|---:|---:|---:|
| Keyword rules | 0.924 | 0.900 | 0.819 | 0.748 |
| TF-IDF + LogReg | 0.957 | 0.899 | 0.825 | 0.775 |
| GloVe + BiLSTM | 0.965 | 0.862 | 0.763 | 0.725 |

## 9. Cross-model comparison

* **Sentence classification:** on validation the BiLSTM is best (F1 0.965). On authentic data none of the
  three is clearly better: the paired intervals for BiLSTM − keyword (−0.11 to +0.05) and BiLSTM − TF-IDF
  (−0.03 to +0.08) both include zero. The BiLSTM has the highest authentic recall but the lowest precision
  (88 false positives vs 57 and 66).
* **Extraction and records:** the keyword pipeline is best on authentic data. Its advantage over the BiLSTM is
  outside the bootstrap noise for TASK, DEADLINE and overall span F1 and record F1 (all intervals below zero for
  BiLSTM − keyword; record F1 −0.18 to −0.07). Against TF-IDF, the BiLSTM is lower on record F1 (−0.10 to −0.01)
  and complete-record accuracy (−0.08 to −0.02); span-F1 differences include zero.
* High classification F1 did not imply good end-to-end output for any model: record F1 is 0.06–0.19.

## 10. Synthetic-to-real generalization

**Observation.** Every model loses roughly 0.37–0.46 action F1, 0.62–0.72 span F1 and 0.63–0.70 record F1
between synthetic validation and authentic test (`validation_test_comparison.csv`, fig. 4). Relative ranking on
validation does not predict ranking on authentic data: the model with the best validation classifier and the
most flexible extractor (BiLSTM) has the lowest authentic span and record scores, while hand-written rules
degrade least.

**Measured differences between the domains** (`domain_shift_statistics.csv`):

| | Synthetic validation | Authentic test |
|---|---:|---:|
| Tokens per announcement (mean / median) | 42 / 35 | 94 / 66 |
| Tokens per sentence | 10.0 | 17.4 |
| Actionable sentence rate | 0.28 | 0.12 |
| Announcements with ≥1 task | 0.90 | 0.38 |
| Tasks with a linked deadline | 0.92 | 0.41 |
| Linked deadlines with null normalization | 0.11 | 0.22 |
| Token OOV rate vs training text | 2.9% | 14.4% |
| Token OOV rate vs BiLSTM vocabulary (train + GloVe 50k) | 0.5% | 2.6% |

**Possible explanations** (not established causally here):

* *Label and task-density shift.* Synthetic announcements almost always contain a task with a deadline;
  authentic ones mostly do not. Models tuned on dense synthetic data over-predict on authentic text, which fits
  the BiLSTM's 101 spurious TASK spans (59 in gold-informational sentences) and 22 unrelated dates extracted as
  deadlines (`error_category_summary.csv`).
* *Style and length.* Authentic sentences are longer and PDF printing removed list and paragraph structure, so
  supplied sentences often merge several clauses; long, mixed sentences make exact span boundaries harder
  (task boundary errors: 56 / 40 / 48).
* *Vocabulary.* GloVe cuts the BiLSTM's OOV rate from 14% to 3%, yet the BiLSTM still transfers worst, so
  unknown words alone do not explain its drop; the ten authentic BiLSTM classification errors in sentences with
  ≥15% OOV tokens are a small share of its 179.
* *Fitting the synthetic annotation style.* The BiLSTM learns span boundaries from one LLM's annotation habits;
  the rules encode general imperative syntax. This is consistent with the ranking flip but not tested directly.
* *Gold-label noise.* The blind re-annotation agreed on only 8% of task records and the primary pass found far
  more tasks than the blind pass (22 vs 4). Implicit or soft instructions are the largest classification error
  category for every model (52 / 51 / 44 false negatives without a directive cue). Part of the measured drop is
  therefore disagreement about what counts as a task, which no model trained on synthetic labels can resolve;
  absolute authentic scores are a pessimistic and noisy estimate.

**Answer.** In this setup, models trained only on LLM-generated announcements generalize to authentic
announcements partially for sentence classification (action F1 about 0.5 against 0.92–0.97 on synthetic data)
and poorly for exact span extraction and complete to-do records (record F1 0.06–0.19). The neural model did not
generalize better than the classical models; the keyword rules transferred best for extraction. Because no model
was trained on authentic data, this study cannot say whether authentic training data would do better, and the
low label agreement means the size of the gap is uncertain.

## 11. Error analysis

Method: exhaustive rule-based categorization of every error for all three models on all 290 authentic
announcements (`scripts/integration/error_analysis.py`; 1,555 rows in `error_analysis.csv`), plus seeded
random examples in `error_examples.md`. Categories are cue-based heuristics, not human judgements.

| Category (authentic test) | Keyword | TF-IDF | BiLSTM |
|---|---:|---:|---:|
| Missed gold TASK span | 96 | 134 | 125 |
| TASK boundary differs | 56 | 40 | 48 |
| Spurious TASK in gold-informational sentence | 60 | 13 | 59 |
| Spurious TASK in gold-actionable sentence | 6 | 4 | 42 |
| Missed gold DEADLINE span | 50 | 58 | 55 |
| Unrelated date extracted as deadline | 13 | 6 | 22 |
| Sentence FN, implicit/soft instruction | 52 | 51 | 44 |
| Sentence FN, explicit directive cue | 35 | 40 | 35 |
| Sentence FN, conditional requirement | 7 | 13 | 12 |
| Sentence FP, optional cue | 9 | 11 | 16 |
| Sentence FP, negation cue | 1 | 2 | 5 |
| Wrong task-deadline association / missing link | 2 | 0 | 7 |
| Wrong normalized date / ambiguous date resolved | 5 | 4 | 2 |

* **Classification.** Missed requirements dominate for all models, mostly soft or implicit instructions;
  optional and negated sentences cause few errors in absolute terms, though most often for the BiLSTM.
* **Extraction.** Missing TASK spans is the largest error for every model. The BiLSTM additionally produces
  fragmentary noun-phrase "tasks" inside actionable sentences (e.g. `the format`, `recitation` next to the
  correct `fill out the survey` in `real_000235`), which costs precision even when the right task is found.
* **Linking and normalization.** Few errors, because few announcements reach this stage with exactly correct
  spans; when spans match, normalization is mostly right.
* **Pipeline propagation.** With the gating policy, a classifier false negative removes the tagger's task in that
  sentence. On authentic data 91 actionable sentences were missed by the BiLSTM classifier.
* **Where each wins.** The BiLSTM alone was exactly right on 2 gold-task announcements (e.g. a tighter span
  `export/convert the notebook to PDF` where the rules appended "before submitting"); at least one classical
  model was exactly right where the BiLSTM was not on 7 (e.g. `reply to the announcement`,
  `make a regrade request`, both missed by the BiLSTM). Neither list is large; all exact matches are rare.

## 12. Limitations

* Synthetic-to-real domain shift is large and multi-factor; the factors above are descriptive, not ablated.
* Small authentic test set (290 announcements, 194 tasks, 76 deadlines); intervals are wide.
* Single annotator for authentic labels, LLM pre-annotation (anchoring), and only intra-annotator agreement,
  which was low; no inter-annotator agreement.
* 20 courses from one institution family, about half math; generalization beyond them is untested.
* Rule-based temporal normalization and linking shared by all models; cross-sentence references beyond three
  sentences and conditional tasks are not represented well.
* All benchmark numbers use supplied sentence boundaries; authentic boundaries come from PDF-derived text and the
  demo uses a different splitter.
* Single random seed for the neural models.
* Authentic text may not be redistributed beyond the owner's release decision; raw data is not in the repository.

## 13. Conclusion

The full pipeline works end to end for all three approaches and is reproducible from the repository. On
synthetic validation the models look strong (record F1 0.76–0.83), but on authentic Canvas announcements exact
to-do extraction largely fails (record F1 0.06–0.19), and the more expressive GloVe + BiLSTM pipeline transfers
worst while transparent keyword rules transfer best. For this task, LLM-generated training data alone was not
enough to reach usable authentic performance; the evidence points to shift in task density, length and style,
and to uncertainty in the authentic labels themselves, as the main obstacles.
