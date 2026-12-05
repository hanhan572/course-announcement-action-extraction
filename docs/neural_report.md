# Neural Model Report (Stage 3)

All choices below were made on the synthetic train (870) and validation (218) splits of dataset v0.1.0
(`stage1-data-final`). The authentic labels were not used; the freeze is recorded in
[`model_freeze_neural.json`](model_freeze_neural.json). Authentic results are in
[`final_analysis.md`](final_analysis.md).

## 1. Architecture

```
announcement text + supplied sentence boundaries
  └─ shared regex tokenizer  \w+(?:['’]\w+)*|[^\w\s]   (lowercased for lookup)
       ├─ sentence view ──► GloVe 100d ─► dropout ─► BiLSTM ─► masked mean+max pool ─► dropout ─► linear ─► P(actionable)
       └─ announcement view ─► GloVe 100d ─► dropout ─► BiLSTM ─► dropout ─► linear(5) ─► BIO label per token
                                    │
  BIO repair + decoding (original offsets) ─► task-filtering policy ─► shared build_task_records
  (Royce's linker + normalize_deadline) ─► drop unlinked DEADLINE spans ─► shared JSONL prediction
```

* **Classifier** (`src/neural/models.py: BiLSTMClassifier`): one-layer bidirectional LSTM over each supplied
  sentence; packed sequences so padding never enters the recurrence; masked mean and max pooling of the hidden
  states; `BCEWithLogitsLoss` with `pos_weight = n_negative / n_positive = 3.02` on training sentences (25%
  actionable). Reading the sentence in both directions lets the representation of a verb such as "submit"
  depend on cues on either side ("do not", "optional", "by Friday"), which fixed keyword lists only capture
  when the exact cue is listed.
* **Tagger** (`BiLSTMTagger`): one-layer BiLSTM over the **whole announcement** (all supplied sentences in
  order), so a DEADLINE token in "It is due tomorrow." is tagged with the previous sentence's task in its left
  context. Token cross-entropy with padding ignored. It is trained on all sentences, actionable and
  informational.
* **Decoding** (`src/neural/data.py`): argmax label per token; an `I-X` that does not continue an `X` span
  becomes `B-X`; a span is closed at every supplied sentence boundary so each entity belongs to one sentence.
  Offsets are the original character offsets of the first and last token. Round-trip tests convert the gold
  spans of all 1,088 synthetic records to BIO and back and recover them exactly.
* **No truncation.** The longest authentic announcement has 527 tokens and the longest training one 131; LSTMs
  process these directly, so no TASK or DEADLINE token is cut.

## 2. Pretrained embeddings

| Item | Value |
|---|---|
| Source | GloVe 6B (Wikipedia 2014 + Gigaword 5; Pennington, Socher & Manning, 2014), Stanford NLP |
| Version / dimension | `glove.6B.100d`, 100 |
| Download | `python -m scripts.neural.prepare_embeddings` (Hugging Face mirror `stanfordnlp/glove`, fallback nlp.stanford.edu; the Stanford host refused connections during this run) |
| Terms | Open Data Commons Public Domain Dedication and License (PDDL) v1.0 |
| File | `data/embeddings/glove.6B.100d.txt` (git-ignored), SHA-256 in `results/neural/training_run.json` |
| Vocabulary policy (fixed in advance) | all 2,911 lowercased training token types + the 50,000 most frequent GloVe words = 50,262 rows incl. PAD/UNK. No validation or test text is used. |
| Training coverage | 97.1% of training types and 99.3% of training tokens have a GloVe vector |
| OOV handling | training words without a GloVe vector: seeded N(0, 0.4²); unseen words at inference: shared `<unk>` row; PAD = zero vector |

Pretrained vectors place words that occur in similar contexts close together, so a word absent from the
synthetic training data but among the 50,000 most frequent GloVe words (in the authentic inputs, e.g.
"internship", "lesson", "duration", "zoom") still gets an informative input instead of `<unk>`; this is the
main argument for them in a synthetic-to-real setting. They are static (one vector per word regardless of
context), trained on news and encyclopedia text rather than course announcements, uncased, and blind to
placeholders such as `[PERSON]`. Course-specific words often have no GloVe vector ("gradescope", "autograder",
"regrade" occur in training but are randomly initialized). Because the shared tokenizer keeps contractions whole while GloVe splits them ("do n't"), the
negation forms "don't", "isn't", "won't" have no pretrained vector and start from the seeded random
initialization, which matters for the negation cases this task cares about. Fine-tuning versus freezing was part
of the validation search.

## 3. Training and selection

| Setting | Value |
|---|---|
| Optimizer | Adam, lr 0.001, batch 32, gradient-norm clip 5.0, seed 42, CPU |
| Early stopping | patience 4 on the selection metric; best-epoch checkpoint restored |
| Max epochs | classifier 25; tagger 60 (see the change note below) |
| Search (each model) | hidden {64, 128} × dropout {0.3, 0.5} × embeddings {frozen, fine-tuned} = 8 configurations |
| Classifier selection | validation action F1, threshold chosen from 0.30–0.70 (ties: precision, then closeness to 0.5) |
| Tagger selection | validation strict span F1 |
| Inference policy | `no_gating` vs `gate_tasks_by_classifier` (drop TASK spans in sentences the classifier calls informational; DEADLINE spans are never gated), chosen by validation complete-record F1 |

Selected configurations ([classifier search](../results/neural/classifier_search.csv),
[tagger search](../results/neural/tagger_search.csv), [policy](../results/neural/policy_selection.csv)):

| | Hidden | Dropout | Embeddings | Best / run epochs | Validation |
|---|---:|---:|---|---|---|
| Classifier | 128 | 0.5 | fine-tuned | 8 / 12 | action F1 0.965 (P 0.976, R 0.953) at threshold 0.70 |
| Tagger | 128 | 0.5 | fine-tuned | 35 / 39 | strict span F1 0.870 (P 0.865, R 0.875) |
| Policy | | | | | `gate_tasks_by_classifier`: record F1 0.763 vs 0.750 without gating |

Fine-tuned embeddings beat frozen ones in every pair for the tagger (by 3–6 span-F1 points) and in three of
four pairs for the classifier. The selected threshold (0.70) is the top of the predefined grid; a wider grid was
not explored. Total search time was about 20 minutes on a laptop CPU. Learning curves:
[classifier](../results/neural/fig01_classifier_learning_curves.png),
[tagger](../results/neural/fig02_tagger_learning_curves.png); validation confusion matrix
[[655, 6], [12, 245]] ([figure](../results/neural/fig03_validation_confusion_matrix.png)).

**Pre-freeze change.** In the first run (tagger cap 25 epochs, kept in
[`results/neural/initial_run_max_epochs_25/`](../results/neural/initial_run_max_epochs_25/README.md)) 7 of 8
tagger configurations peaked at epoch 21–24, i.e. the cap, not early stopping, ended training. The tagger cap
was raised to 60 and the full search re-run; validation span F1 rose from 0.856 to 0.870 and record F1 from
0.737 to 0.763. This used synthetic validation only and happened before the freeze.

**Dropout and early stopping.** The training set is small (3,699 sentences, 870 announcements) and generated by
one LLM with recurring templates, so the networks can memorize phrasing quickly: classifier training loss keeps
falling after epoch 8 while validation F1 stops improving. Dropout on the embeddings and on the BiLSTM output,
and restoring the best validation checkpoint, limit that memorization. The higher dropout (0.5) won for both
models.

## 4. Validation results (synthetic, shared evaluator)

| Metric | Keyword rules | TF-IDF + LogReg | BiLSTM |
|---|---:|---:|---:|
| Action F1 | 0.924 | 0.957 | **0.965** |
| Action accuracy | 0.958 | 0.976 | **0.980** |
| TASK span F1 | 0.875 | **0.883** | 0.822 |
| DEADLINE span F1 | **0.931** | 0.918 | 0.908 |
| Overall span F1 | **0.900** | 0.899 | 0.862 |
| Task-record F1 | 0.819 | **0.825** | 0.763 |
| Complete-record accuracy | 163/218 (0.748) | **169/218 (0.775)** | 158/218 (0.725) |
| Normalization, matched resolvable | 185/185 | 179/179 | 186/186 |

On synthetic validation the BiLSTM is the best sentence classifier but the weakest extractor: its TASK spans
disagree with the gold boundaries more often than the rule extractor, which was written for exactly this
annotation style.

**Embedding ablation (validation only).** Re-training the selected architectures with randomly initialized,
fine-tuned embeddings gave action F1 0.931 (vs 0.965), span F1 0.842 (vs 0.870) and record F1 0.729 (vs 0.763)
([csv](../results/neural/ablation_embeddings.csv)). This is one seed on synthetic validation, so it supports but
does not prove a benefit of pretraining.

## 5. Freeze, inference and reproduction

* Frozen artifacts: `models/neural/{action_classifier.pt, bio_tagger.pt, vocabulary.json, label_mapping.json,
  model_config.json}`; data, code, config and artifact hashes in `docs/model_freeze_neural.json`, which was
  committed and pushed (commit `12e92ce`) before the authentic labels were retrieved.
* Authentic predictions `results/neural/test_bilstm.jsonl` (290) were produced from `test_inputs.jsonl` only and
  passed the shared validator; hash in `results/neural/test_prediction_manifest.json`.
* **Erratum to the freeze statement.** `model_freeze_neural.json` says the `sealed/test-gold` branch "had not
  been fetched". In fact `git clone` downloads every remote branch automatically, so the branch object was
  present locally from the start; its content was not read, checked out or written to disk until after the
  freeze commit was pushed. The frozen file is left unchanged because its hash is part of the inference manifest.

```sh
python -m scripts.neural.prepare_embeddings
python -m scripts.neural.run train --run-dir ../neural-reproduction   # synthetic only, separate directory
python -m scripts.neural.run test                                     # re-verifies the freeze, label-free
python -m pytest -q tests/neural tests/integration
```

## 6. Limitations

* Static, uncased word vectors; no character or subword information, so misspellings, course codes and
  formatting tokens map to `<unk>` or to unrelated vectors.
* The tagger sees the whole announcement but has no explicit sentence-boundary or position feature, and
  linking still relies on the shared rule-based linker.
* Single seed per configuration; differences of one or two points between configurations are within run-to-run
  noise and were not averaged over seeds.
* Selection on synthetic validation rewards fitting the synthetic annotation style, which is exactly what does
  not transfer to authentic announcements (see `final_analysis.md`).
