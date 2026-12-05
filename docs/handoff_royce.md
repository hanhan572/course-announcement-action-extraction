# Stage 2 handoff from Royce to Jacey

## Starting point

- [Course Announcement Action Extraction](https://github.com/hanhan572/course-announcement-action-extraction), Stage 2 branch **feature/classical-nlp**, integration base **main**.
- [Stage 2 pull request and merge commit record](https://github.com/hanhan572/course-announcement-action-extraction/pull/1).
- [Immutable pre-inference freeze commit](https://github.com/hanhan572/course-announcement-action-extraction/commit/a343e1081fa170a11a803d54c18b21ccb3da2bf8).
- Dataset v0.1.0, schema 1.0, tag **stage1-data-final**. Use the released 870 train, 218 validation and 290 authentic inputs. See the [release manifest](data_release_manifest.json) and [data contract](data_contract.md).
- [Baseline freeze](model_freeze_baselines.json), [trained TF-IDF pipeline](../models/baselines/tfidf_logreg.joblib), and [config](../configs/baselines.yaml). The learned classifier's frozen threshold is 0.65. The predictions below are the comparison artifacts.
- [Keyword test predictions](../results/baselines/test_keyword_rule.jsonl), [TF-IDF test predictions](../results/baselines/test_tfidf_logreg.jsonl), and [test prediction manifest](../results/baselines/test_prediction_manifest.json). Each file contains exactly 290 label-free predictions and passed the shared validator.

## Install and verify

Run from the repository root.

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-data.txt -r requirements-baselines.txt
python scripts/data/validate_all.py
python -m pytest -q tests/data tests/baselines
~~~

To repeat synthetic training and validation in an isolated run directory, then verify and reproduce the released authentic predictions, run:

~~~sh
python -m scripts.baselines.run train --run-dir ../baseline-reproduction
python -m scripts.baselines.run test
~~~

The training command checks release hashes and writes the fitted model, predictions, metrics, and figures under the selected run directory. The test command loads the already-frozen model after checking the published hashes. For an initial canonical run on a pre-freeze checkout, use the commands **train**, **freeze**, and **test**, in that order, without the run-directory override. The published checkout already contains its canonical freeze.

| Synthetic validation | Keyword rule | TF-IDF logistic regression |
|---|---:|---:|
| Action F1 | 0.9243 | 0.9572 |
| Strict entity micro F1 | 0.9004 | 0.8994 |
| Complete task-record F1 | 0.8194 | 0.8249 |
| Complete collection exact match | 0.7477 | 0.7752 |
| Exact match on gold-task announcements | 0.7296 | 0.7500 |

See the [baseline report](baseline_report.md) for normalization denominators, error examples, and metric definitions. Rule extraction is sensitive to phrase boundaries. The linker uses nearby cues and can miss distant or complex references. The data card describes the low agreement in the authentic annotation audit.

## Connect the BiLSTM outputs

Use the supplied sentence boundaries and the Stage 1 tokenizer in **src.data.records**. Produce zero-based, end-exclusive offsets into the original announcement. The model name is **bilstm**.

~~~python
from src.evaluation.metrics import evaluate
from src.evaluation.validate_predictions import validate_predictions
from src.postprocessing import build_task_records, normalize_deadline

# APIs
# normalize_deadline(expression: str, posted_at: str | None, timezone: str | None) -> str | None
# build_task_records(text: str, sentences: list[dict], entities: list[dict],
#                    posted_at: str | None, timezone: str | None) -> list[dict]
# validate_predictions(inputs: list[dict], predictions: list[dict]) -> None
# evaluate(gold_records: list[dict], predictions: list[dict]) -> dict

task_records = build_task_records(
    announcement["text"], announcement["sentences"], predicted_entities,
    announcement["posted_at"], announcement["timezone"],
)
~~~

Write UTF-8 JSONL containing one prediction per input announcement with **announcement_id**, **model_name**, **sentences**, **entities**, and **task_records**. Every sentence prediction includes **sentence_id** and integer **predicted_actionable**, with an optional **action_probability** in [0, 1]. Every entity includes a locally unique **entity_id**, **sentence_id**, **type** (TASK or DEADLINE), **start**, **end**, and the original **text**. Use token-aligned nonoverlapping spans. Every TASK must appear in at least one record. The record fields are **task_entity_id**, **deadline_entity_id**, and **deadline_normalized**. A missing deadline uses null for both deadline fields. Separate BIO and classification heads can disagree. The evaluator scores them independently.

Validate the BiLSTM predictions before any authentic scoring.

~~~sh
python -m src.evaluation.validate_predictions \
  --inputs data/processed/test_inputs.jsonl \
  --predictions results/neural/test_bilstm.jsonl
~~~

For synthetic validation or toy tests, use the same evaluator with the appropriate labeled file.

~~~sh
python -m src.evaluation.metrics \
  --gold data/processed/validation.jsonl \
  --predictions results/baselines/validation_tfidf_logreg.jsonl \
  --output ../validation_tfidf_recheck.json
~~~

## Jacey's authentic evaluation after both freezes

1. Freeze the BiLSTM model and its decisions using synthetic training and validation. Generate and validate its label-free authentic predictions. Check the baseline manifests and use their unchanged authentic predictions.
2. After both freezes, retrieve the held-out gold using the procedure below and check its SHA-256 against [data_release_manifest.json](data_release_manifest.json). Keep the gold file local and git-ignored.
3. Evaluate all three prediction files using the same evaluator. Use the linked [data card](data_card.md) when interpreting the results and reporting authentic annotation reliability.

~~~sh
# Jacey only, after the classical and neural freezes.
git fetch origin refs/heads/sealed/test-gold:refs/remotes/origin/sealed/test-gold
git show origin/sealed/test-gold:data/processed/test_gold.jsonl > data/processed/test_gold.jsonl
python - <<'PY'
import hashlib
import json
from pathlib import Path

gold = Path("data/processed/test_gold.jsonl")
manifest = json.loads(Path("docs/data_release_manifest.json").read_text(encoding="utf-8"))
actual = hashlib.sha256(gold.read_bytes()).hexdigest()
assert actual == manifest["file_hashes"][gold.name]["sha256"], "Authentic gold SHA-256 mismatch"
print(actual)
PY

for model in keyword_rule tfidf_logreg; do
  python -m src.evaluation.metrics \
    --gold data/processed/test_gold.jsonl \
    --predictions "results/baselines/test_$model.jsonl" \
    --output "results/final/$model.json"
done
python -m src.evaluation.metrics \
  --gold data/processed/test_gold.jsonl \
  --predictions results/neural/test_bilstm.jsonl \
  --output results/final/bilstm.json
~~~
