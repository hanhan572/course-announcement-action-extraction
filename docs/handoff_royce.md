# Stage 2 handoff from Royce to Jacey

Use dataset v0.1.0 (schema 1.0, `stage1-data-final`). Keep the frozen baseline predictions for all 290 authentic inputs. The TF-IDF decision threshold is 0.65. Load the joblib model from a trusted checkout. [Release manifest](data_release_manifest.json) · [Data contract](data_contract.md) · [Model](../models/baselines/tfidf_logreg.joblib) · [Config](../configs/baselines.yaml) · [Freeze](model_freeze_baselines.json) · [Prediction manifest](../results/baselines/test_prediction_manifest.json)

Stage 2 was merged from `feature/classical-nlp` into `main`. [PR #1](https://github.com/hanhan572/course-announcement-action-extraction/pull/1) · [Merge commit](https://github.com/hanhan572/course-announcement-action-extraction/commit/449ea8562ac6ec6fb28481c40f5ed6e9acfe16c1) · [Pre-inference freeze commit](https://github.com/hanhan572/course-announcement-action-extraction/commit/e88a24a59aae9c55f1d0e90d2f38688900d77337)

## Reproduce the baselines

Run from the repository root. Training writes synthetic artifacts to a separate directory. The test command verifies the frozen artifacts before running label-free inference.

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-data.txt -r requirements-baselines.txt
python scripts/data/validate_all.py
python -m pytest -q tests/data tests/baselines
python -m scripts.baselines.run train --run-dir ../baseline-reproduction
python -m scripts.baselines.run test
~~~

On a pre-freeze checkout, run `train` without `--run-dir`, then `freeze`, then `test`. For synthetic scoring, pass `data/processed/validation.jsonl` and the corresponding `results/baselines/validation_*.jsonl` to the evaluator below. [Validation results and error analysis](baseline_report.md)

## Connect and score the BiLSTM

Use the supplied sentence boundaries and `src.data.records` tokenizer. Write one UTF-8 JSONL prediction per input with `model_name` set to `bilstm`. Include `announcement_id`, `sentences`, `entities`, and `task_records`. Sentences have `sentence_id`, integer `predicted_actionable`, and optional `action_probability` in [0, 1]. Entities have a locally unique `entity_id`, `sentence_id`, `type` (TASK or DEADLINE), `start`, `end`, and original `text`. Use token-aligned, nonoverlapping, zero-based, end-exclusive offsets into the original announcement. Every TASK needs at least one record with `task_entity_id`, `deadline_entity_id`, and `deadline_normalized`. Both deadline fields are null for an unlinked task. BIO and action predictions are scored independently.

~~~python
from src.postprocessing import build_task_records, normalize_deadline
from src.evaluation.validate_predictions import validate_predictions
from src.evaluation.metrics import evaluate

task_records = build_task_records(
    announcement["text"], announcement["sentences"], predicted_entities,
    announcement["posted_at"], announcement["timezone"],
)
# Use normalize_deadline(expression, posted_at, timezone) for a standalone date.
# Use validate_predictions(inputs, predictions) and evaluate(gold_records, predictions) for batches.
~~~

Freeze the BiLSTM using the synthetic splits, then generate and validate its label-free predictions. Only Jacey should retrieve authentic gold after both freezes. Verify its SHA-256, keep it local and git-ignored, and score all three frozen outputs with the same evaluator. Use the [data card](data_card.md) to interpret authentic annotation reliability.

~~~sh
(
set -e
python -m src.evaluation.validate_predictions \
  --inputs data/processed/test_inputs.jsonl \
  --predictions results/neural/test_bilstm.jsonl

git fetch origin refs/heads/sealed/test-gold:refs/remotes/origin/sealed/test-gold
git show origin/sealed/test-gold:data/processed/test_gold.jsonl > data/processed/test_gold.jsonl
python - <<'PY'
import hashlib
import json
from pathlib import Path

gold = Path("data/processed/test_gold.jsonl")
manifest = json.loads(Path("docs/data_release_manifest.json").read_text(encoding="utf-8"))
digest = hashlib.sha256(gold.read_bytes()).hexdigest()
if digest != manifest["file_hashes"][gold.name]["sha256"]:
    raise SystemExit("Authentic gold SHA-256 mismatch")
print(digest)
PY

for predictions in results/baselines/test_keyword_rule.jsonl \
                   results/baselines/test_tfidf_logreg.jsonl \
                   results/neural/test_bilstm.jsonl; do
  model=$(basename "$predictions" .jsonl)
  python -m src.evaluation.metrics --gold data/processed/test_gold.jsonl \
    --predictions "$predictions" --output "results/final/${model#test_}.json"
done
)
~~~
