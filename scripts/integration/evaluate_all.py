"""Final common evaluation of keyword_rule, tfidf_logreg and bilstm with Royce's shared evaluator.

Run only after both freezes exist. Requires data/processed/test_gold.jsonl (retrieved from the
sealed/test-gold branch, see README) and checks its SHA-256 against the release manifest.

    python -m scripts.integration.evaluate_all [--bootstrap 1000]
"""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from src.data.records import read_jsonl
from src.evaluation.metrics import evaluate
from src.evaluation.validate_predictions import validate_predictions

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed'
FINAL = ROOT / 'results/final'
MODELS = ('keyword_rule', 'tfidf_logreg', 'bilstm')
PRED = {
    'validation': {'keyword_rule': 'results/baselines/validation_keyword_rule.jsonl',
                   'tfidf_logreg': 'results/baselines/validation_tfidf_logreg.jsonl',
                   'bilstm': 'results/neural/validation_bilstm.jsonl'},
    'test': {'keyword_rule': 'results/baselines/test_keyword_rule.jsonl',
             'tfidf_logreg': 'results/baselines/test_tfidf_logreg.jsonl',
             'bilstm': 'results/neural/test_bilstm.jsonl'},
}
MANIFESTS = {'keyword_rule': 'results/baselines/test_prediction_manifest.json',
             'tfidf_logreg': 'results/baselines/test_prediction_manifest.json',
             'bilstm': 'results/neural/test_prediction_manifest.json'}
FREEZES = {'baselines': 'docs/model_freeze_baselines.json', 'neural': 'docs/model_freeze_neural.json'}
KEY_METRICS = {
    'action_precision': lambda m: m['action_classification']['precision'],
    'action_recall': lambda m: m['action_classification']['recall'],
    'action_f1': lambda m: m['action_classification']['f1'],
    'action_accuracy': lambda m: m['action_classification']['accuracy'],
    'task_span_f1': lambda m: m['entity_extraction']['TASK']['f1'],
    'deadline_span_f1': lambda m: m['entity_extraction']['DEADLINE']['f1'],
    'overall_span_f1': lambda m: m['entity_extraction']['overall']['f1'],
    'record_precision': lambda m: m['task_records']['precision'],
    'record_recall': lambda m: m['task_records']['recall'],
    'record_f1': lambda m: m['task_records']['f1'],
    'complete_record_accuracy': lambda m: m['task_records']['accuracy'],
    'complete_record_accuracy_with_gold_tasks': lambda m: m['task_records']['accuracy_with_gold_tasks'],
    'normalization_accuracy_resolvable': lambda m: m['deadline_normalization']['accuracy'],
}
CI_METRICS = ('action_f1', 'task_span_f1', 'deadline_span_f1', 'overall_span_f1', 'record_f1',
              'complete_record_accuracy')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def check_integrity():
    manifest = json.loads((ROOT / 'docs/data_release_manifest.json').read_text(encoding='utf-8'))
    for name in FREEZES.values():
        if not (ROOT / name).exists():
            raise SystemExit(f'Missing freeze {name}: freeze both model families before final evaluation.')
        if json.loads((ROOT / name).read_text())['authentic_test_gold_used'] is not False:
            raise SystemExit(f'{name} does not certify that authentic gold was unused.')
    gold = DATA / 'test_gold.jsonl'
    if not gold.exists():
        raise SystemExit('data/processed/test_gold.jsonl is missing; retrieve it from sealed/test-gold (README).')
    for name in ('train.jsonl', 'validation.jsonl', 'test_inputs.jsonl', 'test_gold.jsonl'):
        if sha256(DATA / name) != manifest['file_hashes'][name]['sha256']:
            raise SystemExit(f'SHA-256 mismatch for {name}')
    for model, mpath in MANIFESTS.items():
        m = json.loads((ROOT / mpath).read_text(encoding='utf-8'))
        entry = m['predictions'][model]
        if sha256(ROOT / entry['path']) != entry['sha256']:
            raise SystemExit(f'{model} test predictions differ from their frozen manifest')
        if sha256(ROOT / m['freeze']['path']) != m['freeze']['sha256']:
            raise SystemExit(f'{model} freeze file changed after inference')
    return manifest


def flat(metrics):
    return {k: f(metrics) for k, f in KEY_METRICS.items()}


def bootstrap(gold, preds, n, seed=42):
    """Paired group-level bootstrap: the same resampled groups are scored for every model."""
    groups = defaultdict(list)
    for g in gold:
        groups[g['group_id']].append(g['announcement_id'])
    keys = sorted(groups)
    gold_by = {g['announcement_id']: g for g in gold}
    pred_by = {m: {p['announcement_id']: p for p in rows} for m, rows in preds.items()}
    rng = random.Random(seed)
    samples = {m: defaultdict(list) for m in preds}
    for _ in range(n):
        drawn = [aid for _ in keys for aid in groups[rng.choice(keys)]]
        g_rows = [{**gold_by[a], 'announcement_id': f'{a}#{i}'} for i, a in enumerate(drawn)]
        for m in preds:
            p_rows = [{**pred_by[m][a], 'announcement_id': f'{a}#{i}'} for i, a in enumerate(drawn)]
            scores = flat(evaluate(g_rows, p_rows))
            for k in CI_METRICS:
                samples[m][k].append(scores[k])
    return samples


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args()
    check_integrity()
    FINAL.mkdir(parents=True, exist_ok=True)
    golds = {'validation': read_jsonl(DATA / 'validation.jsonl'), 'test': read_jsonl(DATA / 'test_gold.jsonl')}
    inputs = read_jsonl(DATA / 'test_inputs.jsonl')
    scores, preds = {}, {}
    for split, files in PRED.items():
        for model, path in files.items():
            rows = read_jsonl(ROOT / path)
            if split == 'test':
                validate_predictions(inputs, rows)
                preds[model] = rows
            scores[split, model] = evaluate(golds[split], rows)
            out = FINAL / f'{split}_{model}_metrics.json'
            out.write_text(json.dumps(scores[split, model], indent=2) + '\n', encoding='utf-8')

    comparison = []
    for model in MODELS:
        f = flat(scores['test', model])
        comparison.append({'model': model, **{k: round(v, 4) for k, v in f.items()}})
    write_csv(FINAL / 'model_comparison.csv', comparison)

    shift = []
    for model in MODELS:
        v, t = flat(scores['validation', model]), flat(scores['test', model])
        for k in KEY_METRICS:
            shift.append({'model': model, 'metric': k, 'synthetic_validation': round(v[k], 4),
                          'authentic_test': round(t[k], 4), 'difference_test_minus_validation': round(t[k] - v[k], 4)})
    write_csv(FINAL / 'validation_test_comparison.csv', shift)

    denominators = []
    for split in ('validation', 'test'):
        for model in MODELS:
            m = scores[split, model]
            denominators.append({
                'split': split, 'model': model,
                'sentences': m['action_classification']['n_sentences'],
                'gold_actionable_sentences': m['action_classification']['n_positive_sentences'],
                'gold_task_spans': m['entity_extraction']['TASK']['gold_count'],
                'predicted_task_spans': m['entity_extraction']['TASK']['predicted_count'],
                'gold_deadline_spans': m['entity_extraction']['DEADLINE']['gold_count'],
                'predicted_deadline_spans': m['entity_extraction']['DEADLINE']['predicted_count'],
                'gold_task_records': m['task_records']['gold_count'],
                'predicted_task_records': m['task_records']['predicted_count'],
                'announcements': m['task_records']['n_announcements'],
                'announcements_with_gold_tasks': m['task_records']['n_announcements_with_gold_tasks'],
                'matched_deadline_spans': m['deadline_normalization']['matched_span_count'],
                'resolvable_matched': m['deadline_normalization']['resolvable_gold_count'],
                'correct_resolvable': m['deadline_normalization']['correct_resolvable_count'],
                'ambiguous_matched': m['deadline_normalization']['ambiguous_gold_count'],
                'correct_ambiguous': m['deadline_normalization']['correct_ambiguous_count'],
                'unresolved_predictions_on_matched': m['deadline_normalization']['unresolved_prediction_count']})
    write_csv(FINAL / 'metric_denominators.csv', denominators)

    if args.bootstrap:
        samples = bootstrap(golds['test'], preds, args.bootstrap)
        ci_rows, diff_rows = [], []
        for model in MODELS:
            point = flat(scores['test', model])
            for k in CI_METRICS:
                ci_rows.append({'model': model, 'metric': k, 'point': round(point[k], 4),
                                'ci95_low': round(pct(samples[model][k], 0.025), 4),
                                'ci95_high': round(pct(samples[model][k], 0.975), 4)})
        for other in ('keyword_rule', 'tfidf_logreg'):
            for k in CI_METRICS:
                d = [a - b for a, b in zip(samples['bilstm'][k], samples[other][k])]
                point = flat(scores['test', 'bilstm'])[k] - flat(scores['test', other])[k]
                lo, hi = pct(d, 0.025), pct(d, 0.975)
                diff_rows.append({'comparison': f'bilstm - {other}', 'metric': k, 'point_difference': round(point, 4),
                                  'ci95_low': round(lo, 4), 'ci95_high': round(hi, 4),
                                  'share_of_resamples_bilstm_better': round(sum(x > 0 for x in d) / len(d), 3),
                                  'ci_excludes_zero': lo > 0 or hi < 0})
        write_csv(FINAL / 'bootstrap_ci.csv', ci_rows)
        write_csv(FINAL / 'paired_bootstrap_differences.csv', diff_rows)
        (FINAL / 'bootstrap_settings.json').write_text(json.dumps({
            'resamples': args.bootstrap, 'seed': 42, 'unit': 'group_id (282 authentic groups; 290 announcements)',
            'paired': True, 'interval': 'percentile 2.5-97.5'}, indent=2) + '\n', encoding='utf-8')
    for row in comparison:
        print(row)


if __name__ == '__main__':
    main()
