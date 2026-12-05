"""Train, freeze, and run the classical baselines from the repository root."""

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import joblib
import yaml

from src.baselines.predict import predict_announcements
from src.baselines.rules import KeywordRules
from src.baselines.train import coefficient_rows, fit, sentence_data
from src.data.records import read_jsonl, to_test_input, write_jsonl
from src.data.validate import check_group_leakage, validate_inputs_record, validate_records
from src.evaluation.metrics import evaluate
from src.evaluation.validate_predictions import validate_predictions

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed'
RELEASE = ROOT / 'docs/data_release_manifest.json'
CONFIG = ROOT / 'configs/baselines.yaml'
FREEZE = ROOT / 'docs/model_freeze_baselines.json'
RESULTS = ROOT / 'results/baselines'
MODEL_DIR = ROOT / 'models/baselines'
MODEL_FILE = 'tfidf_logreg.joblib'
MODEL_NAMES = ['keyword_rule', 'tfidf_logreg']
DATASET_TAG = 'stage1-data-final'
PACKAGES = ('scikit-learn', 'joblib', 'numpy', 'scipy', 'threadpoolctl', 'PyYAML', 'matplotlib', 'pytest')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def json_write(path, value, mode='w'):
    with path.open(mode, encoding='utf-8') as file:
        file.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def csv_write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        output = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator='\n')
        output.writeheader()
        output.writerows(rows)


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def environment():
    return {'python': platform.python_version(), **{package: version(package) for package in PACKAGES}}


def released(split, manifest):
    path = DATA / f'{split}.jsonl'
    actual = sha256(path)
    if actual != manifest['file_hashes'][path.name]['sha256']:
        raise ValueError(f'SHA-256 mismatch: {path.name}')
    rows = read_jsonl(path)
    if len(rows) != manifest['counts'][split]:
        raise ValueError(f'Unexpected announcement count: {path.name}')
    return rows, actual


def benchmark(call):
    call()
    times = []
    for _ in range(11):
        start = perf_counter()
        call()
        times.append(perf_counter() - start)
    return median(times)


def metric_rows(scores):
    rows = []
    for name, metrics in scores.items():
        groups = {'action_classification': metrics['action_classification'],
                  'entity_overall': metrics['entity_extraction']['overall'],
                  'entity_TASK': metrics['entity_extraction']['TASK'],
                  'entity_DEADLINE': metrics['entity_extraction']['DEADLINE'],
                  'task_records': metrics['task_records'],
                  'task_records_with_gold_tasks': {'accuracy': metrics['task_records']['accuracy_with_gold_tasks']},
                  'normalization_on_resolvable': metrics['deadline_normalization'],
                  'normalization_on_ambiguous': {'accuracy': metrics['deadline_normalization']['ambiguous_accuracy']}}
        for group, values in groups.items():
            rows.append({'model': name, 'metric_group': group,
                         **{m: values.get(m, '') for m in ('precision', 'recall', 'f1', 'accuracy')}})
    return rows


def train(run_dir):
    if run_dir is None and FREEZE.exists():
        raise ValueError('The canonical baseline run is frozen. Use --run-dir for reproduction.')
    from scripts.baselines.reporting import plot_validation

    model_dir = run_dir / 'models' if run_dir else MODEL_DIR
    results = run_dir / 'results' if run_dir else RESULTS
    model_dir.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    release = json_read(RELEASE)
    training, train_hash = released('train', release)
    validation, val_hash = released('validation', release)
    for name, split in (('train', training), ('validation', validation)):
        bad = validate_records(split)
        if bad or any(row['source'] != 'synthetic' for row in split):
            raise ValueError(f'Invalid synthetic {name} release: {list(bad)[:10]}')
    if check_group_leakage({'train': training, 'validation': validation}):
        raise ValueError('Synthetic groups cross train and validation.')

    config = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    rules = KeywordRules(config['keyword_rules'])
    pipeline, best, trials, search_seconds = fit(training, validation, config)
    joblib.dump(pipeline, model_dir / MODEL_FILE, compress=3)
    csv_write(results / 'tfidf_validation_search.csv', trials)
    coefficients = coefficient_rows(pipeline)
    csv_write(results / 'tfidf_coefficients.csv', coefficients)

    validation_inputs = [to_test_input(row) for row in validation]
    scores = {}
    for name in MODEL_NAMES:
        pred = predict_announcements(validation_inputs, name, rules, pipeline, best['threshold'])
        scores[name] = evaluate(validation, pred)
        write_jsonl(results / f'validation_{name}.jsonl', pred)
        json_write(results / f'validation_{name}_metrics.json', scores[name])
    csv_write(results / 'validation_metrics.csv', metric_rows(scores))
    plot_validation(results, scores, coefficients)
    texts, _ = sentence_data(validation)
    timing = {
        'method': 'Median of 11 warmed classifier-only batched runs on the same validation sentences.',
        'n_sentences': len(texts), 'keyword_rule_seconds': benchmark(lambda: rules.predict(texts)),
        'tfidf_logreg_seconds': benchmark(lambda: pipeline.predict_proba(texts)[:, 1] >= best['threshold']),
        'selected_fit_seconds': best['fit_seconds'], 'total_search_seconds': search_seconds,
    }
    source_files = [_relative(path) for path in tracked_method_files()]
    artifacts = [p for p in results.iterdir() if p.name.startswith(('validation_', 'tfidf_', 'fig0'))]
    json_write(results / 'training_run.json', {
        'dataset_version': release['dataset_version'], 'dataset_tag': DATASET_TAG,
        'data_sha256': {'train.jsonl': train_hash, 'validation.jsonl': val_hash},
        'config_sha256': sha256(CONFIG), 'environment': environment(), 'seed': config['random_seed'],
        'selection_metric': config['tfidf_logreg']['selection_metric'],
        'selection': {key: val for key, val in best.items() if key != 'fit_seconds'},
        'pipeline_settings': {'solver': 'liblinear', 'max_iter': 2000, 'sublinear_tf': True,
                              'lowercase': True},
        'training_counts': {'announcements': len(training), 'sentences': len(sentence_data(training)[0])},
        'candidate_fits': len(trials) // len(config['tfidf_logreg']['thresholds']),
        'candidate_threshold_evaluations': len(trials), 'timing': timing,
        'method_sha256': {name: sha256(ROOT / name) for name in source_files},
        'model_sha256': sha256(model_dir / MODEL_FILE),
        'validation_artifact_sha256': {path.name: sha256(path) for path in sorted(artifacts)},
    })
    for name, metrics in scores.items():
        print(f"{name}: action F1={metrics['action_classification']['f1']:.4f}, "
              f"span F1={metrics['entity_extraction']['overall']['f1']:.4f}, "
              f"record F1={metrics['task_records']['f1']:.4f}")


def _relative(path):
    return path.relative_to(ROOT).as_posix()


def tracked_method_files():
    paths = [CONFIG, RELEASE, ROOT / 'requirements-baselines.txt', ROOT / 'src/__init__.py',
             ROOT / 'src/data/__init__.py', ROOT / 'src/data/records.py', ROOT / 'src/data/validate.py']
    for directory in ('src/baselines', 'src/postprocessing', 'src/evaluation', 'scripts/baselines'):
        paths.extend((ROOT / directory).glob('*.py'))
    return sorted(paths)


def verify(run):
    expected = {
        **{DATA / name: value for name, value in run['data_sha256'].items()},
        **{ROOT / name: value for name, value in run['method_sha256'].items()},
        **{RESULTS / name: value for name, value in run['validation_artifact_sha256'].items()},
        MODEL_DIR / MODEL_FILE: run['model_sha256'],
    }
    for path, digest in expected.items():
        if sha256(path) != digest:
            raise ValueError(f'Baseline integrity check failed: {_relative(path)}')


def freeze():
    run = json_read(RESULTS / 'training_run.json')
    verify(run)
    json_write(FREEZE, {
        'frozen_at_utc': now(),
        'authentic_test_gold_used': False,
        'authentic_test_text_used_to_select_models': False,
        'method': 'Classical methods selected using the released synthetic train and validation splits.',
        'training_run_sha256': sha256(RESULTS / 'training_run.json'),
        **{key: value for key, value in run.items() if key != 'timing'},
    }, mode='x')
    print(f'Frozen classical baseline: {_relative(FREEZE)} ({sha256(FREEZE)})')


def blind_test():
    frozen = json_read(FREEZE)
    verify(frozen)
    if sha256(RESULTS / 'training_run.json') != frozen['training_run_sha256']:
        raise ValueError('Training run metadata is inconsistent with the freeze.')
    stack = ('scikit-learn', 'joblib', 'numpy', 'scipy', 'threadpoolctl')
    if any(version(name) != frozen['environment'][name] for name in stack):
        raise ValueError('Install the pinned baseline dependencies before loading the model.')
    release = json_read(RELEASE)
    inputs, input_hash = released('test_inputs', release)
    if any(validate_inputs_record(row) or row['source'] != 'real' for row in inputs):
        raise ValueError('The authentic input contract failed.')

    config = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    rules = KeywordRules(config['keyword_rules'])
    # The trusted local model artifact is verified against the freeze before deserialization.
    pipeline = joblib.load(MODEL_DIR / MODEL_FILE)
    threshold = frozen['selection']['threshold']
    predictions = {}
    for name in MODEL_NAMES:
        predictions[name] = predict_announcements(inputs, name, rules, pipeline, threshold)
        validate_predictions(inputs, predictions[name])

    files = {}
    for name, rows in predictions.items():
        path = RESULTS / f'test_{name}.jsonl'
        temporary = path.with_suffix('.jsonl.tmp')
        write_jsonl(temporary, rows)
        validate_predictions(inputs, read_jsonl(temporary))
        temporary.replace(path)
        files[name] = {'path': _relative(path), 'sha256': sha256(path), 'count': len(rows)}
    test_manifest = RESULTS / 'test_prediction_manifest.json'
    report = {
        'status': 'success', 'dataset_version': release['dataset_version'],
        'input': {'path': 'data/processed/test_inputs.jsonl', 'sha256': input_hash, 'count': len(inputs)},
        'freeze': {'path': _relative(FREEZE), 'sha256': sha256(FREEZE)},
        'predictions': files, 'validated_against_label_free_inputs': True,
    }
    previous = json_read(test_manifest) if test_manifest.exists() else {}
    if report != {key: value for key, value in previous.items() if key != 'finished_at_utc'}:
        json_write(test_manifest, {'finished_at_utc': now(), **report})
    print(f'Validated {len(inputs)} authentic predictions per baseline.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    training = sub.add_parser('train', help='Run synthetic training and validation.')
    training.add_argument('--run-dir', type=Path, help='Write a separate, reproducible training run.')
    sub.add_parser('freeze', help='Freeze the canonical synthetic validation run.')
    sub.add_parser('test', help='Predict on the label-free authentic release using the freeze.')
    args = parser.parse_args()
    try:
        if args.command == 'train':
            train(args.run_dir)
        elif args.command == 'freeze':
            freeze()
        else:
            blind_test()
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Baseline run failed: {exc}\n')


if __name__ == '__main__':
    main()
