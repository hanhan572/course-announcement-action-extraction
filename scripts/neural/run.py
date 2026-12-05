"""Train, select, freeze and run the BiLSTM pipeline (Stage 3) from the repository root.

    python -m scripts.neural.prepare_embeddings     # once: GloVe 6B 100d -> data/embeddings/
    python -m scripts.neural.run train              # synthetic train/validation only
    python -m scripts.neural.run freeze             # write docs/model_freeze_neural.json
    python -m scripts.neural.run test               # label-free authentic inference with the frozen model

`train --run-dir DIR` writes a separate reproduction run and leaves the canonical artifacts untouched.
"""

import argparse
import csv
import hashlib
import itertools
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from src.data.records import read_jsonl, to_test_input, write_jsonl
from src.data.validate import check_group_leakage, validate_inputs_record, validate_records
from src.evaluation.metrics import action_metrics, evaluate
from src.evaluation.validate_predictions import validate_predictions
from src.neural.data import LABELS, announcement_examples, sentence_examples
from src.neural.predict import POLICIES, NeuralPredictor, assemble
from src.neural.train import (classifier_probabilities, pick_device, span_f1, tagger_labels, train_classifier,
                              train_tagger)
from src.neural.vocab import build_vocabulary, coverage, embedding_matrix, read_glove

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed'
RELEASE = ROOT / 'docs/data_release_manifest.json'
CONFIG = ROOT / 'configs/neural.yaml'
FREEZE = ROOT / 'docs/model_freeze_neural.json'
BASELINE_FREEZE = ROOT / 'docs/model_freeze_baselines.json'
BASELINE_TEST_MANIFEST = ROOT / 'results/baselines/test_prediction_manifest.json'
MODEL_DIR = ROOT / 'models/neural'
RESULTS = ROOT / 'results/neural'
DATASET_TAG = 'stage1-data-final'
ARTIFACTS = ('action_classifier.pt', 'bio_tagger.pt', 'vocabulary.json', 'label_mapping.json', 'model_config.json')
PACKAGES = ('torch', 'numpy', 'PyYAML', 'matplotlib', 'scikit-learn')


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return Path(path).resolve().relative_to(ROOT).as_posix()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def json_write(path: Path, value, mode='w'):
    with open(path, mode, encoding='utf-8') as f:
        f.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def csv_write(path: Path, rows: list[dict]):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def released(split: str, manifest: dict):
    path = DATA / f'{split}.jsonl'
    digest = sha256(path)
    if digest != manifest['file_hashes'][path.name]['sha256']:
        raise ValueError(f'SHA-256 mismatch for {path.name}')
    rows = read_jsonl(path)
    if len(rows) != manifest['counts'][split]:
        raise ValueError(f'Unexpected count for {path.name}')
    return rows, digest


def method_files() -> list[Path]:
    paths = [CONFIG, ROOT / 'requirements-neural.txt', ROOT / 'src/data/records.py', ROOT / 'src/data/validate.py']
    for d in ('src/neural', 'src/postprocessing', 'src/evaluation', 'scripts/neural'):
        paths.extend(sorted((ROOT / d).glob('*.py')))
    return sorted(paths)


def environment() -> dict:
    return {'python': platform.python_version(), **{p: version(p) for p in PACKAGES}}


def grid(search: dict) -> list[dict]:
    keys = list(search)
    return [dict(zip(keys, values)) for values in itertools.product(*(search[k] for k in keys))]


def best_threshold(labels, probs, thresholds):
    best = None
    for t in thresholds:
        m = action_metrics(labels, [int(p >= t) for p in probs])
        key = (m['f1'], m['precision'], -abs(t - 0.5))
        if best is None or key > best[0]:
            best = (key, t, m)
    return best[1], best[2]


def train(run_dir: Path | None):
    if run_dir is None and FREEZE.exists():
        raise ValueError('The canonical neural run is frozen. Use --run-dir for a reproduction run.')
    model_dir = run_dir / 'models' if run_dir else MODEL_DIR
    results = run_dir / 'results' if run_dir else RESULTS
    model_dir.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    seed = cfg['random_seed']
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = pick_device(cfg['device'])
    release = json.loads(RELEASE.read_text(encoding='utf-8'))
    training, train_hash = released('train', release)
    validation, val_hash = released('validation', release)
    for name, split in (('train', training), ('validation', validation)):
        if validate_records(split) or any(r['source'] != 'synthetic' for r in split):
            raise ValueError(f'Invalid synthetic {name} split')
    if check_group_leakage({'train': training, 'validation': validation}):
        raise ValueError('Synthetic groups cross train and validation')

    # ---- vocabulary and pretrained embeddings (training text + GloVe word list only) ----
    emb = cfg['embeddings']
    glove_path = ROOT / emb['local_path']
    if not glove_path.exists():
        raise ValueError(f'Missing {emb["local_path"]}; run python -m scripts.neural.prepare_embeddings')
    glove_all = read_glove(glove_path, emb['dimension'])
    glove_top = list(itertools.islice(glove_all, emb['glove_top_n']))
    vocab, vstats = build_vocabulary(training, glove_all, glove_top, emb['lowercase'])
    pretrained, hits = embedding_matrix(vocab, glove_all, emb['dimension'], seed, emb['unk_init_std'])
    rng = np.random.default_rng(seed + 1)
    random_matrix = rng.normal(0, emb['unk_init_std'], size=pretrained.shape).astype(np.float32)
    random_matrix[0] = 0.0
    vstats.update({'glove_file_sha256': sha256(glove_path), 'glove_vocabulary_size': len(glove_all),
                   'vocabulary_rows_initialized_from_glove': hits,
                   'validation_coverage_diagnostic': coverage(validation, vocab)})
    del glove_all
    log(f'Vocabulary {len(vocab)} (train types {vstats["training_token_types"]}, '
        f'GloVe type coverage {vstats["training_type_coverage"]:.3f}) on {device}')

    tr_s, va_s = sentence_examples(training, vocab), sentence_examples(validation, vocab)
    tr_a, va_a = announcement_examples(training, vocab), announcement_examples(validation, vocab)
    val_labels = [int(e['label']) for e in va_s]
    lengths = {'max_sentence_tokens_train': max(e['n_tokens'] for e in tr_s),
               'max_announcement_tokens_train': max(len(e['tokens']) for e in tr_a),
               'truncation': 'none'}

    # ---- classifier search ----
    cls_rows, cls_best, cls_histories = [], None, {}
    for i, hp in enumerate(grid(cfg['classifier']['search'])):
        log(f'Classifier config {i}: {hp}')
        t0 = perf_counter()
        model, epoch, f1_05, hist, pos_weight = train_classifier(tr_s, va_s, pretrained, hp, cfg, device, seed, log)
        probs = classifier_probabilities(model, va_s, device)
        thr, m = best_threshold(val_labels, probs, cfg['classifier']['thresholds'])
        row = {'config_id': i, **hp, 'best_epoch': epoch, 'epochs_run': len(hist), 'f1_at_0.5': f1_05,
               'threshold': thr, 'f1': m['f1'], 'precision': m['precision'], 'recall': m['recall'],
               'seconds': perf_counter() - t0}
        cls_rows.append(row)
        cls_histories[i] = hist
        key = (m['f1'], m['precision'], -i)
        if cls_best is None or key > cls_best[0]:
            cls_best = (key, row, model, probs, pos_weight)
    _, cls_row, classifier, val_probs, pos_weight = cls_best
    log(f'Selected classifier: {cls_row}')

    # ---- tagger search ----
    tag_rows, tag_best, tag_histories = [], None, {}
    for i, hp in enumerate(grid(cfg['tagger']['search'])):
        log(f'Tagger config {i}: {hp}')
        t0 = perf_counter()
        model, epoch, f1, hist = train_tagger(tr_a, va_a, validation, pretrained, hp, cfg, device, seed, log)
        sp = span_f1(validation, va_a, tagger_labels(model, va_a, device))
        row = {'config_id': i, **hp, 'best_epoch': epoch, 'epochs_run': len(hist), 'span_f1': sp['f1'],
               'span_precision': sp['precision'], 'span_recall': sp['recall'], 'seconds': perf_counter() - t0}
        tag_rows.append(row)
        tag_histories[i] = hist
        key = (sp['f1'], sp['precision'], -i)
        if tag_best is None or key > tag_best[0]:
            tag_best = (key, row, model)
    _, tag_row, tagger = tag_best
    log(f'Selected tagger: {tag_row}')

    # ---- inference policy (validation complete-record F1) ----
    val_inputs = [to_test_input(r) for r in validation]
    tags = tagger_labels(tagger, va_a, device)
    toks = [a['tokens'] for a in va_a]
    policy_rows, policy_best = [], None
    for policy in cfg['pipeline']['policies']:
        pred = assemble(val_inputs, val_probs, tags, toks, cls_row['threshold'], policy,
                        cfg['pipeline']['drop_unlinked_deadlines'])
        scores = evaluate(validation, pred)
        row = {'policy': policy, 'record_f1': scores['task_records']['f1'],
               'record_precision': scores['task_records']['precision'],
               'record_recall': scores['task_records']['recall'],
               'exact_announcement_accuracy': scores['task_records']['accuracy'],
               'span_f1': scores['entity_extraction']['overall']['f1'],
               'task_span_f1': scores['entity_extraction']['TASK']['f1']}
        policy_rows.append(row)
        key = (row['record_f1'], row['exact_announcement_accuracy'], policy == 'no_gating')
        if policy_best is None or key > policy_best[0]:
            policy_best = (key, policy, pred, scores)
    _, policy, val_pred, val_scores = policy_best
    log(f'Selected policy: {policy} -> record F1 {val_scores["task_records"]["f1"]:.4f}')

    # ---- validation-only ablation: random vs pretrained embeddings ----
    ablation = []
    if cfg['ablation']['random_embeddings']:
        hp_c = {k: cls_row[k] for k in cfg['classifier']['search']}
        hp_t = {k: tag_row[k] for k in cfg['tagger']['search']}
        hp_c['freeze_embeddings'] = hp_t['freeze_embeddings'] = False  # random vectors must be trainable
        log('Ablation: random embeddings')
        m_c, ep_c, _, _, _ = train_classifier(tr_s, va_s, random_matrix, hp_c, cfg, device, seed, log)
        pr = classifier_probabilities(m_c, va_s, device)
        thr_r, m_r = best_threshold(val_labels, pr, cfg['classifier']['thresholds'])
        m_t, ep_t, _, _ = train_tagger(tr_a, va_a, validation, random_matrix, hp_t, cfg, device, seed, log)
        tg_r = tagger_labels(m_t, va_a, device)
        sp_r = span_f1(validation, va_a, tg_r)
        rec_r = evaluate(validation, assemble(val_inputs, pr, tg_r, toks, thr_r, policy))
        ablation = [
            {'embeddings': 'GloVe 6B 100d (selected)', 'action_f1': cls_row['f1'], 'span_f1': tag_row['span_f1'],
             'record_f1': val_scores['task_records']['f1'], 'classifier_epoch': cls_row['best_epoch'],
             'tagger_epoch': tag_row['best_epoch']},
            {'embeddings': 'random init, fine-tuned', 'action_f1': m_r['f1'], 'span_f1': sp_r['f1'],
             'record_f1': rec_r['task_records']['f1'], 'classifier_epoch': ep_c, 'tagger_epoch': ep_t}]
        log(f'Ablation: {ablation}')

    # ---- save artifacts ----
    torch.save(classifier.state_dict(), model_dir / 'action_classifier.pt')
    torch.save(tagger.state_dict(), model_dir / 'bio_tagger.pt')
    vocab.save(model_dir / 'vocabulary.json', {'policy': 'lowercased training tokens + top-N GloVe words',
                                               'glove_top_n': emb['glove_top_n']})
    json_write(model_dir / 'label_mapping.json', {'labels': LABELS, 'label_to_id': {l: i for i, l in enumerate(LABELS)}})
    model_config = {
        'model_name': 'bilstm', 'embedding': emb['version'], 'embedding_dim': emb['dimension'],
        'lowercase': emb['lowercase'], 'tokenizer': r"\w+(?:['’]\w+)*|[^\w\s]",
        'classifier': {k: cls_row[k] for k in cfg['classifier']['search']} | {
            'architecture': 'embedding -> dropout -> BiLSTM(1 layer) -> masked mean+max pooling -> dropout -> linear',
            'loss': 'BCEWithLogitsLoss', 'pos_weight': pos_weight, 'best_epoch': cls_row['best_epoch']},
        'tagger': {k: tag_row[k] for k in cfg['tagger']['search']} | {
            'architecture': 'embedding -> dropout -> BiLSTM(1 layer) over the whole announcement -> dropout -> linear(5)',
            'loss': 'token cross-entropy, padding ignored', 'best_epoch': tag_row['best_epoch'],
            'decoding': 'argmax; I-X not continuing X becomes B-X; spans closed at sentence boundaries'},
        'classification_threshold': cls_row['threshold'], 'inference_policy': policy,
        'drop_unlinked_deadlines': cfg['pipeline']['drop_unlinked_deadlines'],
        'training': cfg['training'], 'seed': seed, 'device': str(device),
    }
    json_write(model_dir / 'model_config.json', model_config)

    write_jsonl(results / 'validation_bilstm.jsonl', val_pred)
    json_write(results / 'validation_bilstm_metrics.json', val_scores)
    csv_write(results / 'classifier_search.csv', cls_rows)
    csv_write(results / 'tagger_search.csv', tag_rows)
    csv_write(results / 'policy_selection.csv', policy_rows)
    if ablation:
        csv_write(results / 'ablation_embeddings.csv', ablation)
    csv_write(results / 'training_history_classifier.csv',
              [{'config_id': i, **h} for i, hs in cls_histories.items() for h in hs])
    csv_write(results / 'training_history_tagger.csv',
              [{'config_id': i, **h} for i, hs in tag_histories.items() for h in hs])
    from scripts.neural.reporting import plot_neural
    plot_neural(results, cls_histories[cls_row['config_id']], tag_histories[tag_row['config_id']], val_scores)
    (results / 'training_log.txt').write_text('\n'.join(log_lines) + '\n', encoding='utf-8')
    run = {
        'dataset_version': release['dataset_version'], 'dataset_tag': DATASET_TAG,
        'data_sha256': {'train.jsonl': train_hash, 'validation.jsonl': val_hash},
        'config_sha256': sha256(CONFIG), 'environment': environment(), 'seed': seed, 'device': str(device),
        'embeddings': {k: emb[k] for k in ('source', 'version', 'dimension', 'url', 'glove_top_n')} | vstats,
        'sequence_lengths': lengths,
        'classifier_selection': cls_row, 'tagger_selection': tag_row, 'policy_selection': policy_rows,
        'selected_policy': policy, 'classification_threshold': cls_row['threshold'], 'ablation': ablation,
        'validation_summary': {'action_f1': val_scores['action_classification']['f1'],
                               'span_f1': val_scores['entity_extraction']['overall']['f1'],
                               'record_f1': val_scores['task_records']['f1'],
                               'exact_accuracy': val_scores['task_records']['accuracy']},
        'method_sha256': {rel(p): sha256(p) for p in method_files()},
        'model_sha256': {name: sha256(model_dir / name) for name in ARTIFACTS},
        'validation_artifact_sha256': {p.name: sha256(p) for p in sorted(results.iterdir())
                                       if p.is_file() and not p.name.startswith(('test_', '.'))
                                       and p.name != 'training_run.json'},
    }
    json_write(results / 'training_run.json', run)
    log(json.dumps(run['validation_summary']))


def verify(run: dict):
    expected = {**{DATA / k: v for k, v in run['data_sha256'].items()},
                **{ROOT / k: v for k, v in run['method_sha256'].items()},
                **{MODEL_DIR / k: v for k, v in run['model_sha256'].items()},
                **{RESULTS / k: v for k, v in run['validation_artifact_sha256'].items()}}
    for path, digest in expected.items():
        if sha256(path) != digest:
            raise ValueError(f'Neural integrity check failed: {rel(path)}')


def git_head() -> str | None:
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def freeze():
    run = json.loads((RESULTS / 'training_run.json').read_text(encoding='utf-8'))
    verify(run)
    baseline = json.loads(BASELINE_FREEZE.read_text(encoding='utf-8'))
    if baseline.get('authentic_test_gold_used') is not False:
        raise ValueError('Baseline freeze does not state that authentic gold was unused')
    json_write(FREEZE, {
        'frozen_at_utc': now(),
        'authentic_test_gold_used': False,
        'authentic_test_text_used_to_select_models': False,
        'statement': ('All neural choices (tokenization, vocabulary, embeddings, architecture, hyperparameters, '
                      'checkpoints, classification threshold, BIO decoding, task-filtering policy, shared '
                      'post-processing and evaluation code) were selected on the synthetic train/validation '
                      'splits only. data/processed/test_gold.jsonl was not present locally and the '
                      'sealed/test-gold branch had not been fetched when this file was written.'),
        'base_commit': git_head(),
        'training_run_sha256': sha256(RESULTS / 'training_run.json'),
        'baseline_freeze_sha256': sha256(BASELINE_FREEZE),
        'baseline_test_manifest_sha256': sha256(BASELINE_TEST_MANIFEST),
        **{k: v for k, v in run.items()},
    }, mode='x')
    print(f'Frozen neural pipeline: {rel(FREEZE)} ({sha256(FREEZE)})')


def blind_test():
    if (DATA / 'test_gold.jsonl').exists():
        print('Note: test_gold.jsonl is present locally; inference below still reads only test_inputs.jsonl.')
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    verify(frozen)
    if sha256(RESULTS / 'training_run.json') != frozen['training_run_sha256']:
        raise ValueError('training_run.json is inconsistent with the freeze')
    release = json.loads(RELEASE.read_text(encoding='utf-8'))
    inputs, input_hash = released('test_inputs', release)
    if any(validate_inputs_record(r) or r['source'] != 'real' for r in inputs):
        raise ValueError('Authentic input contract failed')
    predictor = NeuralPredictor(MODEL_DIR, 'cpu')
    pred = predictor.predict(inputs)
    validate_predictions(inputs, pred)
    path = RESULTS / 'test_bilstm.jsonl'
    write_jsonl(path, pred)
    validate_predictions(inputs, read_jsonl(path))
    json_write(RESULTS / 'test_prediction_manifest.json', {
        'finished_at_utc': now(), 'status': 'success', 'dataset_version': release['dataset_version'],
        'input': {'path': 'data/processed/test_inputs.jsonl', 'sha256': input_hash, 'count': len(inputs)},
        'freeze': {'path': rel(FREEZE), 'sha256': sha256(FREEZE)},
        'predictions': {'bilstm': {'path': rel(path), 'sha256': sha256(path), 'count': len(pred)}},
        'validated_against_label_free_inputs': True})
    print(f'Validated {len(pred)} authentic BiLSTM predictions -> {rel(path)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--run-dir', type=Path)
    sub.add_parser('freeze')
    sub.add_parser('test')
    args = parser.parse_args()
    try:
        {'train': lambda: train(args.run_dir), 'freeze': freeze, 'test': blind_test}[args.command]()
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Neural run failed: {exc}\n')


if __name__ == '__main__':
    main()
