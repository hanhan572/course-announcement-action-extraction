"""One-command reproduction of the Stage 2 + Stage 3 experiments.

Default (safe) mode never overwrites frozen artifacts:
  1. checks data availability, release hashes and schemas;
  2. runs the test suite;
  3. retrains both classical baselines and the BiLSTM into a separate run directory (synthetic data only);
  4. regenerates label-free authentic predictions from the FROZEN artifacts and checks they match the manifests;
  5. if data/processed/test_gold.jsonl is present (authorized access only), recomputes all final metrics,
     error analysis and figures.

    python -m scripts.integration.reproduce_experiments [--run-dir ../reproduction] [--skip-training]

Needs data/embeddings/glove.6B.100d.txt (python -m scripts.neural.prepare_embeddings) for BiLSTM training.
No external data collection or LLM calls are made.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def step(title, cmd):
    print(f'\n=== {title}\n$ {" ".join(cmd)}', flush=True)
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode:
        raise SystemExit(f'FAILED: {title} (exit {result.returncode})')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-dir', type=Path, default=ROOT.parent / 'course-announcement-reproduction')
    parser.add_argument('--skip-training', action='store_true')
    args = parser.parse_args()

    manifest = json.loads((ROOT / 'docs/data_release_manifest.json').read_text())
    for name in ('train.jsonl', 'validation.jsonl', 'test_inputs.jsonl'):
        path = ROOT / 'data/processed' / name
        if not path.exists():
            raise SystemExit(f'Missing required input {path.relative_to(ROOT)}')
        if sha256(path) != manifest['file_hashes'][name]['sha256']:
            raise SystemExit(f'Hash mismatch: {name}')
    print('Release files present and hashes match the manifest.')
    step('Validate data contract', [PY, 'scripts/data/validate_all.py'])
    step('Unit and integration tests', [PY, '-m', 'pytest', '-q', 'tests'])

    if not args.skip_training:
        if not (ROOT / 'data/embeddings/glove.6B.100d.txt').exists():
            raise SystemExit('Missing GloVe vectors: run python -m scripts.neural.prepare_embeddings')
        step('Retrain classical baselines (synthetic only)',
             [PY, '-m', 'scripts.baselines.run', 'train', '--run-dir', str(args.run_dir / 'baselines')])
        step('Retrain BiLSTM pipeline (synthetic only)',
             [PY, '-m', 'scripts.neural.run', 'train', '--run-dir', str(args.run_dir / 'neural')])

    with tempfile.TemporaryDirectory() as tmp:
        for model, manifest_path in (('keyword_rule', 'results/baselines/test_prediction_manifest.json'),
                                     ('tfidf_logreg', 'results/baselines/test_prediction_manifest.json'),
                                     ('bilstm', 'results/neural/test_prediction_manifest.json')):
            out = Path(tmp) / f'{model}.jsonl'
            step(f'Label-free authentic inference with frozen {model}',
                 [PY, '-m', 'src.pipeline.cli', '--model', model, '--inputs', 'data/processed/test_inputs.jsonl',
                  '--output', str(out)])
            expected = json.loads((ROOT / manifest_path).read_text())['predictions'][model]['sha256']
            status = 'identical to' if sha256(out) == expected else 'DIFFERENT from'
            print(f'{model}: regenerated predictions are {status} the frozen file')

    if (ROOT / 'data/processed/test_gold.jsonl').exists():
        step('Final common evaluation', [PY, '-m', 'scripts.integration.evaluate_all'])
        step('Domain-shift statistics', [PY, '-m', 'scripts.integration.domain_shift'])
        step('Error analysis', [PY, '-m', 'scripts.integration.error_analysis'])
        step('Figures', [PY, '-m', 'scripts.integration.make_figures'])
    else:
        print('\ntest_gold.jsonl not present: skipped final scoring (see README, "Data access").')
    print('\nReproduction finished.')


if __name__ == '__main__':
    main()
