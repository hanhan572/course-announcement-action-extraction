import json
from pathlib import Path

import pytest

from src.data.records import read_jsonl, to_test_input
from src.evaluation.metrics import evaluate
from src.evaluation.validate_predictions import validate_predictions
from src.pipeline import MODEL_NAMES, AnnouncementSystem, text_to_input, todo_items
from src.pipeline.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[2]
NEEDS_MODELS = pytest.mark.skipif(not (ROOT / 'models/neural/bio_tagger.pt').exists(),
                                  reason='frozen neural artifacts not present')
EXAMPLE = ('Lecture slides are now available. Please submit Homework 4 by December 8 at 11:59 PM. '
           'Complete the course survey. The review session is optional.')


@pytest.fixture(scope='module')
def system():
    return AnnouncementSystem()


def test_text_to_input_is_label_free_and_offset_correct():
    rec = text_to_input(EXAMPLE, '2026-12-03T09:00:00-05:00', 'America/New_York')
    assert 'entities' not in rec and 'task_records' not in rec
    assert all(rec['text'][s['start']:s['end']] == s['text'] for s in rec['sentences'])
    assert len(rec['sentences']) == 4


@NEEDS_MODELS
@pytest.mark.parametrize('model', MODEL_NAMES)
def test_every_model_returns_valid_contract(system, model):
    rec, pred = system.predict_text(EXAMPLE, model, '2026-12-03T09:00:00-05:00', 'America/New_York')
    validate_predictions([rec], [pred])
    assert pred['model_name'] == model
    for item in todo_items(pred):
        assert item['task']
        if item['deadline_text'] is None:
            assert item['deadline_normalized'] is None


@NEEDS_MODELS
def test_bilstm_end_to_end_on_fixtures_is_scorable(system):
    fixtures = read_jsonl(ROOT / 'data/fixtures/fixtures.jsonl')
    preds = system.predict([to_test_input(r) for r in fixtures], 'bilstm')
    scores = evaluate(fixtures, preds)
    assert 0.0 <= scores['task_records']['f1'] <= 1.0


@NEEDS_MODELS
def test_bilstm_example_finds_the_homework(system):
    _, pred = system.predict_text(EXAMPLE, 'bilstm', '2026-12-03T09:00:00-05:00', 'America/New_York')
    tasks = [i['task'].lower() for i in todo_items(pred)]
    assert any('homework 4' in t for t in tasks)


@NEEDS_MODELS
def test_cli_batch_and_text(tmp_path, capsys):
    out = tmp_path / 'p.jsonl'
    cli_main(['--model', 'bilstm', '--inputs', str(ROOT / 'data/fixtures/fixtures.jsonl'), '--output', str(out)])
    assert len(read_jsonl(out)) == len(read_jsonl(ROOT / 'data/fixtures/fixtures.jsonl'))
    cli_main(['--model', 'tfidf_logreg', '--text', EXAMPLE, '--json'])
    assert json.loads(capsys.readouterr().out.split('\n', 1)[1])['model_name'] == 'tfidf_logreg'


@NEEDS_MODELS
def test_frozen_test_predictions_match_manifest():
    import hashlib
    if not (ROOT / 'results/neural/test_prediction_manifest.json').exists():
        pytest.skip('authentic BiLSTM predictions not generated yet')
    manifest = json.loads((ROOT / 'results/neural/test_prediction_manifest.json').read_text())
    entry = manifest['predictions']['bilstm']
    assert hashlib.sha256((ROOT / entry['path']).read_bytes()).hexdigest() == entry['sha256']
    inputs = read_jsonl(ROOT / 'data/processed/test_inputs.jsonl')
    validate_predictions(inputs, read_jsonl(ROOT / entry['path']))
