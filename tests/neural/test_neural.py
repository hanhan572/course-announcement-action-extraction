from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.records import bio_labels, build_record, read_jsonl, to_test_input
from src.evaluation.validate_predictions import validate_predictions
from src.neural.data import (LABELS, Token, announcement_examples, announcement_tokens, bio_from_spans,
                             collate_announcements, collate_sentences, repair_bio, sentence_examples,
                             spans_from_bio)
from src.neural.models import BiLSTMClassifier, BiLSTMTagger
from src.neural.predict import assemble
from src.neural.vocab import Vocabulary, build_vocabulary, embedding_matrix

ROOT = Path(__file__).resolve().parents[2]


def _records():
    rows = []
    for aid, text, tasks in [
        ('a1', 'Please submit Homework 4 by December 8. Lecture slides are now available.',
         [{'task_text': 'submit Homework 4', 'deadline_text': 'December 8', 'deadline_normalized': '2026-12-08'}]),
        ('a2', 'Please finish the quiz. It is due tomorrow.',
         [{'task_text': 'finish the quiz', 'deadline_text': 'tomorrow', 'deadline_normalized': '2026-12-04'}]),
        ('a3', 'Submit HW3 and complete the survey by Monday.',
         [{'task_text': 'Submit HW3', 'deadline_text': 'Monday', 'deadline_normalized': '2026-12-07'},
          {'task_text': 'complete the survey', 'deadline_text': 'Monday', 'deadline_normalized': '2026-12-07'}]),
    ]:
        rec, _ = build_record(aid, 'synthetic', 'g' + aid, '2026-12-03T09:00:00-05:00', 'America/New_York', text, tasks)
        rows.append(rec)
    return rows


def _released(name):
    path = ROOT / 'data/processed' / name
    if not path.exists():
        pytest.skip(f'{name} not present')
    return read_jsonl(path)


def test_bio_matches_shared_derivation():
    for rec in _records():
        shared = [label for row in bio_labels(rec) for *_, label in row]
        assert bio_from_spans(announcement_tokens(rec), rec['entities']) == shared


@pytest.mark.parametrize('split', ['train.jsonl', 'validation.jsonl'])
def test_round_trip_spans_on_released_data(split):
    for rec in _released(split):
        toks = announcement_tokens(rec)
        decoded = spans_from_bio(toks, bio_from_spans(toks, rec['entities']), rec['text'])
        gold = sorted((e['type'], e['start'], e['end'], e['sentence_id']) for e in rec['entities'])
        assert sorted((e['type'], e['start'], e['end'], e['sentence_id']) for e in decoded) == gold


def test_repair_and_sentence_boundary():
    assert repair_bio(['O', 'I-TASK', 'I-TASK', 'I-DEADLINE', 'B-TASK', 'I-TASK']) == \
        ['O', 'B-TASK', 'I-TASK', 'B-DEADLINE', 'B-TASK', 'I-TASK']
    toks = [Token('a', 0, 1, 0), Token('b', 2, 3, 0), Token('c', 5, 6, 1)]
    spans = spans_from_bio(toks, ['B-TASK', 'I-TASK', 'I-TASK'], 'a b. c')
    assert [(s['start'], s['end'], s['sentence_id']) for s in spans] == [(0, 3, 0), (5, 6, 1)]


def test_vocabulary_uses_training_text_and_glove_list_only():
    glove = {'submit': np.ones(4, dtype=np.float32), 'zebra': np.full(4, 2, dtype=np.float32)}
    vocab, stats = build_vocabulary(_records()[:1], glove, ['the', 'zebra'])
    assert vocab.itos[:2] == ['<pad>', '<unk>']
    assert 'submit' in vocab.stoi and 'zebra' in vocab.stoi and 'quiz' not in vocab.stoi
    matrix, hits = embedding_matrix(vocab, glove, 4, seed=0, unk_std=0.1)
    assert hits == 2 and not matrix[0].any()
    assert np.allclose(matrix[vocab.stoi['zebra']], 2)
    again, _ = embedding_matrix(vocab, glove, 4, seed=0, unk_std=0.1)
    assert np.array_equal(matrix, again)


def test_models_ignore_padding():
    torch.manual_seed(0)
    vocab = Vocabulary(['please', 'submit', 'it'])
    emb = torch.randn(len(vocab), 8)
    clf = BiLSTMClassifier(emb, hidden_dim=4, dropout=0.0).eval()
    tag = BiLSTMTagger(emb, len(LABELS), hidden_dim=4, dropout=0.0).eval()
    short = {'ids': [2, 3], 'label': 1.0}
    long_ = {'ids': [2, 3, 4, 4, 4], 'label': 0.0}
    ids, lengths, _ = collate_sentences([short, long_])
    alone, alone_len, _ = collate_sentences([short])
    with torch.no_grad():
        assert torch.allclose(clf(ids, lengths)[0], clf(alone, alone_len)[0], atol=1e-6)
        out = tag(ids, lengths)
        assert out.shape == (2, 5, len(LABELS))
        assert torch.allclose(out[0, :2], tag(alone, alone_len)[0], atol=1e-6)


def test_examples_and_assemble_produce_valid_predictions():
    records = _records()
    vocab, _ = build_vocabulary(records, None, [])
    inputs = [to_test_input(r) for r in records]
    sent = sentence_examples(inputs, vocab, labelled=False)
    ann = announcement_examples(inputs, vocab, labelled=False)
    assert len(sent) == sum(len(r['sentences']) for r in records)
    ids, lengths, labels = collate_announcements(ann)
    assert ids.shape[0] == len(records) and (labels == 0).all() | (labels == -100).any()
    gold_tags = [bio_from_spans(a['tokens'], r['entities']) for a, r in zip(ann, records)]
    probs = [float(s['actionable']) for r in records for s in r['sentences']]
    for policy in ('no_gating', 'gate_tasks_by_classifier'):
        pred = assemble(inputs, probs, gold_tags, [a['tokens'] for a in ann], 0.5, policy)
        validate_predictions(inputs, pred)
        assert all(p['model_name'] == 'bilstm' for p in pred)
        assert sum(len(p['task_records']) for p in pred) == 4
