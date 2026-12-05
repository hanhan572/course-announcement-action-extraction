"""Synthetic-validation vs authentic-test descriptive statistics (run after the freeze; needs test_gold).

    python -m scripts.integration.domain_shift   ->  results/final/domain_shift_statistics.csv
"""

import csv
import statistics as st
from pathlib import Path

from src.data.records import read_jsonl, tokenize
from src.neural.vocab import Vocabulary, coverage

ROOT = Path(__file__).resolve().parents[2]


def stats(name, rows, train_words, vocab):
    sents = [s for r in rows for s in r['sentences']]
    ents = [e for r in rows for e in r['entities']]
    tasks = [e for e in ents if e['type'] == 'TASK']
    recs = [x for r in rows for x in r['task_records']]
    linked = [x for x in recs if x['deadline_entity_id']]
    toks = [t.lower() for r in rows for t, _, _ in tokenize(r['text'])]
    cross = 0
    for r in rows:
        by = {e['entity_id']: e for e in r['entities']}
        cross += sum(1 for x in r['task_records'] if x['deadline_entity_id']
                     and by[x['deadline_entity_id']]['sentence_id'] != by[x['task_entity_id']]['sentence_id'])
    lengths = [len(tokenize(r['text'])) for r in rows]
    return {
        'split': name, 'announcements': len(rows), 'sentences': len(sents),
        'mean_tokens_per_announcement': round(st.mean(lengths), 1),
        'median_tokens_per_announcement': st.median(lengths),
        'mean_tokens_per_sentence': round(st.mean(len(tokenize(s['text'])) for s in sents), 1),
        'actionable_sentence_rate': round(sum(s['actionable'] for s in sents) / len(sents), 3),
        'share_announcements_with_task': round(sum(bool(r['task_records']) for r in rows) / len(rows), 3),
        'tasks_per_announcement': round(len(tasks) / len(rows), 2),
        'mean_task_span_tokens': round(st.mean(len(tokenize(e['text'])) for e in tasks), 1),
        'share_tasks_with_deadline': round(len(linked) / len(recs), 3),
        'share_deadlines_null_normalized': round(sum(x['deadline_normalized'] is None for x in linked) / len(linked), 3),
        'cross_sentence_records': cross,
        'oov_rate_vs_training_tokens': round(sum(t not in train_words for t in toks) / len(toks), 3),
        'oov_rate_vs_bilstm_vocabulary': round(coverage(rows, vocab)['oov_rate'], 3),
    }


def main():
    train = read_jsonl(ROOT / 'data/processed/train.jsonl')
    words = {t.lower() for r in train for t, _, _ in tokenize(r['text'])}
    vocab = Vocabulary.load(ROOT / 'models/neural/vocabulary.json')
    rows = [stats('synthetic_validation', read_jsonl(ROOT / 'data/processed/validation.jsonl'), words, vocab),
            stats('authentic_test', read_jsonl(ROOT / 'data/processed/test_gold.jsonl'), words, vocab)]
    with open(ROOT / 'results/final/domain_shift_statistics.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('Wrote results/final/domain_shift_statistics.csv')


if __name__ == '__main__':
    main()
