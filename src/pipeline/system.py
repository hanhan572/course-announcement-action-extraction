"""Load the frozen keyword_rule, tfidf_logreg and bilstm models behind one interface.

Benchmark evaluation always uses the supplied sentence boundaries. For arbitrary demo text, sentences are
segmented with Stage 1's `src.data.records.split_sentences` (the same splitter that produced the synthetic
data's boundaries). Authentic test boundaries came from Stage 1's PDF import and can differ from what this
splitter produces for the same text, so demo output and benchmark output are not directly comparable.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import yaml

from src.data.records import split_sentences

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAMES = ('keyword_rule', 'tfidf_logreg', 'bilstm')


def text_to_input(text: str, posted_at: str | None = None, timezone: str | None = None,
                  announcement_id: str = 'demo_000001') -> dict:
    """Build a label-free input record (contract fields only) from raw announcement text."""
    sentences = [{k: s[k] for k in ('sentence_id', 'text', 'start', 'end')} for s in split_sentences(text)]
    return {'announcement_id': announcement_id, 'source': 'synthetic', 'group_id': announcement_id,
            'posted_at': posted_at or None, 'timezone': timezone or None, 'text': text, 'sentences': sentences}


def todo_items(prediction: dict) -> list[dict]:
    """Turn a contract prediction into readable to-do items (no deadline is shown if none was extracted)."""
    ents = {e['entity_id']: e for e in prediction['entities']}
    items = []
    for r in prediction['task_records']:
        dl = ents.get(r['deadline_entity_id'])
        items.append({'task': ents[r['task_entity_id']]['text'],
                      'deadline_text': dl['text'] if dl else None,
                      'deadline_normalized': r['deadline_normalized'],
                      'status': ('no deadline' if dl is None else
                                 'resolved' if r['deadline_normalized'] else 'unresolved (ambiguous date)')})
    return items


class AnnouncementSystem:
    """Wraps the three frozen models. Artifacts are read from models/ and configs/ of this checkout."""

    def __init__(self, root: Path = ROOT):
        self.root = Path(root)

    @lru_cache(maxsize=None)
    def _baseline(self):
        import joblib

        from src.baselines.rules import KeywordRules
        config = yaml.safe_load((self.root / 'configs/baselines.yaml').read_text(encoding='utf-8'))
        freeze = json.loads((self.root / 'docs/model_freeze_baselines.json').read_text(encoding='utf-8'))
        # Trusted local artifact from this repository (see docs/baseline_report.md).
        pipeline = joblib.load(self.root / 'models/baselines/tfidf_logreg.joblib')
        return KeywordRules(config['keyword_rules']), pipeline, freeze['selection']['threshold']

    @lru_cache(maxsize=None)
    def _neural(self):
        from src.neural.predict import NeuralPredictor
        return NeuralPredictor(self.root / 'models/neural', 'cpu')

    def predict(self, inputs: list[dict], model: str) -> list[dict]:
        if model == 'bilstm':
            return self._neural().predict(inputs)
        if model in ('keyword_rule', 'tfidf_logreg'):
            from src.baselines.predict import predict_announcements
            rules, pipeline, threshold = self._baseline()
            return predict_announcements(inputs, model, rules, pipeline, threshold)
        raise ValueError(f'Unknown model {model!r}; choose from {MODEL_NAMES}')

    def predict_text(self, text: str, model: str, posted_at: str | None = None,
                     timezone: str | None = None) -> tuple[dict, dict]:
        record = text_to_input(text, posted_at, timezone)
        return record, self.predict([record], model)[0]
