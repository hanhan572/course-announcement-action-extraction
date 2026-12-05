"""Label-free BiLSTM inference that writes the shared prediction contract.

Pipeline (frozen policy recorded in docs/model_freeze_neural.json):
1. classify every supplied sentence with the BiLSTM classifier (threshold from validation);
2. BIO-tag the whole announcement with the BiLSTM tagger and decode spans with original offsets;
3. apply the task-filtering policy (`no_gating` or `gate_tasks_by_classifier`); DEADLINE spans are never gated;
4. link tasks and deadlines and normalize dates with Royce's shared `build_task_records`;
5. drop DEADLINE spans the linker attached to no task (same convention as the classical pipeline).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.postprocessing import build_task_records

from .data import LABELS, announcement_examples, sentence_examples, spans_from_bio
from .models import BiLSTMClassifier, BiLSTMTagger
from .train import classifier_probabilities, tagger_labels
from .vocab import Vocabulary

POLICIES = ('no_gating', 'gate_tasks_by_classifier')


def assemble(inputs: list[dict], probabilities: list[float], tag_rows: list[list[str]], token_rows: list[list],
             threshold: float, policy: str, drop_unlinked_deadlines: bool = True) -> list[dict]:
    """Combine classifier probabilities and tagger labels into contract predictions (no gold access)."""
    if policy not in POLICIES:
        raise ValueError(f'Unknown policy {policy}')
    outputs, k = [], 0
    for row, labels, toks in zip(inputs, tag_rows, token_rows, strict=True):
        sentences, actionable = [], {}
        for sentence in row['sentences']:
            p = float(probabilities[k])
            k += 1
            actionable[sentence['sentence_id']] = int(p >= threshold)
            sentences.append({'sentence_id': sentence['sentence_id'],
                              'predicted_actionable': actionable[sentence['sentence_id']],
                              'action_probability': min(max(p, 0.0), 1.0)})
        entities = spans_from_bio(toks, labels[:len(toks)], row['text']) if toks else []
        if policy == 'gate_tasks_by_classifier':
            entities = [e for e in entities if e['type'] == 'DEADLINE' or actionable[e['sentence_id']]]
        records = build_task_records(row['text'], row['sentences'], entities, row['posted_at'], row['timezone'])
        if drop_unlinked_deadlines:
            linked = {r['deadline_entity_id'] for r in records}
            entities = [e for e in entities if e['type'] == 'TASK' or e['entity_id'] in linked]
        outputs.append({'announcement_id': row['announcement_id'], 'model_name': 'bilstm',
                        'sentences': sentences, 'entities': entities, 'task_records': records})
    return outputs


class NeuralPredictor:
    """Load the frozen artifacts from models/neural/ and predict on label-free inputs."""

    def __init__(self, model_dir: Path, device: str = 'cpu'):
        model_dir = Path(model_dir)
        self.config = json.loads((model_dir / 'model_config.json').read_text(encoding='utf-8'))
        self.vocab = Vocabulary.load(model_dir / 'vocabulary.json')
        self.device = torch.device(device)
        dim = self.config['embedding_dim']
        dummy = torch.zeros(len(self.vocab), dim)
        c, t = self.config['classifier'], self.config['tagger']
        self.classifier = BiLSTMClassifier(dummy, c['hidden_dim'], c['dropout'], c['freeze_embeddings'])
        self.classifier.load_state_dict(torch.load(model_dir / 'action_classifier.pt', map_location='cpu',
                                                   weights_only=True))
        self.tagger = BiLSTMTagger(dummy, len(LABELS), t['hidden_dim'], t['dropout'], t['freeze_embeddings'])
        self.tagger.load_state_dict(torch.load(model_dir / 'bio_tagger.pt', map_location='cpu', weights_only=True))
        self.classifier.to(self.device).eval()
        self.tagger.to(self.device).eval()
        self.threshold = self.config['classification_threshold']
        self.policy = self.config['inference_policy']

    def raw(self, inputs: list[dict]):
        sent = sentence_examples(inputs, self.vocab, labelled=False)
        ann = announcement_examples(inputs, self.vocab, labelled=False)
        probs = classifier_probabilities(self.classifier, sent, self.device)
        tags = tagger_labels(self.tagger, ann, self.device)
        return probs, tags, [a['tokens'] for a in ann]

    def predict(self, inputs: list[dict], policy: str | None = None, threshold: float | None = None) -> list[dict]:
        probs, tags, toks = self.raw(inputs)
        return assemble(inputs, probs, tags, toks, self.threshold if threshold is None else threshold,
                        policy or self.policy)
