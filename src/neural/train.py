"""Training loops with dropout, gradient clipping, early stopping and validation checkpointing."""

from __future__ import annotations

import copy
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn

from src.evaluation.metrics import action_metrics

from .data import (IGNORE, LABELS, batches, collate_announcements, collate_sentences, spans_from_bio)
from .models import BiLSTMClassifier, BiLSTMTagger


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str) -> torch.device:
    if name == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
    return torch.device('cpu')


@torch.no_grad()
def classifier_probabilities(model, examples, device, batch_size=128) -> list[float]:
    model.eval()
    probs = []
    for batch in batches(examples, batch_size, shuffle=False):
        ids, lengths, _ = collate_sentences(batch)
        probs.extend(torch.sigmoid(model(ids.to(device), lengths)).cpu().tolist())
    return probs


@torch.no_grad()
def tagger_labels(model, examples, device, batch_size=32) -> list[list[str]]:
    model.eval()
    out = []
    for batch in batches(examples, batch_size, shuffle=False):
        ids, lengths, _ = collate_announcements(batch)
        pred = model(ids.to(device), lengths).argmax(-1).cpu()
        for row, n in zip(pred, lengths.tolist()):
            out.append([LABELS[i] for i in row[:n].tolist()])
    return out


def span_f1(gold_records: list[dict], examples: list[dict], predicted: list[list[str]]) -> dict:
    """Strict span P/R/F1 (announcement, type, start, end) used only for checkpoint selection."""
    gold, pred = set(), set()
    by_id = {r['announcement_id']: r for r in gold_records}
    for ex, labels in zip(examples, predicted, strict=True):
        aid = ex['announcement_id']
        row = by_id[aid]
        gold.update((aid, e['type'], e['start'], e['end']) for e in row['entities'])
        toks = ex['tokens']
        pred.update((aid, e['type'], e['start'], e['end'])
                    for e in spans_from_bio(toks, labels[:len(toks)], row['text']))
    tp = len(gold & pred)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return {'precision': p, 'recall': r, 'f1': 2 * tp / (len(gold) + len(pred)) if gold or pred else 0.0}


def _fit(model, train_examples, collate, loss_fn, validate, cfg, device, seed, log):
    """Generic loop: returns best state, best epoch, history. `validate(model)` -> (score, extra dict)."""
    tr = cfg['training']
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.Adam(params, lr=tr['learning_rate'], weight_decay=tr['weight_decay'])
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, bad, history = -1.0, None, 0, 0, []
    for epoch in range(1, tr['max_epochs'] + 1):
        started = perf_counter()
        model.train()
        total, n = 0.0, 0
        for batch in batches(train_examples, tr['batch_size'], shuffle=True, generator=gen):
            ids, lengths, labels = collate(batch)
            optim.zero_grad()
            loss = loss_fn(model(ids.to(device), lengths), labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(params, tr['grad_clip'])
            optim.step()
            total += loss.item() * len(batch)
            n += len(batch)
        val_loss, score, extra = validate(model)
        history.append({'epoch': epoch, 'train_loss': total / n, 'validation_loss': val_loss,
                        'validation_score': score, **extra, 'seconds': perf_counter() - started})
        log(f"  epoch {epoch:2d} train_loss={total / n:.4f} val_loss={val_loss:.4f} score={score:.4f}")
        if score > best:
            best, best_state, best_epoch, bad = score, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= tr['patience']:
                break
    model.load_state_dict(best_state)
    return model, best_epoch, best, history


def train_classifier(train_ex, val_ex, embeddings, hp, cfg, device, seed, log=print):
    seed_everything(seed)
    model = BiLSTMClassifier(torch.tensor(embeddings), hp['hidden_dim'], hp['dropout'],
                             hp['freeze_embeddings']).to(device)
    labels = [e['label'] for e in train_ex]
    pos = sum(labels)
    pos_weight = torch.tensor((len(labels) - pos) / pos, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    val_labels = [int(e['label']) for e in val_ex]

    @torch.no_grad()
    def validate(m):
        m.eval()
        losses = []
        for batch in batches(val_ex, 128, shuffle=False):
            ids, lengths, y = collate_sentences(batch)
            losses.append(loss_fn(m(ids.to(device), lengths), y.to(device)).item() * len(batch))
        probs = classifier_probabilities(m, val_ex, device)
        scores = action_metrics(val_labels, [int(p >= 0.5) for p in probs])
        return sum(losses) / len(val_ex), scores['f1'], {'validation_f1_at_0.5': scores['f1']}

    model, epoch, score, history = _fit(model, train_ex, collate_sentences, loss_fn, validate, cfg, device, seed, log)
    return model, epoch, score, history, float(pos_weight)


def train_tagger(train_ex, val_ex, val_records, embeddings, hp, cfg, device, seed, log=print):
    seed_everything(seed)
    model = BiLSTMTagger(torch.tensor(embeddings), len(LABELS), hp['hidden_dim'], hp['dropout'],
                         hp['freeze_embeddings']).to(device)
    ce = nn.CrossEntropyLoss(ignore_index=IGNORE)

    def loss_fn(logits, labels):
        return ce(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))

    @torch.no_grad()
    def validate(m):
        m.eval()
        losses = []
        for batch in batches(val_ex, 32, shuffle=False):
            ids, lengths, y = collate_announcements(batch)
            losses.append(loss_fn(m(ids.to(device), lengths), y.to(device)).item() * len(batch))
        scores = span_f1(val_records, val_ex, tagger_labels(m, val_ex, device))
        return sum(losses) / len(val_ex), scores['f1'], {'validation_span_precision': scores['precision'],
                                                         'validation_span_recall': scores['recall']}

    tagger_cfg = {**cfg, 'training': {**cfg['training'],
                                      'max_epochs': cfg.get('tagger', {}).get('max_epochs', cfg['training']['max_epochs'])}}
    return _fit(model, train_ex, collate_announcements, loss_fn, validate, tagger_cfg, device, seed, log)
