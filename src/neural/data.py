"""Neural preprocessing: token/label tensors, collation, and offset-preserving BIO decoding.

Two views of an announcement are produced with the shared tokenizer (`src.data.records.tokenize`):

* sentence view: one sequence per supplied sentence (action classifier);
* announcement view: one sequence over the whole announcement with each token's sentence id (BIO tagger).

No truncation is applied. The longest authentic announcement has 527 tokens, which a BiLSTM processes
without difficulty, so no TASK/DEADLINE token is ever cut off.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from src.data.records import tokenize

from .vocab import Vocabulary, norm_token

LABELS = ['O', 'B-TASK', 'I-TASK', 'B-DEADLINE', 'I-DEADLINE']
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
IGNORE = -100


@dataclass
class Token:
    text: str
    start: int
    end: int
    sentence_id: int


def sentence_tokens(text: str, sentence: dict) -> list[Token]:
    s = sentence['start']
    return [Token(tok, a + s, b + s, sentence['sentence_id'])
            for tok, a, b in tokenize(text[s:sentence['end']])]


def announcement_tokens(row: dict) -> list[Token]:
    """Tokens of every supplied sentence in text order (text between sentences is not modelled)."""
    out = []
    for sentence in sorted(row['sentences'], key=lambda s: s['start']):
        out.extend(sentence_tokens(row['text'], sentence))
    return out


def bio_from_spans(tokens: list[Token], entities: list[dict]) -> list[str]:
    """Derive BIO labels from character spans (same rule as `src.data.records.bio_labels`)."""
    labels = []
    for tok in tokens:
        label = 'O'
        for e in entities:
            if e['start'] <= tok.start and tok.end <= e['end']:
                label = ('B-' if tok.start == e['start'] else 'I-') + e['type']
                break
        labels.append(label)
    return labels


def repair_bio(labels: list[str]) -> list[str]:
    """Deterministic repair: an I-X that does not continue an X span becomes B-X."""
    fixed, prev = [], 'O'
    for label in labels:
        if label.startswith('I-') and prev[2:] != label[2:]:
            label = 'B-' + label[2:]
        fixed.append(label)
        prev = label
    return fixed


def spans_from_bio(tokens: list[Token], labels: list[str], text: str) -> list[dict]:
    """Decode (repaired) BIO labels into contract entities with original character offsets.

    A span never crosses a supplied sentence boundary: a sentence change closes the open span.
    """
    labels = repair_bio(labels)
    spans, current = [], None
    for tok, label in zip(tokens, labels, strict=True):
        continues = (current is not None and label == 'I-' + current['type']
                     and tok.sentence_id == current['sentence_id'])
        if continues:
            current['end'] = tok.end
            continue
        if current is not None:
            spans.append(current)
            current = None
        if label != 'O':
            current = {'type': label[2:], 'start': tok.start, 'end': tok.end, 'sentence_id': tok.sentence_id}
    if current is not None:
        spans.append(current)
    entities = []
    for i, span in enumerate(spans, 1):
        entities.append({'entity_id': f'p{i}', 'sentence_id': span['sentence_id'], 'type': span['type'],
                         'start': span['start'], 'end': span['end'], 'text': text[span['start']:span['end']]})
    return entities


def encode(tokens: list[Token], vocab: Vocabulary, lowercase: bool = True) -> list[int]:
    return vocab.encode([norm_token(t.text, lowercase) for t in tokens])


def sentence_examples(records: list[dict], vocab: Vocabulary, labelled: bool = True) -> list[dict]:
    out = []
    for row in records:
        for sentence in row['sentences']:
            toks = sentence_tokens(row['text'], sentence)
            out.append({'announcement_id': row['announcement_id'], 'sentence_id': sentence['sentence_id'],
                        'ids': encode(toks, vocab) or [vocab.pad_id],  # empty sentence -> one PAD step
                        'n_tokens': len(toks),
                        'label': float(sentence['actionable']) if labelled else 0.0})
    return out


def announcement_examples(records: list[dict], vocab: Vocabulary, labelled: bool = True) -> list[dict]:
    out = []
    for row in records:
        toks = announcement_tokens(row)
        labels = bio_from_spans(toks, row['entities']) if labelled else ['O'] * len(toks)
        out.append({'announcement_id': row['announcement_id'], 'tokens': toks,
                    'ids': encode(toks, vocab) or [vocab.pad_id],
                    'labels': [LABEL2ID[label] for label in labels] or [IGNORE]})
    return out


def collate_sentences(batch: list[dict]):
    ids = pad_sequence([torch.tensor(b['ids']) for b in batch], batch_first=True, padding_value=0)
    lengths = torch.tensor([len(b['ids']) for b in batch])
    labels = torch.tensor([b['label'] for b in batch])
    return ids, lengths, labels


def collate_announcements(batch: list[dict]):
    ids = pad_sequence([torch.tensor(b['ids']) for b in batch], batch_first=True, padding_value=0)
    lengths = torch.tensor([len(b['ids']) for b in batch])
    labels = pad_sequence([torch.tensor(b['labels']) for b in batch], batch_first=True, padding_value=IGNORE)
    return ids, lengths, labels


def batches(examples: list[dict], size: int, shuffle: bool, generator: torch.Generator | None = None):
    order = torch.randperm(len(examples), generator=generator).tolist() if shuffle else range(len(examples))
    order = list(order)
    for i in range(0, len(order), size):
        yield [examples[j] for j in order[i:i + size]]
