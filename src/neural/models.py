"""BiLSTM sentence classifier and BiLSTM BIO token tagger."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class _Encoder(nn.Module):
    """Pretrained embedding -> dropout -> packed BiLSTM (padding never enters the recurrence)."""

    def __init__(self, embeddings: torch.Tensor, hidden_dim: int, dropout: float, freeze: bool):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=freeze, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embeddings.shape[1], hidden_dim, num_layers=1, batch_first=True, bidirectional=True)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.embedding(ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.shape[1])
        return out  # (batch, time, 2 * hidden)


class BiLSTMClassifier(nn.Module):
    """Sentence -> BiLSTM -> masked mean + max pooling -> dropout -> linear -> actionable logit."""

    def __init__(self, embeddings, hidden_dim=128, dropout=0.3, freeze_embeddings=True):
        super().__init__()
        self.encoder = _Encoder(embeddings, hidden_dim, dropout, freeze_embeddings)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden_dim, 1)

    def forward(self, ids, lengths):
        h = self.encoder(ids, lengths)
        mask = (torch.arange(ids.shape[1], device=ids.device)[None, :] < lengths.to(ids.device)[:, None])
        m = mask.unsqueeze(-1)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        maxed = h.masked_fill(~m, float('-inf')).max(1).values
        return self.out(self.dropout(torch.cat([mean, maxed], dim=-1))).squeeze(-1)


class BiLSTMTagger(nn.Module):
    """Announcement tokens -> BiLSTM -> dropout -> per-token linear layer over the 5 BIO labels."""

    def __init__(self, embeddings, n_labels=5, hidden_dim=128, dropout=0.3, freeze_embeddings=True):
        super().__init__()
        self.encoder = _Encoder(embeddings, hidden_dim, dropout, freeze_embeddings)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden_dim, n_labels)

    def forward(self, ids, lengths):
        return self.out(self.dropout(self.encoder(ids, lengths)))
