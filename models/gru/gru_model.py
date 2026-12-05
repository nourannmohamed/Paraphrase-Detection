"""Siamese GRU model for paraphrase detection."""

import torch
import torch.nn as nn


class GRUParaphraseModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128, dropout=0.3, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.pad_id = pad_id

        # Both directions are concatenated, so each sentence vector has size 2 * hidden_dim.
        # The classifier sees [s1, s2, |s1 - s2|, s1 * s2] -> 4 * (2 * hidden_dim).
        self.classifier = nn.Sequential(
            nn.Linear(8 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, ids):
        """Turn a batch of token ids into one vector per sentence."""
        lengths = (ids != self.pad_id).sum(dim=1).clamp(min=1).cpu()
        embedded = self.embedding(ids)

        # Packing makes the GRU skip the padding tokens.
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        _, hidden = self.gru(packed)  # hidden: (2, batch, hidden_dim)

        # Join the last forward and last backward hidden states.
        return torch.cat([hidden[0], hidden[1]], dim=1)

    def forward(self, sentence1_ids, sentence2_ids):
        # The same GRU (shared weights) encodes both sentences.
        s1 = self.encode(sentence1_ids)
        s2 = self.encode(sentence2_ids)
        features = torch.cat([s1, s2, torch.abs(s1 - s2), s1 * s2], dim=1)
        return self.classifier(features).squeeze(1)  # raw logits
