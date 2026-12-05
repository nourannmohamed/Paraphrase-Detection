"""Siamese LSTM classifier for sentence-pair paraphrase detection."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class SiameseLSTM(nn.Module):
    def __init__(
        self,
        vocabulary_size,
        embedding_dimension=128,
        hidden_dimension=128,
        lstm_layers=1,
        dropout=0.2,
        pad_id=0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dimension, padding_idx=pad_id)
        lstm_dropout = dropout if lstm_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=embedding_dimension,
            hidden_size=hidden_dimension,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=False,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dimension * 4, hidden_dimension),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dimension, 2),
        )

    def encode(self, token_ids, lengths):
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.encoder(packed)
        return hidden[-1]

    def forward(self, sentence1, length1, sentence2, length2):
        representation1 = self.encode(sentence1, length1)
        representation2 = self.encode(sentence2, length2)
        features = torch.cat(
            [
                representation1,
                representation2,
                torch.abs(representation1 - representation2),
                representation1 * representation2,
            ],
            dim=1,
        )
        return self.classifier(features)
