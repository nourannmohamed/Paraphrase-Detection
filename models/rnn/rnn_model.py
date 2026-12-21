"""Shared-encoder RNN classifier for sentence-pair paraphrase detection."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class RNNClassifier(nn.Module):
    """Encode each sentence with shared weights, then classify symmetrically."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dimension: int = 128,
        hidden_dimension: int = 128,
        recurrent_layers: int = 1,
        bidirectional: bool = False,
        cross_attention: bool = False,
        dropout: float = 0.3,
        embedding_dropout: float = 0.0,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        if vocabulary_size < 2:
            raise ValueError("vocabulary_size must include at least PAD and UNK")
        if embedding_dimension < 1 or hidden_dimension < 1 or recurrent_layers < 1:
            raise ValueError("embedding, hidden, and layer dimensions must be positive")

        self.pad_id = pad_id
        self.embedding = nn.Embedding(
            vocabulary_size, embedding_dimension, padding_idx=pad_id
        )
        self.embedding_dropout = nn.Dropout(embedding_dropout)
        self.bidirectional = bidirectional
        self.cross_attention = cross_attention
        self.representation_dimension = hidden_dimension * (2 if bidirectional else 1)
        self.rnn = nn.RNN(
            input_size=embedding_dimension,
            hidden_size=hidden_dimension,
            num_layers=recurrent_layers,
            batch_first=True,
            nonlinearity="tanh",
            bidirectional=bidirectional,
            dropout=dropout if recurrent_layers > 1 else 0.0,
        )
        # Sum, absolute difference, and elementwise product are unchanged when
        # the two sentences are swapped, as a paraphrase decision should be.
        pair_dimension = self.representation_dimension * (2 if cross_attention else 1)
        if cross_attention:
            self.interaction_projection = nn.Sequential(
                nn.Linear(self.representation_dimension * 4, self.representation_dimension),
                nn.Tanh(),
                nn.Dropout(dropout),
            )
        self.classifier = nn.Sequential(
            nn.Linear(pair_dimension * 3, pair_dimension),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(pair_dimension, 2),
        )

    def encode_sequence(
        self, token_ids: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch, sequence_length)")
        lengths = torch.as_tensor(lengths, dtype=torch.long).detach().cpu().reshape(-1)
        if lengths.numel() != token_ids.size(0):
            raise ValueError("Each input sequence must have exactly one length")
        if torch.any(lengths < 1) or torch.any(lengths > token_ids.size(1)):
            raise ValueError("Sequence lengths must be between 1 and the padded width")

        embedded = self.embedding_dropout(self.embedding(token_ids))
        packed = pack_padded_sequence(
            embedded,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, hidden = self.rnn(packed)
        outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=token_ids.size(1),
        )
        return outputs, hidden, lengths

    def encode(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        _, hidden, _ = self.encode_sequence(token_ids, lengths)
        if self.bidirectional:
            return torch.cat((hidden[-2], hidden[-1]), dim=1)
        return hidden[-1]

    def _cross_attention_pair(
        self,
        outputs1: torch.Tensor,
        lengths1: torch.Tensor,
        outputs2: torch.Tensor,
        lengths2: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, width1, feature_size = outputs1.shape
        width2 = outputs2.size(1)
        positions1 = torch.arange(width1, device=outputs1.device).unsqueeze(0)
        positions2 = torch.arange(width2, device=outputs2.device).unsqueeze(0)
        mask1 = positions1 < lengths1.to(outputs1.device).unsqueeze(1)
        mask2 = positions2 < lengths2.to(outputs2.device).unsqueeze(1)

        similarity = torch.bmm(outputs1, outputs2.transpose(1, 2)) / math.sqrt(feature_size)
        similarity1 = similarity.masked_fill(~mask2.unsqueeze(1), -1e4)
        similarity2 = similarity.transpose(1, 2).masked_fill(~mask1.unsqueeze(1), -1e4)
        attended2 = torch.bmm(torch.softmax(similarity1, dim=-1), outputs2)
        attended1 = torch.bmm(torch.softmax(similarity2, dim=-1), outputs1)

        matched1 = self.interaction_projection(
            torch.cat(
                [outputs1, attended2, torch.abs(outputs1 - attended2), outputs1 * attended2],
                dim=-1,
            )
        )
        matched2 = self.interaction_projection(
            torch.cat(
                [outputs2, attended1, torch.abs(outputs2 - attended1), outputs2 * attended1],
                dim=-1,
            )
        )

        def pool(matched: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            expanded_mask = mask.unsqueeze(-1)
            mean = matched.masked_fill(~expanded_mask, 0.0).sum(dim=1)
            mean = mean / mask.sum(dim=1, keepdim=True).clamp_min(1).to(matched.dtype)
            max_values = matched.masked_fill(~expanded_mask, torch.finfo(matched.dtype).min)
            maximum = max_values.max(dim=1).values
            return torch.cat([mean, maximum], dim=1)

        pooled1 = pool(matched1, mask1)
        pooled2 = pool(matched2, mask2)
        return torch.cat(
            [pooled1 + pooled2, torch.abs(pooled1 - pooled2), pooled1 * pooled2],
            dim=1,
        )

    def forward(
        self,
        sentence1: torch.Tensor,
        length1: torch.Tensor,
        sentence2: torch.Tensor,
        length2: torch.Tensor,
    ) -> torch.Tensor:
        if self.cross_attention:
            outputs1, _, lengths1 = self.encode_sequence(sentence1, length1)
            outputs2, _, lengths2 = self.encode_sequence(sentence2, length2)
            pair_features = self._cross_attention_pair(
                outputs1, lengths1, outputs2, lengths2
            )
        else:
            representation1 = self.encode(sentence1, length1)
            representation2 = self.encode(sentence2, length2)
            pair_features = torch.cat(
                [
                    representation1 + representation2,
                    torch.abs(representation1 - representation2),
                    representation1 * representation2,
                ],
                dim=1,
            )
        return self.classifier(pair_features)
