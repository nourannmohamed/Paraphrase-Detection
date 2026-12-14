"""Siamese BiLSTM with ESIM-style cross-attention for paraphrase detection.

Pipeline for a sentence pair (a, b):
    1. GloVe embedding + shared BiLSTM encoder -> one vector per word
    2. Cross-attention                         -> for every word, a summary of the matching words in the other sentence
    3. Comparison [x, x~, |x - x~|, x * x~]    -> how each word relates to its match
    4. Second BiLSTM (composition)             -> reads the comparisons in order
    5. Masked average + max pooling            -> one vector per sentence
    6. Classifier                              -> logit for "paraphrase" (1) vs "not paraphrase" (0)
"""

import torch
import torch.nn as nn


class LSTMParaphraseModel(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=128, dropout=0.3, pad_id=0,
                 freeze_embeddings=True):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding.from_pretrained(
            embedding_matrix, freeze=freeze_embeddings, padding_idx=pad_id
        )
        embedding_dim = embedding_matrix.size(1)

        self.encoder = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.projection = nn.Sequential(nn.Linear(8 * hidden_dim, hidden_dim), nn.ReLU())
        self.composer = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(8 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def run_lstm(self, lstm, inputs, mask):
        """Run a BiLSTM and return the output for every word (padding comes back as zeros)."""
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            inputs, lengths, batch_first=True, enforce_sorted=False
        )
        outputs, _ = lstm(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            outputs, batch_first=True, total_length=inputs.size(1)
        )
        return outputs

    def cross_attention(self, a, b, mask_a, mask_b):
        """Each word in a gets a weighted mix of the words in b, and vice versa."""
        scores = torch.bmm(a, b.transpose(1, 2))
        scores_a = scores.masked_fill(~mask_b.unsqueeze(1), -1e9)
        a_aligned = torch.bmm(torch.softmax(scores_a, dim=2), b)
        scores_b = scores.transpose(1, 2).masked_fill(~mask_a.unsqueeze(1), -1e9)
        b_aligned = torch.bmm(torch.softmax(scores_b, dim=2), a)
        return a_aligned, b_aligned

    def compare(self, x, x_aligned):
        features = torch.cat([x, x_aligned, torch.abs(x - x_aligned), x * x_aligned], dim=2)
        return self.projection(features)

    def pool(self, x, mask):
        """Masked average and max over the words of a sentence."""
        mask_float = mask.unsqueeze(2).float()
        average = (x * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1)
        maximum = x.masked_fill(~mask.unsqueeze(2), -1e9).max(dim=1).values
        return torch.cat([average, maximum], dim=1)

    def forward(self, sentence1_ids, sentence2_ids):
        mask_a = sentence1_ids != self.pad_id
        mask_b = sentence2_ids != self.pad_id

        a = self.run_lstm(self.encoder, self.embedding(sentence1_ids), mask_a)
        b = self.run_lstm(self.encoder, self.embedding(sentence2_ids), mask_b)

        a_aligned, b_aligned = self.cross_attention(a, b, mask_a, mask_b)

        composed_a = self.run_lstm(self.composer, self.compare(a, a_aligned), mask_a)
        composed_b = self.run_lstm(self.composer, self.compare(b, b_aligned), mask_b)

        features = torch.cat([self.pool(composed_a, mask_a), self.pool(composed_b, mask_b)], dim=1)
        return self.classifier(features).squeeze(1)
