"""Siamese Bidirectional GRU with ESIM-style cross-attention for paraphrase detection.

Pipeline for a sentence pair (a, b):
    1. Embedding + shared BiGRU encoder   -> one vector per word
    2. Cross-attention                    -> for every word, a summary of the matching words in the other sentence
    3. Comparison [x, x~, |x - x~|, x * x~] -> how each word relates to its match
    4. Second BiGRU (composition)         -> reads the comparisons in order
    5. Masked average + max pooling       -> one vector per sentence
    6. Classifier                         -> logit for "paraphrase" (1) vs "not paraphrase" (0)
"""

import torch
import torch.nn as nn


class GRUParaphraseModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128, dropout=0.3, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)

        # Step 1: shared BiGRU encoder (same weights for both sentences).
        # Each word gets a vector of size 2 * hidden_dim (forward + backward).
        self.encoder = nn.GRU(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)

        # Step 3 produces 4 vectors of size 2 * hidden_dim per word = 8 * hidden_dim.
        # A small projection shrinks this back to hidden_dim before the second GRU.
        self.projection = nn.Sequential(nn.Linear(8 * hidden_dim, hidden_dim), nn.ReLU())

        # Step 4: second BiGRU that reads the comparison features.
        self.composer = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)

        # Step 6: each sentence gives [average, max] = 2 * (2 * hidden_dim) = 4 * hidden_dim.
        # Both sentences together give 8 * hidden_dim.
        self.classifier = nn.Sequential(
            nn.Linear(8 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def run_gru(self, gru, inputs, mask):
        """Run a BiGRU and return the output for EVERY word: (batch, seq_len, 2 * hidden_dim).

        Packing makes the GRU skip padding, so padding never changes the real words' outputs.
        Padding positions come back as zeros.
        """
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            inputs, lengths, batch_first=True, enforce_sorted=False
        )
        outputs, _ = gru(packed)
        # total_length keeps the original sequence length so outputs line up with the mask.
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            outputs, batch_first=True, total_length=inputs.size(1)
        )
        return outputs

    def cross_attention(self, a, b, mask_a, mask_b):
        """Let each sentence look at the other one.

        a: (batch, len_a, dim), b: (batch, len_b, dim)
        Returns:
            a_aligned: for each word in a, a weighted mix of the words in b that match it
            b_aligned: for each word in b, a weighted mix of the words in a that match it
        """
        # Similarity of every word in a with every word in b: (batch, len_a, len_b)
        scores = torch.bmm(a, b.transpose(1, 2))

        # a attends over b: hide b's padding so it gets ~0 attention weight.
        scores_a = scores.masked_fill(~mask_b.unsqueeze(1), -1e9)
        a_aligned = torch.bmm(torch.softmax(scores_a, dim=2), b)

        # b attends over a: same scores, transposed, and hide a's padding.
        scores_b = scores.transpose(1, 2).masked_fill(~mask_a.unsqueeze(1), -1e9)
        b_aligned = torch.bmm(torch.softmax(scores_b, dim=2), a)

        return a_aligned, b_aligned

    def compare(self, x, x_aligned):
        """Compare each word with its aligned match: [x, x~, |x - x~|, x * x~]."""
        features = torch.cat([x, x_aligned, torch.abs(x - x_aligned), x * x_aligned], dim=2)
        return self.projection(features)

    def pool(self, x, mask):
        """Masked average and max over the words of a sentence (padding is ignored)."""
        mask_float = mask.unsqueeze(2).float()  # (batch, seq_len, 1)
        average = (x * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1)
        maximum = x.masked_fill(~mask.unsqueeze(2), -1e9).max(dim=1).values
        return torch.cat([average, maximum], dim=1)

    def forward(self, sentence1_ids, sentence2_ids):
        # Attention masks: True for real words, False for padding.
        mask_a = sentence1_ids != self.pad_id
        mask_b = sentence2_ids != self.pad_id

        # Step 1: encode both sentences with the shared BiGRU, keeping every word's output.
        a = self.run_gru(self.encoder, self.embedding(sentence1_ids), mask_a)
        b = self.run_gru(self.encoder, self.embedding(sentence2_ids), mask_b)

        # Step 2: cross-attention between the two sentences.
        a_aligned, b_aligned = self.cross_attention(a, b, mask_a, mask_b)

        # Step 3: compare each word with what it matched in the other sentence.
        compared_a = self.compare(a, a_aligned)
        compared_b = self.compare(b, b_aligned)

        # Step 4: second BiGRU reads the comparisons (shared weights again).
        composed_a = self.run_gru(self.composer, compared_a, mask_a)
        composed_b = self.run_gru(self.composer, compared_b, mask_b)

        # Step 5: masked average + max pooling -> one vector per sentence.
        features = torch.cat([self.pool(composed_a, mask_a), self.pool(composed_b, mask_b)], dim=1)

        # Step 6: classify. Returns raw logits (BCEWithLogitsLoss applies the sigmoid).
        return self.classifier(features).squeeze(1)
