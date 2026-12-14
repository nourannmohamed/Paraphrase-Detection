"""Load GloVe vectors into an embedding matrix that follows our vocabulary order."""
import numpy as np
import torch


def load_glove_matrix(vocabulary, glove_path, dimension=300, pad_id=0):
    """Return a (vocab_size, dimension) tensor.

    GloVe 6B is lowercase, so words are matched case-insensitively.
    Words not found in GloVe get the average GloVe vector; PAD stays all zeros.
    """
    lower_to_ids = {}
    for word, index in vocabulary.items():
        lower_to_ids.setdefault(word.lower(), []).append(index)

    matrix = np.zeros((len(vocabulary), dimension), dtype=np.float32)
    found = np.zeros(len(vocabulary), dtype=bool)
    with open(glove_path, encoding="utf-8") as file:
        for line in file:
            word, *values = line.rstrip().split(" ")
            for index in lower_to_ids.get(word, []):
                matrix[index] = np.asarray(values, dtype=np.float32)
                found[index] = True

    matrix[~found] = matrix[found].mean(axis=0)
    matrix[pad_id] = 0.0
    print(f"GloVe covers {found.sum()} of {len(vocabulary)} vocabulary words")
    return torch.from_numpy(matrix)
