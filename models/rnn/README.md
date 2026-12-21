# Vanilla RNN for PAWS

This model uses a shared-encoder vanilla tanh RNN for both sentences. It supports one or more recurrent layers and forward or bidirectional encoding. The current best uses one bidirectional layer with 64 hidden units per direction and 128-dimensional trainable embeddings.

## Cross-sentence attention

The attention option leaves the RNN cell unchanged. It computes token-to-token similarity between the two RNN output sequences, attends each token to the other sentence, and combines each token with its aligned context, absolute difference, and elementwise product. Masked mean and max pooling produce sentence-pair vectors. Their final combination is symmetric, so swapping the two sentences does not change the prediction.

## Data and selection

The model uses the complete official PAWS CSV splits: 49,401 train, 8,000 validation, and 8,000 test pairs. Vocabulary and the 95th-percentile sequence-length cutoff are fitted on train only. Each epoch's threshold and checkpoint are selected by validation macro-F1. Test data is opened only by the evaluation command.

Labels: `0` = Not Paraphrase; `1` = Paraphrase.

## Results

The selected configuration is the vanilla bidirectional RNN with cross-sentence attention, gradient clipping at norm 1.0, dropout 0.3, and AdamW weight decay 0.0001. Its best checkpoint is epoch 8, with **0.7831 validation accuracy / 0.7799 validation macro-F1**.

| Validation experiment | Best epoch | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| One-layer unidirectional RNN, 128 hidden | 4 | 0.6704 | 0.6639 |
| One-layer bidirectional RNN, 64 per direction | 8 | 0.6885 | 0.6864 |
| Two-layer unidirectional RNN, 128 hidden | 7 | 0.6691 | 0.6664 |
| BiRNN, clip norm 0.5 | 5 | 0.6904 | 0.6841 |
| BiRNN with cross-sentence attention | 8 | **0.7831** | **0.7799** |

On the official 8,000-pair test split, this attention model recorded **0.7668 accuracy / 0.7637 macro-F1**. Class F1 was 0.7905 for Not Paraphrase and 0.7369 for Paraphrase; the confusion matrix was `[[3521, 943], [923, 2613]]` (gold rows, predicted columns). Its decision threshold was selected on validation and fixed before test evaluation. The test split had been viewed in earlier RNN experiments, so treat this score as exploratory rather than a fresh independent benchmark.

The attention model's validation macro-F1 improved at epoch 8, the maximum requested epoch, while training loss continued to fall and validation loss rose. Further training may overfit; use validation macro-F1 and early stopping if extending the run. The tighter clipping experiment (0.5) clipped every batch in later epochs and did not improve validation macro-F1 over norm 1.0.

## Run

From the repository root, install dependencies from `models/rnn/requirements.txt`, then run:

```powershell
py -m models.rnn.train
py -m models.rnn.evaluate
```

The default trains the bidirectional vanilla RNN with cross-sentence attention. It writes the checkpoint to `models/rnn/checkpoints/bidirectional64_cross_attention/best_model.pt`, and logs and metrics to `models/rnn/results/bidirectional64_cross_attention/`. Progress appears in the terminal and `training.log`.

To reproduce the bidirectional RNN without attention:

```powershell
py -m models.rnn.train --run-name bidirectional_64 --hidden-dimension 64 --no-cross-attention
py -m models.rnn.evaluate --run-name bidirectional_64
```

The trainer defaults to seed 42, batch size 128, learning rate 0.001, up to 8 epochs, patience 3, and gradient clipping norm 1.0. Use `--no-bidirectional` for a forward-only encoder, `--recurrent-layers N` for a deeper vanilla RNN, and `--no-cross-attention` to disable the token matching layer. Each run stores a separate checkpoint and history. The train-only vocabulary is stored under `models/rnn/artifacts/`.
