# RNN and HMM: Official PAWS Test Metrics

## Evaluation setup

- **Dataset:** official PAWS `labeled_final` test split (8,000 sentence pairs).
- **Gold labels:** `0` = Not Paraphrase; `1` = Paraphrase.
- **Class support:** 4,464 Not Paraphrase pairs and 3,536 Paraphrase pairs.
- **Thresholds:** selected using validation data, then held fixed for this test evaluation. The test split was not used for training, threshold selection, or model selection.
- **RNN:** bidirectional shared-encoder RNN with cross-attention, checkpoint `models/rnn/checkpoints/bidirectional64_cross_attention/best_model.pt`.
- **HMM:** pair-attention HMM, checkpoint `hmm/models/v7_pair_attention_hmm_candidate.pkl`.

## Aggregate metrics

| Metric | RNN | HMM |
|---|---:|---:|
| Accuracy | 0.7668 | **0.8118** |
| Macro precision | 0.7636 | **0.8113** |
| Macro recall | 0.7639 | **0.8055** |
| Macro F1 | 0.7637 | **0.8076** |
| Weighted precision | 0.7669 | **0.8116** |
| Weighted recall | 0.7668 | **0.8118** |
| Weighted F1 | 0.7668 | **0.8109** |
| Balanced accuracy | 0.7639 | **0.8055** |
| ROC-AUC | 0.8323 | **0.8818** |
| Matthews correlation coefficient (MCC) | 0.5274 | **0.6168** |
| Cohen's kappa | 0.5274 | **0.6155** |
| Error rate | 0.2333 | **0.1883** |

## Per-class metrics

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| RNN | Not Paraphrase (0) | 0.7923 | 0.7888 | 0.7905 | 4,464 |
| RNN | Paraphrase (1) | 0.7348 | 0.7390 | 0.7369 | 3,536 |
| HMM | Not Paraphrase (0) | 0.8137 | 0.8593 | 0.8359 | 4,464 |
| HMM | Paraphrase (1) | 0.8089 | 0.7517 | 0.7792 | 3,536 |

## Confusion matrices

Rows are gold labels `[0, 1]`; columns are predicted labels `[0, 1]`.

### RNN

```text
[[3521,  943],
 [ 923, 2613]]
```

### HMM

```text
[[3836,  628],
 [ 878, 2658]]
```

## Decision thresholds and recorded inference time

| Model | Threshold | Selection source | Reported test inference time |
|---|---:|---|---:|
| RNN | -1.23005116 | Validation macro-F1 | 4.44 s (0.000556 s/pair) |
| HMM | 0.18644325 | Validation macro-F1 | 2.99 s (0.000373 s/pair) |

Thresholds use different model score scales and are not directly comparable. Inference times are the values recorded by the separate evaluation runs, not a controlled speed benchmark.

## Summary

On this test split, the HMM is higher on accuracy, macro-F1, ROC-AUC, and F1 for both classes. Paraphrase F1 is 0.7792 for the HMM and 0.7369 for the RNN.

## Source reports

- RNN: `models/rnn/results/bidirectional64_cross_attention/test_metrics.json`
- HMM: `hmm/results/v7_pair_attention_test.json`
