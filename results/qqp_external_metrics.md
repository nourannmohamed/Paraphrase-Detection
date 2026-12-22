# QQP External Evaluation Metrics

The corresponding PAWS report is [rnn_hmm_official_test_metrics.md](rnn_hmm_official_test_metrics.md).

## Important: the official test split has no labels

The QQP test split contains **390,965** rows, and all its labels are `-1`. This was verified by loading `nyu-mll/glue`, config `qqp`, split `test`. Because there are no gold labels, accuracy, F1, confusion matrices, and the other supervised metrics cannot be computed on that split. The public [SetFit QQP dataset card](https://huggingface.co/datasets/SetFit/qqp) also states that its GLUE QQP test split is unlabeled.

To provide a scored cross-dataset evaluation, the existing PAWS-trained models were evaluated on QQP's public, labeled **validation split** instead. These results must be called QQP validation results, not official QQP test results.

## Evaluation setup

- **Source:** [`nyu-mll/glue`, QQP validation](https://huggingface.co/datasets/nyu-mll/glue/viewer/qqp/validation).
- **Rows evaluated:** 40,430.
- **Labels:** `0` = Not Duplicate; `1` = Duplicate.
- **Class support:** 25,545 Not Duplicate pairs; 14,885 Duplicate pairs.
- **Models:** the existing PAWS-trained bidirectional RNN with cross-attention and pair-attention HMM. Neither model was trained on QQP for this evaluation.
- **Thresholds:** the PAWS-validation thresholds were kept fixed: RNN `-1.23005116`; HMM `0.18644325`. No threshold was chosen or adjusted using QQP.
- This is a **zero-shot cross-dataset transfer** evaluation. It measures how the PAWS-trained models transfer to Quora question pairs, not how QQP-trained models perform.

## Aggregate metrics on labeled QQP validation

| Metric | RNN | HMM |
|---|---:|---:|
| Accuracy | **0.5983** | 0.4012 |
| Macro precision | **0.6009** | 0.4829 |
| Macro recall | **0.6084** | 0.4901 |
| Macro F1 | **0.5922** | 0.3740 |
| Weighted precision | **0.6362** | 0.5146 |
| Weighted recall | **0.5983** | 0.4012 |
| Weighted F1 | **0.6054** | 0.3397 |
| Balanced accuracy | **0.6084** | 0.4901 |
| ROC-AUC | **0.6382** | 0.4609 |
| Matthews correlation coefficient (MCC) | **0.2092** | -0.0260 |
| Cohen's kappa | **0.2007** | -0.0156 |
| Error rate | **0.4017** | 0.5988 |

## Per-class metrics

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| RNN | Not Duplicate (0) | 0.7347 | 0.5702 | 0.6421 | 25,545 |
| RNN | Duplicate (1) | 0.4671 | 0.6466 | 0.5424 | 14,885 |
| HMM | Not Duplicate (0) | 0.6031 | 0.1527 | 0.2437 | 25,545 |
| HMM | Duplicate (1) | 0.3627 | 0.8275 | 0.5044 | 14,885 |

## Confusion matrices

Rows are gold labels `[0, 1]`; columns are predicted labels `[0, 1]`.

### RNN

```text
[[14565, 10980],
 [ 5260,  9625]]
```

### HMM

```text
[[ 3901, 21644],
 [ 2567, 12318]]
```

## Recorded model-scoring time

| Model | Scoring time | Seconds per pair |
|---|---:|---:|
| RNN | 12.96 s | 0.000321 s |
| HMM | 15.87 s | 0.000392 s |

These are model-scoring times; HMM observation extraction is excluded. They are not a controlled end-to-end speed benchmark.

## Interpretation

The RNN is substantially stronger than the HMM on this labeled QQP validation evaluation, but both are well below their PAWS test results. The HMM's fixed PAWS threshold produces many false positive duplicate predictions, and its QQP ROC-AUC is below 0.5. This indicates poor cross-dataset transfer with the PAWS-trained HMM and its PAWS-selected threshold. These QQP results do not establish how either model would perform after training or calibration on QQP.

## Source and reproducibility notes

- Dataset loaded with Hugging Face Datasets: `load_dataset("nyu-mll/glue", "qqp", split="validation")` and `split="test"`.
- The official test split had 390,965 labels, all `-1`; metrics were therefore computed only on labeled validation rows.
- RNN checkpoint: `models/rnn/checkpoints/bidirectional64_cross_attention/best_model.pt`.
- HMM checkpoint: `hmm/models/v7_pair_attention_hmm_candidate.pkl`.
