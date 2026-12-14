# PAWS Pair-Alignment HMM

This folder contains the selected HMM-only PAWS system: pair-alignment source code, scripts to train and evaluate it, the saved best checkpoint, and the validation/test reports from the completed run. It is isolated so the Git commit can contain only `hmm/`.

## Best recorded result

The model was trained on the official PAWS `labeled_final` training split. The decision threshold was selected on validation data and then held fixed for the official test evaluation. The test split was not used for training, tuning, or model selection.

| Split | Accuracy | Macro-F1 | Not paraphrase F1 | Paraphrase F1 |
|---|---:|---:|---:|---:|
| Validation | 0.7691 | 0.7663 | 0.7920 | 0.7406 |
| Test | 0.7671 | 0.7634 | 0.7932 | 0.7335 |

Test confusion matrix, rows = gold and columns = predicted, labels ordered `[0, 1]`:

```text
[[3573, 891],
 [ 972, 2564]]
```

Label `0` means **Not Paraphrase**; label `1` means **Paraphrase**. The test threshold was `0.013637603907341145`, selected using validation macro-F1.

## Contents

- `paraphrase_hmm/`: HMM classifier, pair-alignment observation encoder, parsing, alignment, and evaluation code.
- `scripts/train_best.py`: retrains the selected five-state pair-alignment HMM on PAWS train, fine-tunes it for three discriminative epochs, and chooses its threshold on validation.
- `scripts/evaluate_test.py`: evaluates once on PAWS test using the saved validation threshold.
- `models/v6_pair_alignment_hmm_candidate.pkl`: trained checkpoint from the reported best run.
- `results/`: validation and test metric reports.
- `requirements.txt`: Python dependencies.

## Reproduce

Run commands from this folder:

```powershell
py -m pip install -r requirements.txt
py -m spacy download en_core_web_md
py -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
py scripts/train_best.py
py scripts/evaluate_test.py
```

Training downloads the official PAWS train and validation splits from Hugging Face. Test evaluation downloads the official test split only when the evaluation command is run. It does not retune the threshold. First-time runs need internet access and may take a while; progress is printed in the terminal and written to `logs/`.

The training code uses the pair-alignment HMM as the classifier. It does not train an SVM or logistic regression. The event vocabulary is fitted from training pairs only; model settings are five hidden states, 100 Baum-Welch iterations, seed 42, and three discriminative fine-tuning epochs.

The JSON reports preserve the metrics from the completed run. The scripts make the experiment reproducible; this handoff did not rerun training or claim newly reproduced results.
