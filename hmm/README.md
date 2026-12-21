# PAWS Pair-Attention HMM

This folder contains the HMM-only paraphrase detector, including the v7 attention-event model and the preceding v6 pair-alignment model.

## v7 validation and test results

The model was trained on all 49,401 examples in the official PAWS `labeled_final` training split. Its event vocabulary was fitted on training text only. The classification threshold was selected on validation and then kept fixed for test evaluation.

| Split | Accuracy | Macro-F1 | Not paraphrase F1 | Paraphrase F1 |
|---|---:|---:|---:|---:|
| Validation | 0.8151 | 0.8118 | 0.8368 | 0.7867 |
| Test | 0.8118 | 0.8076 | 0.8359 | 0.7792 |

The test confusion matrix, with gold labels as rows and predictions as columns, is:

```text
[[3836, 628],
 [ 878, 2658]]
```

Label `0` means **Not Paraphrase**; label `1` means **Paraphrase**. The threshold was `0.18644324586696825`, selected on validation. It was not tuned on test. The PAWS test split was evaluated with the preceding v6 HMM earlier in this project, so this v7 score is not a fresh untouched benchmark across the whole development process.

## What the attention adds

The v7 encoder computes bidirectional soft attention from the existing token-similarity matrix. It adds categorical observations for match strength, attention entropy, mutual best matches, POS-consistent attention mass, expected position shift, and pair-level summaries. The attention weights are deterministic; the HMM remains the final classifier.

The model uses two five-state categorical HMMs, followed by three discriminative fine-tuning epochs. The positive-class HMM converged after 89 Baum-Welch iterations. The negative-class HMM reached its 100-iteration limit without meeting the configured tolerance.

## Files

- `paraphrase_hmm/`: HMM classifier, pair-attention encoder, alignment, preprocessing, and evaluation code.
- `scripts/train_pair_attention_hmm.py`: trains v7 on PAWS train and selects its threshold on validation. It does not load test.
- `scripts/evaluate_pair_attention_test.py`: evaluates v7 once on test with the saved validation threshold.
- `models/v7_pair_attention_hmm_candidate.pkl`: v7 attention-HMM checkpoint.
- `models/v6_pair_alignment_hmm_candidate.pkl`: v6 comparison checkpoint.
- `results/v7_pair_attention_validation.json` and `results/v7_pair_attention_test.json`: detailed reports.
- `results/v6_pair_alignment_validation.json` and `results/v6_pair_alignment_test.json`: previous v6 reports.
- `requirements.txt`: HMM dependencies.

## Reproduce

Run these commands from this folder:

```powershell
py -m pip install -r requirements.txt
py -m spacy download en_core_web_md
py -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
py scripts/train_pair_attention_hmm.py
py scripts/evaluate_pair_attention_test.py
```

Training uses official PAWS train and validation only. The test command uses the validation-selected threshold without retuning it.
