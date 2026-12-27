# PAWS Paraphrase Detection: LSTM Project History

This document records the LSTM part of the project from start to finish: the data it uses, the model architecture, its training and its results. It is written as source material for the final project report.

## Results at a glance

| Test accuracy | Test precision | Test recall | Test F1 | Test loss | Validation accuracy |
|---|---|---|---|---|---|
| **83.50%** | **77.88%** | **87.45%** | **82.39%** | 0.4329 | 84.06% (epoch 3) |

The model is a **Siamese bidirectional LSTM with ESIM-style cross-attention**, using **frozen 300-dimensional GloVe vectors** and early stopping.

## 1. Task

The goal is to decide whether two sentences are **paraphrases** of each other (label `1`) or not (label `0`).

The LSTM is one of several models in the project, alongside the HMM, vanilla RNN, GRU and BERT. All use PAWS `labeled_final`.

## 2. Dataset and evaluation protocol

### 2.1 PAWS-Wiki Labeled (Final)

We use **PAWS** (Paraphrase Adversaries from Word Scrambling), released by Google Research in 2019, from Hugging Face (`google-research-datasets/paws`, configuration `labeled_final`). Its sentence pairs share almost all their words, so a model has to pay attention to **word order and structure**. For example, swapping "England" and "Scotland" in a sentence about travelling "to England through Scotland" changes the meaning, although every word is still there.

### 2.2 Splits

The LSTM uses the cleaned version of the official splits.

| Split | Raw pairs | After cleaning | Removed | Paraphrases (label 1) |
|---|---|---|---|---|
| Train | 49,401 | 49,349 | 52 | 44.2% |
| Validation | 8,000 | 7,994 | 6 | 44.2% |
| Test | 8,000 | 7,982 | 18 | 44.1% |

Always answering "not a paraphrase" would score **55.86%** accuracy on the test split (4,459 of 7,982). This is the floor any model has to beat.

### 2.3 Evaluation protocol

- The model is trained on the **training split only**.
- The epoch with the highest **validation** accuracy is saved, and that model is evaluated on the test split.
- Test metrics: **accuracy**, and **precision, recall and F1** for the paraphrase class.

## 3. Preprocessing pipeline

The LSTM reads the same tokenized files as the GRU, produced by the scripts in [`preprocessing/`](../preprocessing/).

| Stage | Script | What it does |
|---|---|---|
| 1. Raw | `download_dataset.py` | Downloads PAWS and saves each split as CSV. |
| 2. Cleaned | `clean_dataset.py` | Drops missing, empty and duplicate pairs, collapses extra spaces, checks labels. |
| 3. Tokenized | `tokenize_dataset.py` | Splits text into words and punctuation, builds the vocabulary, converts tokens to ids, pads or truncates. |

- **Vocabulary:** **34,004 entries** built from the training split only, including `PAD = 0` and `UNK = 1`.
- **Sequence length:** **31 tokens**, the 95th percentile of training sentence lengths.

## 4. Background: how an LSTM works

An **LSTM (Long Short-Term Memory)** network is a recurrent neural network. It reads a sentence one token at a time and carries two vectors forward: a **hidden state** `h` and a **cell state** `c`, which acts as long-term memory. Three learned **gates**, with values between 0 and 1, control what the cell state forgets, stores and shows.

At each step *t*, with input word vector **xₜ** and previous hidden state **hₜ₋₁**:

| Step | Formula | Role |
|---|---|---|
| Forget gate | fₜ = σ(W_f·xₜ + U_f·hₜ₋₁ + b_f) | How much of the old cell state to keep |
| Input gate | iₜ = σ(W_i·xₜ + U_i·hₜ₋₁ + b_i) | How much new information to store |
| Candidate | c̃ₜ = tanh(W_c·xₜ + U_c·hₜ₋₁ + b_c) | Proposed new information |
| Cell state | cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ c̃ₜ | Updated long-term memory |
| Output gate | oₜ = σ(W_o·xₜ + U_o·hₜ₋₁ + b_o) | How much of the memory to expose |
| Hidden state | hₜ = oₜ ⊙ tanh(cₜ) | Output at this step |

σ is the sigmoid function and ⊙ is element-wise multiplication. Because the cell state is updated by addition, the training signal survives over more steps than in a plain RNN. Compared with a GRU, an LSTM has one more gate and a separate cell state.

A **bidirectional LSTM (BiLSTM)** runs one LSTM left to right and another right to left, then joins their outputs, so each word's representation reflects the words on both sides.

## 5. Implementation overview

| Item | Choice |
|---|---|
| Framework | PyTorch |
| Model code | [`models/lstm/model.py`](../models/lstm/model.py) (class `LSTMParaphraseModel`) |
| Embedding loader | [`models/lstm/embeddings.py`](../models/lstm/embeddings.py) |
| Training code | [`models/lstm/train.py`](../models/lstm/train.py) |
| Test-only script | [`models/lstm/test.py`](../models/lstm/test.py) |
| Results file | [`models/lstm/lstm_results.csv`](../models/lstm/lstm_results.csv) |
| Saved model | `models/lstm/lstm_model.pt` (stored in git commit `395faba`; no longer tracked) |

| Setting | Value |
|---|---|
| Embeddings | GloVe 6B, 300 dimensions, **frozen** |
| LSTM hidden size | 128 per direction |
| Dropout | 0.3, in the classifier only |
| Loss | `BCEWithLogitsLoss` |
| Optimizer | Adam, learning rate 0.001, no weight decay |
| Gradient clipping | Maximum norm 1.0 |
| Batch size | 64 |
| Maximum epochs | 10, early stopping with patience 2 |
| Model selection | Best validation accuracy |
| Random seed | 42 |

## 6. Model: BiLSTM with ESIM-style cross-attention

The design is based on **ESIM** (Enhanced Sequential Inference Model, Chen et al., 2017), which compares the two sentences **word by word** before summarising them, and uses pretrained GloVe word vectors.

### 6.1 Architecture

```
            Sentence A ids                         Sentence B ids
                  │                                       │
        GloVe embedding (300)                   GloVe embedding (300)
                  │                                       │
       Shared BiLSTM encoder ──── same weights ─── Shared BiLSTM encoder
                  │  a: one 256-d vector per word         │  b: one 256-d vector per word
                  └──────────────┐         ┌──────────────┘
                                 ▼         ▼
                       Cross-attention (both directions)
                   ã = for each word of A, matching words of B
                   b̃ = for each word of B, matching words of A
                                 │
             Compare [a, ã, |a−ã|, a*ã]   and   [b, b̃, |b−b̃|, b*b̃]
                                 │
                 Projection: Linear(1024 → 128) + ReLU
                                 │
                 Shared BiLSTM composer (second BiLSTM)
                                 │
             Masked average + max pooling for each sentence
                                 │
          [avgA, maxA, avgB, maxB] (1024) ─► Linear(1024 → 128) ─► ReLU
                                 ─► Dropout(0.3) ─► Linear(128 → 1) ─► logit
```

### 6.2 Step by step

1. **Embedding.** Each token id becomes a 300-dimensional GloVe vector. GloVe 6B is lowercase, so words are matched case-insensitively. It covers **30,214 of 34,004** vocabulary entries (88.9%). Words it lacks get the average GloVe vector, and `PAD` stays zero.
2. **Encoding.** The shared BiLSTM returns an output for every word.
3. **Cross-attention.** A similarity score is computed between every word of A and every word of B. A softmax turns the scores into weights, giving each word a weighted mix of the words it matches in the other sentence.
4. **Comparison.** `[x, x̃, |x − x̃|, x * x̃]` describes how each word relates to its match, and a linear layer reduces it to 128 numbers.
5. **Composition.** A second shared BiLSTM reads the comparisons in word order.
6. **Pooling and classification.** Masked average and max pooling give 1,024 features, and a small classifier outputs one logit. A pair is a paraphrase when sigmoid(logit) ≥ 0.5.

Padding is ignored throughout: the BiLSTMs use packed sequences, and padding is masked out of attention and pooling.

**Parameters:** 11,168,241 in total. 10,201,200 are frozen GloVe values and only **967,041 are trained**.

| Part | Trained parameters |
|---|---|
| BiLSTM encoder | 440,320 |
| Projection | 131,200 |
| BiLSTM composer | 264,192 |
| Classifier | 131,329 |

## 7. Results (seed 42)

| Epoch | Train loss | Val loss | Val accuracy | Val F1 |
|---|---|---|---|---|
| 1 | 0.5547 | 0.5008 | 0.7815 | 0.7248 |
| 2 | 0.3065 | 0.4337 | 0.8349 | 0.8143 |
| **3** | 0.1891 | **0.4316** | **0.8406** | 0.8287 |
| 4 | 0.1297 | 0.4895 | 0.8360 | 0.8240 |
| 5 | 0.0947 | 0.5781 | 0.8394 | **0.8315** |
| | | | *Early stopping: no improvement since epoch 3* | |

**Final test result (epoch 3 model): accuracy 0.8350, precision 0.7788, recall 0.8745, F1 0.8239, loss 0.4329.**

### Test confusion matrix

| | Predicted: not paraphrase | Predicted: paraphrase |
|---|---|---|
| **Actual: not paraphrase** | 3,584 | 875 |
| **Actual: paraphrase** | 442 | 3,081 |

The model finds most paraphrases (recall 87%). Its errors lean towards **false positives**: 875 non-paraphrases accepted, against 442 paraphrases missed.

The confusion matrix, precision and recall were computed by re-running the saved checkpoint from commit `395faba`. The same run reproduced the recorded accuracy, F1 and loss.

## 8. Overfitting

The model overfits after epoch 3: training loss keeps falling (to 0.0947) while validation loss rises (from 0.4316 to 0.5781). Validation accuracy stays roughly flat at about 84%.

**How we handle it:** frozen embeddings, dropout, early stopping and model selection on validation accuracy. The saved epoch-3 model generalises well: test accuracy (83.50%) is close to validation accuracy (84.06%).

## 9. Comparison with the GRU

| Model | Test accuracy | Test F1 | Embeddings | Gradient clipping |
|---|---|---|---|---|
| GRU + cross-attention | 81.61% | 80.05% | learned, 128-d | none |
| **LSTM + cross-attention** | **83.50%** | **82.39%** | GloVe, 300-d, frozen | 1.0 |

The two models share the data, splits and overall ESIM design, but **this is not a controlled LSTM-versus-GRU comparison**. They differ in word embeddings and gradient clipping, so the 1.9-point gap cannot be credited to the LSTM cell. See [`gru_project_history.md`](gru_project_history.md).

## 10. How to reproduce

Run these from the project root.

```powershell
pip install -r requirements.txt
```

```powershell
python preprocessing/download_dataset.py
python preprocessing/clean_dataset.py
python preprocessing/tokenize_dataset.py
```

Download the GloVe vectors (a large download; the extracted file is about 1 GB):

```powershell
powershell -ExecutionPolicy Bypass -File models/lstm/download_glove.ps1
```

Train and evaluate:

```powershell
python models/lstm/train.py
```

To evaluate the saved model without retraining, first restore it from git:

```powershell
git restore --source=395faba -- models/lstm/lstm_model.pt
python models/lstm/test.py
```

The model code is in commit `68d6ae8`, and the results and saved model are in commit `395faba`.

## 11. Limitations

- **One run.** The results come from a single seed.
- **No ablation.** The separate effects of cross-attention and GloVe were not measured.
- **Fixed length of 31 tokens**, so the ends of longer sentences are cut off.

## 12. Possible future work

- **Ablation study:** cross-attention without GloVe, and GloVe without cross-attention.
- **Fair comparison with the GRU:** train both with the same embeddings and clipping.
- **Fine-tuning GloVe** (`FREEZE_EMBEDDINGS = False`) with a small learning rate.
- **More training data** from PAWS `labeled_swap`, added to the training split only.
- **Multiple seeds**, to report mean ± standard deviation.

## 13. Main takeaways

1. **PAWS needs word-level comparison.** Cross-attention matches each word with its counterpart in the other sentence.
2. **Training stopped at the right point.** Early stopping kept the epoch-3 model, whose test accuracy is close to its validation accuracy.
3. **Result:** BiLSTM with ESIM cross-attention, frozen GloVe and early stopping reaches **83.50% test accuracy and 82.39% F1** on PAWS.
