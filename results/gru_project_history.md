# PAWS Paraphrase Detection: GRU Project History

This document records the GRU part of the project from start to finish: the data it uses, the two architectures we built, every experiment we ran, and the final results. It is written as source material for the final project report.

## Best results at a glance

| Model | Test accuracy | Test F1 | Test loss | Best validation accuracy |
|---|---|---|---|---|
| V1: Siamese BiGRU (baseline) | 73.04% | 70.25% | 0.7867 | 74.34% (epoch 3) |
| **V2/V4: BiGRU + ESIM cross-attention (final)** | **81.61%** | **80.05%** | **0.5143** | **83.16% (epoch 3)** |
| Change | **+8.57 points** | **+9.80 points** | −0.2724 | +8.82 points |

The final model is a **Siamese bidirectional GRU with ESIM-style cross-attention**, trained with early stopping. Adding cross-attention was the single change that made the biggest difference.

## 1. Task

The goal is to decide whether two sentences are **paraphrases** of each other (label `1`) or not (label `0`). This helps teachers and researchers spot reworded answers, and is a building block for systems that need to recognise paraphrases.

The GRU is one of several models in the project, alongside the HMM, vanilla RNN, LSTM and BERT. All models use the same dataset, splits and preprocessing, so their results can be compared directly.

## 2. Dataset and evaluation protocol

### 2.1 PAWS-Wiki Labeled (Final)

We use **PAWS** (Paraphrase Adversaries from Word Scrambling), released by Google Research in 2019. The sentences come from Wikipedia, and every pair in the `labeled_final` version was checked by human annotators. It is downloaded from Hugging Face as `google-research-datasets/paws`, configuration `labeled_final`.

PAWS was built by **swapping words** and by **back-translation**, so the two sentences in a pair usually contain almost the same words. For example, this is the first pair in the training set:

| Sentence 1 | Sentence 2 | Label |
|---|---|---|
| In Paris, in October 1560, he secretly met the English ambassador, Nicolas Throckmorton, asking him for a passport to return to **England through Scotland**. | In October 1560, he secretly met with the English ambassador, Nicolas Throckmorton, in Paris, and asked him for a passport to return to **Scotland through England**. | 0 |

Swapping "England" and "Scotland" changes the meaning, so the pair is not a paraphrase. Models that mostly count shared words do poorly on PAWS. A model has to pay attention to **word order and structure**, which is why it suits recurrent models such as the GRU.

### 2.2 Splits

We use the official train, validation and test splits. The counts after cleaning are:

| Split | Raw pairs | After cleaning | Removed | Paraphrases (label 1) |
|---|---|---|---|---|
| Train | 49,401 | 49,349 | 52 | 44.2% |
| Validation | 8,000 | 7,994 | 6 | 44.2% |
| Test | 8,000 | 7,982 | 18 | 44.1% |

The classes are only mildly imbalanced (about 44% paraphrases), so we report both accuracy and F1.

### 2.3 Evaluation protocol

- The model is trained on the **training split only**.
- After each epoch it is evaluated on the **validation split**. The epoch with the highest validation accuracy is saved.
- The saved model is evaluated **once** on the **test split** at the end. The test set is never used to choose the model or its settings.
- Metrics: **accuracy**, **F1** for the paraphrase class (label 1), and **binary cross-entropy loss**. A pair is predicted as a paraphrase when sigmoid(logit) ≥ 0.5.

## 3. Preprocessing pipeline

The data goes through three stages, each produced by one script in [`preprocessing/`](../preprocessing/).

| Stage | Script | Output folder | What it does |
|---|---|---|---|
| 1. Raw | `download_dataset.py` | `dataset/raw/` | Downloads PAWS and saves each split as CSV (`id`, `sentence1`, `sentence2`, `label`). |
| 2. Cleaned | `clean_dataset.py` | `dataset/processed/` | Keeps `sentence1`, `sentence2`, `label`; drops missing and empty sentences; collapses extra spaces; checks every label is 0 or 1; removes duplicate pairs. |
| 3. Tokenized | `tokenize_dataset.py` | `dataset/processed/tokenized/` | Splits text into tokens, builds the vocabulary, converts tokens to ids, and pads or truncates to a fixed length. |

Details of the tokenization step:

- **Tokenizer:** the regular expression `\w+|[^\w\s]`, which keeps words and punctuation marks as separate tokens and preserves their order.
- **Vocabulary:** built from the **training split only**, so no information leaks from validation or test. It has **34,004 entries**, including two special tokens: `PAD = 0` (padding) and `UNK = 1` (words never seen in training).
- **Sequence length:** **31 tokens**, the 95th percentile of training sentence lengths. Shorter sentences are padded with `0`; longer ones are cut off.

The GRU reads `sentence1_ids`, `sentence2_ids` and `label` from the tokenized CSV files.

## 4. Background: how a GRU works

A **GRU (Gated Recurrent Unit)** is a recurrent neural network. It reads a sentence one token at a time and carries a memory vector `h` forward. A plain RNN has trouble remembering words from early in a long sentence, because the training signal shrinks as it passes back through many steps. A GRU fixes this with two learned **gates** whose values lie between 0 and 1.

At each step *t*, with input word vector **xₜ** and previous memory **hₜ₋₁**:

| Step | Formula | Role |
|---|---|---|
| Reset gate | rₜ = σ(W_r·xₜ + U_r·hₜ₋₁ + b_r) | How much of the old memory to use when forming the candidate |
| Update gate | zₜ = σ(W_z·xₜ + U_z·hₜ₋₁ + b_z) | How much to keep the old memory versus replace it |
| Candidate | h̃ₜ = tanh(W_h·xₜ + U_h·(rₜ ⊙ hₜ₋₁) + b_h) | Proposed new memory |
| New memory | hₜ = (1 − zₜ) ⊙ hₜ₋₁ + zₜ ⊙ h̃ₜ | Blend of old and new memory |

σ is the sigmoid function and ⊙ is element-wise multiplication. When zₜ is close to 0, the memory passes through almost unchanged, which lets the GRU keep information over long distances. Compared with an LSTM, a GRU has two gates instead of three and no separate cell state, so it is simpler and faster while usually performing about as well.

A **bidirectional GRU (BiGRU)** runs one GRU left to right and another right to left, then joins their outputs. Each word's representation then reflects the words on both sides of it.

## 5. Implementation overview

| Item | Choice |
|---|---|
| Framework | PyTorch |
| Model code | [`models/gru/gru_model.py`](../models/gru/gru_model.py) (class `GRUParaphraseModel`) |
| Training code | [`models/gru/train_gru.py`](../models/gru/train_gru.py) |
| Results file | [`models/gru/gru_results.csv`](../models/gru/gru_results.csv) |
| Saved model | `models/gru/gru_model.pt` (kept locally; `*.pt` files are excluded from git by `.gitignore`) |
| Hardware | CPU only: a 12-core laptop CPU with the CPU build of PyTorch. The laptop's NVIDIA MX550 GPU was not used. |

### Training settings (the same for every experiment unless stated)

| Setting | Value |
|---|---|
| Embedding size | 128 (learned from scratch, no pretrained vectors) |
| GRU hidden size | 128 per direction (256 for both directions) |
| Dropout | 0.3, in the classifier only |
| Loss | `BCEWithLogitsLoss` (sigmoid and binary cross-entropy in one step) |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 64 |
| Maximum epochs | 10 |
| Model selection | Save the epoch with the best validation accuracy |
| Random seed | 42 (added from V2 onwards; the V1 baseline ran without a fixed seed) |

## 6. V1: Siamese BiGRU baseline

### 6.1 Architecture

```
Sentence 1 ids ─► Embedding ─► BiGRU ─► s1 ┐
                                            ├─► [s1, s2, |s1−s2|, s1*s2] ─► MLP ─► logit
Sentence 2 ids ─► Embedding ─► BiGRU ─► s2 ┘
              (same weights for both sentences)
```

1. **Embedding:** each token id becomes a 128-dimensional vector. `PAD` maps to a zero vector.
2. **Shared BiGRU encoder:** the same BiGRU encodes both sentences, which is what makes the model "Siamese". `pack_padded_sequence` makes the GRU stop at the real end of each sentence, so padding does not affect the result.
3. **Sentence vector:** the final forward and final backward hidden states are joined into one **256-dimensional vector per sentence**.
4. **Comparison features:** `[s1, s2, |s1 − s2|, s1 * s2]`, which is 1,024 numbers. The absolute difference shows where the sentences differ, and the product shows where they agree.
5. **Classifier:** Linear(1024 → 128) → ReLU → Dropout(0.3) → Linear(128 → 1), giving one logit.

**Parameters:** 4,681,985 in total. Of these, 4,352,512 are in the embedding table and 329,473 are in the rest of the network.

### 6.2 Results (10 epochs, no fixed seed)

| Epoch | Train loss | Val loss | Val accuracy | Val F1 |
|---|---|---|---|---|
| 1 | 0.5652 | 0.5679 | 0.7282 | 0.6880 |
| 2 | 0.3543 | 0.6195 | 0.7359 | 0.7071 |
| **3** | 0.1994 | 0.7247 | **0.7434** | 0.7242 |
| 4 | 0.1126 | 1.1183 | 0.7295 | 0.7247 |
| 5 | 0.0807 | 1.0847 | 0.7347 | 0.7217 |
| 6 | 0.0612 | 1.3722 | 0.7356 | 0.7239 |
| 7 | 0.0448 | 1.3377 | 0.7280 | 0.7226 |
| 8 | 0.0455 | 1.7900 | 0.7134 | 0.7166 |
| 9 | 0.0350 | 1.5767 | 0.7290 | 0.7141 |
| 10 | 0.0289 | 1.7056 | 0.7174 | 0.7212 |

**Test (epoch 3 model): accuracy 0.7304, F1 0.7025, loss 0.7867.**

### 6.3 What we learned

- **The model overfits quickly.** Training loss falls from 0.57 to 0.03, while validation loss rises from 0.57 to 1.71. Validation accuracy peaks at epoch 3.
- **The sentence-vector design is the main limit.** Each sentence is squeezed into a single vector *before* the two are compared. PAWS pairs share almost all their words and differ in who did what to whom, and that detail is largely lost once each sentence becomes one vector.

This pointed to the next step: let the two sentences be compared **word by word** before they are summarised.

## 7. V2: BiGRU with ESIM-style cross-attention

The idea follows **ESIM** (Enhanced Sequential Inference Model, Chen et al., 2017). We kept the shared BiGRU encoder, the training pipeline and all settings, and changed only how the two sentences are compared.

### 7.1 Architecture

```
            Sentence A ids                         Sentence B ids
                  │                                       │
           Embedding (128)                         Embedding (128)
                  │                                       │
        Shared BiGRU encoder ──── same weights ──── Shared BiGRU encoder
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
                 Shared BiGRU composer (second BiGRU)
                                 │
             Masked average + max pooling for each sentence
                                 │
          [avgA, maxA, avgB, maxB] (1024) ─► Linear(1024 → 128) ─► ReLU
                                 ─► Dropout(0.3) ─► Linear(128 → 1) ─► logit
```

### 7.2 Step by step

1. **Encoding.** The shared BiGRU now returns an output **for every word**, shaped (batch, length, 256), instead of only the final hidden state. Packing still makes the GRU skip padding. `pad_packed_sequence(..., total_length=...)` restores the original length so the outputs line up with the masks.
2. **Cross-attention.** A similarity score is computed between every word of A and every word of B: `scores = a · bᵀ`, shaped (batch, len_A, len_B).
   - A softmax over B's words turns each row into attention weights. Each word of A then gets **ã**, a weighted mix of the B words it matches.
   - The transposed scores do the same in the other direction and give **b̃**.
3. **Comparison.** Each word is compared with its match using `[x, x̃, |x − x̃|, x * x̃]`, which is 1,024 numbers per word. A linear layer with ReLU reduces this to 128.
4. **Composition.** A second shared BiGRU reads the comparison vectors in word order. This lets the model combine local matches into an overall judgement, for example noticing that two names have swapped places.
5. **Pooling.** For each sentence, the composer's outputs are summarised with a **masked average** and a **masked max** over the real words. Joining both sentences' results gives 1,024 features.
6. **Classifier.** The same layout as V1: Linear → ReLU → Dropout(0.3) → Linear, producing one logit.

### 7.3 How padding is handled

A mask `mask = (ids != PAD)` marks real words as `True` and padding as `False`. It is used in four places:

| Where | How padding is ignored |
|---|---|
| Both BiGRUs | Packed sequences: the GRU never reads padding |
| Cross-attention | Padding scores are set to −1e9 before the softmax, so they get about 0 weight |
| Average pooling | Padding is excluded from both the sum and the count |
| Max pooling | Padding is set to −1e9, so it is never the maximum |

We checked this with a small test: the same sentence pair padded to two different lengths produced the same output.

**Parameters:** 5,011,329 in total. The embedding table is unchanged (4,352,512); the rest of the network doubled from 329,473 to 658,817 because of the projection layer and the second BiGRU.

### 7.4 Results (10 epochs, seed 42)

| Epoch | Train loss | Val loss | Val accuracy | Val F1 |
|---|---|---|---|---|
| 1 | 0.3941 | **0.4286** | 0.8275 | 0.8160 |
| 2 | 0.1963 | 0.4444 | 0.8310 | **0.8196** |
| **3** | 0.1177 | 0.4761 | **0.8316** | 0.8164 |
| 4 | 0.0757 | 0.5597 | 0.8242 | 0.8120 |
| 5 | 0.0596 | 0.6115 | 0.8262 | 0.8050 |
| 6 | 0.0449 | 0.6130 | 0.8205 | 0.8018 |
| 7 | 0.0342 | 0.7491 | 0.8282 | 0.8007 |
| 8 | 0.0319 | 0.6297 | 0.8156 | 0.7965 |
| 9 | 0.0254 | 0.7114 | 0.8211 | 0.8075 |
| 10 | 0.0276 | 0.9063 | 0.8217 | 0.8102 |

**Test (epoch 3 model): accuracy 0.8161, F1 0.8005, loss 0.5143.**

Training took about **6 minutes per epoch** on the CPU, roughly an hour for 10 epochs. This is estimated from file timestamps, not timed exactly. It is noticeably slower than V1 because each sentence now passes through two BiGRUs plus the attention step.

### 7.5 Comparison with the baseline

| Metric | V1 baseline | V2 cross-attention | Change |
|---|---|---|---|
| Test accuracy | 0.7304 | **0.8161** | +8.57 points |
| Test F1 | 0.7025 | **0.8005** | +9.80 points |
| Test loss | 0.7867 | **0.5143** | −0.2724 |
| Best validation accuracy | 0.7434 | **0.8316** | +8.82 points |
| Validation accuracy after epoch 1 | 0.7282 | **0.8275** | +9.93 points |
| Lowest validation loss | 0.5679 | **0.4286** | −0.1393 |

**Is the comparison fair?** Both models used the same data, splits, vocabulary, sizes (128), dropout, learning rate, batch size, number of epochs and model-selection rule. The only difference is the architecture. The baseline ran without a fixed seed, so a single run could vary by roughly ±1 point from random luck. The gain of 8–10 points is far larger than that, and it appears in every metric on both validation and test, so it is a real improvement.

**Why it works.** The baseline compares two whole-sentence summaries. The new model compares the sentences **word by word**: each word is matched to its counterpart in the other sentence, and the differences are then read in order by the second GRU. That is exactly the information needed to spot swapped words, which is what PAWS tests.

## 8. V3: extra regularization experiment (rejected)

The V2 model still overfits (Section 9), so we tried to reduce overfitting with four changes made together:

| Change | Detail |
|---|---|
| More dropout | Dropout 0.3 on the word embeddings and on the comparison features before the second BiGRU |
| Data augmentation | Every training pair added a second time with the sentences swapped, (B, A), which doubled the training set to about 99k pairs. Validation and test were unchanged. |
| Weight decay | First `Adam(weight_decay=1e-5)`, then switched to `AdamW(weight_decay=0.01)` |
| Gradient clipping | First a maximum norm of 1.0, then 5.0 |

**Result:** validation accuracy stayed at about **72%** in the first epochs, compared with 82.75% after epoch 1 for V2. We stopped the run early and did not evaluate it on the test set. The exact per-epoch numbers were not saved.

**Why it likely failed:**
- With plain Adam, L2 weight decay pushes the embeddings of rare words towards zero. Most words are absent from any given batch, so their only gradient is the decay term, and Adam rescales that small term into a full-size step. AdamW avoids this, and we switched to it, but accuracy still did not recover.
- Gradient clipping at 1.0 is strict and likely slowed learning.
- Three new sources of noise (more dropout, swapped pairs, weight decay) were added at the same time.

**Limitation:** all four changes were introduced together, so we cannot say which one caused the drop. A cleaner follow-up would test one change at a time with the same seed.

**Decision:** we rejected V3 and returned to the V2 architecture and settings.

## 9. Overfitting analysis

Both GRU models overfit, and the V2 results show the usual signs:

1. **Training loss keeps falling**, to 0.0276 by epoch 10, so the model almost memorises the training set.
2. **Validation loss rises after epoch 1**, from 0.4286 to 0.9063.
3. **Validation accuracy stops improving after epoch 3** and then drifts slightly downwards.
4. **There is a large gap between training and validation:** at epoch 3, training loss is 0.1177 and validation loss is 0.4761.

Validation loss rises faster than accuracy falls. The model keeps choosing mostly the right answers but becomes very confident about the wrong ones, and binary cross-entropy penalises confident mistakes heavily.

**Likely causes:**
- About 87% of the parameters (4.35M of 5.01M) are in an embedding table learned from scratch on only 49k sentence pairs.
- Many words appear only a few times, so their embeddings are easy to memorise.
- Dropout is applied only in the classifier.

**How we handle it:** model selection by validation accuracy, and from V4 onwards early stopping. The saved epoch-3 model is only mildly overfitted: its test accuracy (81.61%) is close to its validation accuracy (83.16%).

## 10. V4: final model with early stopping

The final version is the **V2 architecture and settings plus early stopping**. Nothing else changed.

- **Early stopping:** training stops when validation accuracy has not improved for **2 epochs** (`PATIENCE = 2`). `EPOCHS = 10` remains the upper limit.
- **Effect on results:** with the same seed, the first five epochs matched the V2 run exactly. Validation accuracy peaked at epoch 3 and did not improve in epochs 4 and 5, so training stopped after epoch 5.

| Epoch | Train loss | Val loss | Val accuracy | Val F1 |
|---|---|---|---|---|
| 1 | 0.3941 | 0.4286 | 0.8275 | 0.8160 |
| 2 | 0.1963 | 0.4444 | 0.8310 | 0.8196 |
| **3** | 0.1177 | 0.4761 | **0.8316** | 0.8164 |
| 4 | 0.0757 | 0.5597 | 0.8242 | 0.8120 |
| 5 | 0.0596 | 0.6115 | 0.8262 | 0.8050 |
| | | | *Early stopping: no improvement since epoch 3* | |

**Final test result (epoch 3 model): accuracy 0.8161, F1 0.8005, loss 0.5143.**

Early stopping does not change the test score, because the best-epoch model was already being saved. It **halves the training time** (5 epochs instead of 10) and makes the stopping point automatic rather than hand-picked. These are the results currently saved in `models/gru/gru_results.csv`.

## 11. Summary of all experiments

| Version | Change | Seed | Epochs run | Best val acc | Test acc | Test F1 | Outcome |
|---|---|---|---|---|---|---|---|
| V1 | Siamese BiGRU baseline | none | 10 | 0.7434 | 0.7304 | 0.7025 | Baseline |
| V2 | + ESIM cross-attention | 42 | 10 | 0.8316 | 0.8161 | 0.8005 | Large improvement |
| V3 | V2 + dropout, swapped pairs, weight decay, clipping | 42 | stopped early | about 0.72 | not tested | not tested | Rejected |
| **V4** | **V2 + early stopping (patience 2)** | **42** | **5** | **0.8316** | **0.8161** | **0.8005** | **Final model** |

## 12. How to reproduce

Run these from the project root.

```powershell
pip install -r requirements.txt
```

```powershell
python preprocessing/download_dataset.py
```

```powershell
python preprocessing/clean_dataset.py
```

```powershell
python preprocessing/tokenize_dataset.py
```

```powershell
python models/gru/train_gru.py
```

The training script prints the device, one line per epoch, an early-stopping message, and the test result. It writes `models/gru/gru_model.pt` and `models/gru/gru_results.csv`. It runs on the CPU unless a CUDA build of PyTorch is installed, in which case it uses the GPU automatically.

The V1 baseline code is preserved in git commit `3f79a8e`. The V2 cross-attention code was committed in `c2e3ad3`.

## 13. Limitations

- **One run per configuration.** Each result comes from a single run. Averaging several seeds would give error bars.
- **Baseline seed.** The V1 baseline ran without a fixed seed. The gap to V2 is far larger than seed noise, but exact numbers would shift slightly on a rerun.
- **No pretrained embeddings.** Word vectors are learned from 49k pairs, which drives much of the overfitting.
- **Fixed length of 31 tokens.** About 5% of sentences are truncated, so a few words at their ends are lost.
- **Unknown words.** Words not seen in training all map to the same `UNK` token.
- **Metrics reported.** We report accuracy, F1 and loss. A confusion matrix and per-class precision and recall were not produced for the GRU.
- **The V3 experiment** changed four things at once, so its failure cannot be traced to one cause.

## 14. Possible future work

- **Pretrained embeddings** such as GloVe, the most likely way to reduce overfitting further.
- **Light regularization, one change at a time,** for example embedding dropout of 0.1 on its own.
- **More training data** from PAWS `labeled_swap` (about 30k extra pairs), added to the training split only.
- **Multiple seeds** for both architectures, to report mean ± standard deviation.
- **Faster training** on a GPU (the CUDA build of PyTorch, or Colab or Kaggle) to make the above experiments practical.

## 15. Main takeaways

1. **Architecture mattered more than anything else.** Going from sentence-level comparison to word-level cross-attention raised test accuracy from 73.04% to 81.61%, with the same data and training settings.
2. **PAWS rewards word-order awareness.** Its pairs share almost all their words, so a model has to compare *which* word aligns with *which*. Cross-attention gives the GRU that ability.
3. **Both models overfit after 1–3 epochs.** Model selection on validation accuracy plus early stopping handles this well. The final model's test accuracy is close to its validation accuracy.
4. **More regularization is not automatically better.** Adding dropout, augmentation, weight decay and clipping together lowered validation accuracy to about 72%, so we kept the simpler setup.
5. **Final GRU model:** BiGRU with ESIM cross-attention and early stopping, reaching **81.61% test accuracy and 80.05% F1** on PAWS.
