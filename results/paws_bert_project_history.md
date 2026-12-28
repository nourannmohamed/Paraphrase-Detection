# PAWS Paraphrase Detection: BERT (Transformer) Project History

This report covers the Transformer model of the project: a fine-tuned `bert-base-uncased` classifier for PAWS paraphrase detection. It explains why the model was added, how it is built, how it was implemented and trained, the problems met along the way, and the final results. It contains **PAWS results only**.

Code and result files are in [`models/bert/`](../models/bert/).

## 1. Results at a glance

| Item | Value |
|---|---|
| Model | `bert-base-uncased`, fine-tuned as a sentence-pair (cross-encoder) classifier |
| Best epoch | 4 of 4 (validation accuracy improved every epoch) |
| Best validation accuracy / F1 | 0.9279 / 0.9220 |
| **Test accuracy** | **0.9164** |
| **Test precision / recall / F1** (Paraphrase = positive class) | **0.8671 / 0.9574 / 0.9100** |
| Test macro-F1 | 0.9160 |
| Test confusion matrix `[[TN, FP], [FN, TP]]` | `[[3942, 517], [150, 3373]]` |
| Training time | 3,040.9 s (about 51 minutes) on one Tesla T4 GPU (Kaggle) |

BERT is the strongest PAWS model in the project. It is about 8 accuracy points above the LSTM with cross-attention (0.8350) and about 10 above the GRU with cross-attention (0.8161) and the V7 pair-attention HMM (0.8118). See [Section 10](#10-comparison-with-the-other-project-models) for the full comparison and its caveats.

## 2. Motivation: why a Transformer for PAWS

PAWS (Paraphrase Adversaries from Word Scrambling) is built so that almost every pair has **very high word overlap**. Many non-paraphrases are made by swapping words or phrases, for example:

> *"…return to England through Scotland."* vs. *"…return to Scotland through England."*: same words, different meaning (label 0).

A model that mainly counts shared words cannot tell these apart. The decision depends on **word order and on which words relate to which**. The earlier project models address this step by step:

- The HMM moved from flat observations to pair-alignment and pair-attention events.
- The RNN, LSTM and GRU models added shared encoders and then cross-attention between the two sentences.

Both families improved most when they modelled **interactions between the two sentences**. BERT takes this idea to its limit:

1. **Joint encoding.** Both sentences are fed in as one sequence, so every token can attend to every token in both sentences, in all 12 layers.
2. **Pretrained language knowledge.** BERT was pretrained on BooksCorpus and English Wikipedia with masked-language-modelling and next-sentence-prediction objectives. It already knows word meaning, syntax and how two sentences relate before it sees PAWS. PAWS sentences come from Wikipedia, so the pretraining domain matches.
3. **Subword tokenization.** WordPiece breaks rare words and names into known pieces. There is no `UNK` token problem like the one the word-level vocabularies had.

## 3. Dataset and preprocessing

### Data reused from the shared pipeline

BERT reuses the project's existing data pipeline up to the cleaning step:

- **Source:** the official PAWS `labeled_final` splits in `dataset/raw/`.
- **Cleaning:** `preprocessing/clean_dataset.py` (unchanged). It keeps `sentence1`, `sentence2` and `label`, drops missing values, normalises whitespace, removes empty sentences, checks that labels are binary, and removes duplicate `(sentence1, sentence2)` pairs.
- **Input files:** `dataset/processed/{train,validation,test}.csv`.

| Split | Pairs after cleaning | Not Paraphrase (0) | Paraphrase (1) | Paraphrase share |
|---|---:|---:|---:|---:|
| Train | 49,349 | – | – | 44.2% |
| Validation | 7,994 | – | – | 44.2% |
| Test | 7,982 | 4,459 | 3,523 | 44.1% |

The train/validation/test split is the official one and was not changed. Only validation was used for model decisions. The test split was used **once**, after training finished.

### What was *not* reused, and why

The GRU and LSTM models read `dataset/processed/tokenized/`, produced by `preprocessing/tokenize_dataset.py`. That step uses a regex word tokenizer, a 34,004-word vocabulary built from the training split, and pads or cuts every sentence to **31 tokens**. BERT cannot use it:

- BERT has its own fixed **WordPiece vocabulary (30,522 tokens)** that its pretrained embeddings are tied to. The project's word IDs mean nothing to it.
- The regex tokenizer changes the text. For example, `1975 -- 76` becomes `1975 - - 76`. BERT should see the original text.
- 31 tokens per sentence is too short a cut for the pair format.

So BERT reads the **cleaned raw text** and tokenizes it with the matching `bert-base-uncased` tokenizer. It lowercases, splits into WordPiece subwords and adds the special tokens.

## 4. Model architecture

### Overview

```text
 sentence1, sentence2  (raw text)
          │
          ▼
 WordPiece tokenizer (bert-base-uncased, lowercase)
          │
          ▼
 [CLS] s1 tokens [SEP] s2 tokens [SEP] [PAD] ...      ≤ 128 tokens
 token_type_ids:  0 0 0 ... 0 0  1 1 1 ... 1           (segment A / B)
 attention_mask:  1 1 1 ... 1 1  1 1 1 ... 1  0 0 0    (real token / padding)
          │
          ▼
 Embeddings = token + position + segment embeddings (768-d)
          │
          ▼
 12 × Transformer encoder layer
     multi-head self-attention (12 heads) over the WHOLE pair
     + feed-forward (768 → 3072 → 768), residuals, LayerNorm
          │
          ▼
 Final hidden state of [CLS]  (768-d)
          │
          ▼
 Pooler: Linear(768→768) + tanh      (pretrained)
          │
          ▼
 Dropout(0.1) → Linear(768→2)        (new, randomly initialised)
          │
          ▼
 2 logits → softmax → P(Not Paraphrase), P(Paraphrase)
          │
          ▼
 prediction = argmax   (0 = Not Paraphrase, 1 = Paraphrase)
```

### Components

| Component | Details |
|---|---|
| Encoder | `bert-base-uncased`: 12 layers, hidden size 768, 12 attention heads, feed-forward size 3,072, about 110M parameters |
| Tokenizer | WordPiece, 30,522-token uncased vocabulary, matching the model |
| Input format | One sequence per pair: `[CLS] sentence1 [SEP] sentence2 [SEP]` |
| Segment (token type) IDs | 0 for `[CLS]`, sentence 1 and the first `[SEP]`; 1 for sentence 2 and the last `[SEP]` |
| Attention mask | 1 for real tokens, 0 for padding, so padding is ignored by self-attention |
| Classification head | `BertForSequenceClassification` with `num_labels=2`: pretrained pooler (dense + tanh on `[CLS]`), dropout 0.1, new linear layer 768 → 2 |
| Output | 2 logits; the prediction is the class with the larger logit (equivalent to a 0.5 probability threshold) |
| Loss | Cross-entropy on the 2 logits |

### Why a cross-encoder rather than a Siamese model

The RNN/LSTM/GRU models in this project are **Siamese**: each sentence is encoded separately by a shared encoder, and the two encodings are compared afterwards (the GRU and RNN with an added cross-attention layer). BERT is used here as a **cross-encoder**: both sentences go through the network together. From the first layer on, every token's representation is built while attending to the other sentence. This is the most direct way to detect that the same words have been rearranged into a different meaning, which is exactly what PAWS tests.

The cost is speed. Every pair must go through the full 110M-parameter network, and sentence embeddings cannot be cached and reused. For a classification task on fixed pairs this does not matter.

### Comparison with the GRU architecture

| | GRU + cross-attention | BERT cross-encoder |
|---|---|---|
| Tokens | Regex words, 34,004-word train-built vocabulary, `UNK` for unseen words | WordPiece subwords, 30,522 pretrained vocabulary, no unknown words |
| Initialisation | Random embeddings, trained from scratch | Pretrained on large English corpora |
| Pair interaction | One cross-attention step between separately encoded sentences | Full self-attention across both sentences in all 12 layers |
| Order information | Recurrence | Learned position embeddings + attention |
| Parameters | about 5.0M (4.4M of them in the word embeddings) | about 110M |
| Max length | 31 tokens per sentence | 128 tokens per pair |

## 5. Implementation

### Files

| File | Purpose |
|---|---|
| [`models/bert/train_bert.py`](../models/bert/train_bert.py) | The whole pipeline: load, tokenize, train, validate, save best checkpoint, early stopping, final test, write results |
| [`models/bert/bert_results.csv`](../models/bert/bert_results.csv) | One row per epoch (validation), plus a final test row |
| [`models/bert/bert_test_metrics.json`](../models/bert/bert_test_metrics.json) | Test metrics, confusion matrix, best epoch, training time, device and hyperparameters |
| `models/bert/best_model/` | Best checkpoint and tokenizer (`save_pretrained`). About 440 MB, so it is **excluded from Git** in `.gitignore` |
| `requirements.txt` | `transformers` was added as a dependency |

The script follows the same single-file structure as `models/gru/train_gru.py`: settings at the top, then `load_split`, `evaluate` and `main`. The results CSV uses the same columns as `gru_results.csv`, plus precision and recall, so the two models can be compared directly. No GRU, LSTM, RNN, HMM or preprocessing file was changed.

Libraries: **PyTorch** for the model, optimiser and training loop, and **Hugging Face Transformers** for the pretrained model, tokenizer, padding collator and learning-rate scheduler. The loop is written by hand rather than with the `Trainer` class, so every step stays visible and matches the style of the other models.

### Pipeline step by step

1. **Seeding.** `random`, `numpy` and `torch` (CPU and CUDA) are seeded with 42.
2. **Tokenizing (`load_split`).** Each cleaned CSV is read with pandas. The tokenizer is called on the two sentence lists together, `tokenizer(sentence1_list, sentence2_list, truncation=True, max_length=128)`, which builds `[CLS] s1 [SEP] s2 [SEP]` with `input_ids`, `token_type_ids` and `attention_mask` for each pair. Nothing is padded yet. Each example becomes a dict that also holds its `labels`.
3. **Batching with dynamic padding.** `DataCollatorWithPadding` pads each batch only to the length of its longest pair and extends the attention masks to match. PAWS pairs are much shorter than 128 tokens, so this avoids wasting compute on padding without changing any result. Training batches are shuffled (size 16); validation and test batches are not (size 32).
4. **Model.** `AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)` loads the pretrained encoder and pooler and adds a new 2-way classification layer.
5. **Optimiser.** `torch.optim.AdamW` with learning rate 2e-5 and two parameter groups: weight decay 0.01 on weights, and **no** weight decay on biases and LayerNorm weights (standard BERT practice).
6. **Learning-rate schedule.** `get_linear_schedule_with_warmup`: the rate rises linearly from 0 over the first 10% of all steps (1,234 of 12,340) and then falls linearly to 0 by the end of the last allowed epoch.
7. **Training step.** Forward pass → cross-entropy loss on the logits → backward pass → **gradient clipping** to a norm of 1.0 → optimiser step → scheduler step. The loss of the current batch is printed every 500 steps.
8. **Validation after every epoch (`evaluate`).** The model is run in `eval` mode without gradients on all validation pairs. The function returns loss, accuracy, precision, recall, F1 and the confusion matrix. Metrics are computed by hand from TP/FP/FN/TN with Paraphrase (1) as the positive class, as in the GRU script.
9. **Best checkpoint.** If validation accuracy is higher than the best so far, the model and tokenizer are saved to `best_model/`.
10. **Early stopping.** If validation accuracy has not improved for `PATIENCE = 1` epoch, training stops.
11. **Final test.** After training, the **best** checkpoint (not the last one) is loaded from disk and evaluated once on the test split.
12. **Saving results.** Per-epoch validation rows and the test row are written to `bert_results.csv`, rounded to 4 decimals. Full-precision test metrics and the run settings go to `bert_test_metrics.json`.

### Hyperparameters

| Setting | Value | Notes |
|---|---|---|
| Pretrained model | `bert-base-uncased` | As required |
| Batch size | 16 | Training; 32 for validation and test (no effect on results) |
| Learning rate | 2e-5 | Peak rate after warmup |
| Optimiser | AdamW | PyTorch implementation, default betas (0.9, 0.999) |
| Weight decay | 0.01 | Not applied to biases and LayerNorm weights |
| Warmup | 10% of steps | Linear warmup, then linear decay to 0 |
| Gradient clipping | max norm 1.0 | |
| Max sequence length | 128 tokens per pair | Longer pairs are truncated; batches are padded dynamically |
| Max epochs | 4 | Within the planned 3–5 range |
| Early stopping | patience 1 on validation accuracy | |
| Checkpoint selection | best validation accuracy | Same criterion as the GRU |
| Loss | Cross-entropy (2 classes) | |
| Seed | 42 | |
| Steps per epoch | 3,085 | 49,349 / 16, rounded up |

## 6. Development journey

### Step 1: Initial plan

The starting plan was to fine-tune `bert-base-uncased` for binary classification on the existing PAWS splits:

- batch size 16, learning rate 2e-5, 3–5 epochs, max length 128, AdamW and cross-entropy loss;
- validation after every epoch, saving the best checkpoint, early stopping;
- a single test evaluation at the end;
- reporting accuracy, precision, recall, F1 and the confusion matrix, with results kept separate from the GRU's.

### Step 2: Review of the existing project before coding

The existing scripts were inspected first:

- the GRU (`models/gru/train_gru.py` and `gru_model.py`);
- the LSTM package (`models/lstm/`);
- the preprocessing scripts.

The plan was judged sound. These hyperparameters are the standard recommended settings for fine-tuning BERT. The review led to **five refinements**:

| # | Change | Reason |
|---|---|---|
| 1 | Read the **cleaned text** (`dataset/processed/*.csv`), not the tokenized files | The project's regex tokens, vocabulary and 31-token limit are incompatible with BERT's WordPiece vocabulary |
| 2 | Add **linear warmup (10%) + linear decay** and **gradient clipping (1.0)** | Plain AdamW at a fixed rate is often unstable when fine-tuning BERT; warmup protects the pretrained weights while the new head is still random |
| 3 | **Early-stopping patience 1, max 4 epochs** | With only 3–5 epochs, the GRU's patience of 2 would almost never stop training |
| 4 | **Select the checkpoint by validation accuracy** | Same rule as the GRU, so the two models are comparable; F1 is still reported |
| 5 | **Dynamic padding** to the longest pair in each batch (≤128) | PAWS pairs are much shorter than 128 tokens; this is much faster and gives the same results |

### Step 3: Environment problems on the local machine

Two blockers made local training impractical:

- **Broken `transformers` install.** Importing `transformers` failed because the installed `huggingface-hub` (2.6.0) was newer than the version `transformers` required (<2.0).
- **CPU-only PyTorch** (`2.15.0+cpu`, no CUDA GPU). Fine-tuning a 110M-parameter model on about 49k pairs on a CPU would take several hours per epoch.

It was also noted that the fine-tuned checkpoint (about 440 MB) is larger than GitHub's 100 MB file limit, so `models/bert/best_model/` was added to `.gitignore`.

### Step 4: Moving training to a cloud GPU

The script detects a GPU automatically (`"cuda" if torch.cuda.is_available() else "cpu"`), so it needed no changes to run in the cloud.

- **Google Colab (planned, not used).** The first plan was Colab. Browser automation was not available in the working session, so a ready-to-run Colab notebook was prepared instead. At that point `train_bert.py` was not yet pushed to GitHub, so the notebook cloned the public repo to get the cleaned data and wrote the script into the runtime itself with `%%writefile`.
- **Kaggle (used).** Training was finally run on **Kaggle**. The notebook was adapted for Kaggle:
  - it clones into `/kaggle/working`, Kaggle's writable directory;
  - it skips the `transformers` upgrade, because Kaggle's preinstalled version works;
  - it copies the result files to `/kaggle/working/` so they appear in the notebook's Output tab.

  Kaggle settings: **GPU T4 x2** accelerator (the script uses one GPU) and **Internet on** (needed to download `bert-base-uncased` and clone the repo). No hyperparameters or code changes were needed for Kaggle.

### Step 5: Training run and monitoring

Training ran on one **Tesla T4** GPU. It took **3,040.9 s (about 51 minutes)** for 4 epochs including per-epoch validation, at 3,085 steps per epoch.

Behaviour seen while monitoring the log:

- **Steps 500–1,000: loss stayed at about 0.69,** which is the loss of a 50/50 guess (ln 2 ≈ 0.693). This plateau is typical for PAWS. Its pairs share nearly all their words, so overlap gives no signal. In addition, the learning rate is still warming up during the first 1,234 steps.
- **Steps 1,500–2,000: loss dropped to about 0.28 and then 0.13.** At this point the model started using word order and structure, not overlap.
- Printed losses are single-batch values (16 pairs), so they jump around. For example, epoch 1 step 2,500 shows 0.51. This is noise, not divergence.
- Validation accuracy **improved every epoch**, so early stopping never triggered. All 4 epochs ran, and epoch 4 became the best checkpoint.

### Step 6: Collecting results

The result files were first rebuilt from the training log, because they had not been downloaded from Kaggle. The original `bert_results.csv` and `bert_test_metrics.json` from the Kaggle run were then added to the repository. These are the files the numbers in this report come from. The BERT pipeline was committed on 2026-12-15 (`Add BERT paraphrase training pipeline`).

## 7. Training and validation results per epoch

From [`bert_results.csv`](../models/bert/bert_results.csv). The positive class is Paraphrase (1).

| Epoch | Train loss | Val loss | Val accuracy | Val precision | Val recall | Val F1 | Best so far? |
|---:|---:|---:|---:|---:|---:|---:|:--:|
| 1 | 0.4745 | 0.3232 | 0.8962 | 0.8370 | 0.9502 | 0.8900 | ✔ |
| 2 | 0.1957 | 0.3510 | 0.8998 | 0.8318 | 0.9694 | 0.8953 | ✔ |
| 3 | 0.1226 | 0.3474 | 0.9224 | 0.8721 | 0.9663 | 0.9168 | ✔ |
| 4 | 0.0798 | 0.4086 | **0.9279** | **0.8846** | 0.9626 | **0.9220** | ✔ (selected) |

**Observations**

- **Fast start.** After a single epoch BERT already reaches 0.896 validation accuracy, above the GRU's best validation accuracy of 0.832 after 3 epochs.
- **Accuracy kept improving.** Validation accuracy rose every epoch, so early stopping never stopped the run. It may still have been rising when the 4-epoch limit was reached (see [Section 12](#12-limitations-and-future-work)).
- **Validation loss rose while accuracy rose** (0.32 → 0.41 from epoch 1 to 4). Training loss fell steadily (0.47 → 0.08). The model grows **more confident**, and the few pairs it still gets wrong are wrong with high confidence, which raises cross-entropy loss. The number of correct predictions still goes up. This is a known pattern in BERT fine-tuning. It is not harmful overfitting here, because the checkpoint is selected by accuracy, not loss.
- **Precision is what improved.** Recall was high from the start (0.95–0.97). Most of the later gain came from precision (0.837 → 0.885): the model learned to reject more of the high-overlap non-paraphrases.

## 8. Final test results

The best checkpoint (epoch 4) was evaluated once on the 7,982-pair test split.

### Main metrics (Paraphrase = positive class)

| Metric | Value |
|---|---:|
| Accuracy | **0.9164** |
| Precision | **0.8671** |
| Recall | **0.9574** |
| F1-score | **0.9100** |
| Test loss | 0.4800 |

### Confusion matrix

Rows are true labels; columns are predicted labels.

|  | Predicted 0 (Not Paraphrase) | Predicted 1 (Paraphrase) | Total |
|---|---:|---:|---:|
| **True 0 (Not Paraphrase)** | 3,942 (TN) | 517 (FP) | 4,459 |
| **True 1 (Paraphrase)** | 150 (FN) | 3,373 (TP) | 3,523 |
| **Total** | 4,092 | 3,890 | 7,982 |

```text
[[3942,  517],
 [ 150, 3373]]
```

### Per-class and extended metrics

These are computed exactly from the confusion matrix above, for comparison with the HMM/RNN reports, which list the same metrics.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Not Paraphrase (0) | 0.9633 | 0.8841 | 0.9220 | 4,459 |
| Paraphrase (1) | 0.8671 | 0.9574 | 0.9100 | 3,523 |

| Metric | Value |
|---|---:|
| Macro precision / recall / F1 | 0.9152 / 0.9207 / 0.9160 |
| Weighted precision / recall / F1 | 0.9209 / 0.9164 / 0.9167 |
| Balanced accuracy | 0.9207 |
| Matthews correlation coefficient | 0.8359 |
| Cohen's kappa | 0.8324 |
| Error rate | 0.0836 (667 of 7,982 pairs) |

ROC-AUC was not computed. The script saves predicted labels, not probabilities, so it cannot be derived afterwards.

### Validation vs test

Test accuracy (0.9164) is 1.2 points below the selected validation accuracy (0.9279). Test F1 (0.9100) is 1.2 points below validation F1 (0.9220). A small drop is expected, because the checkpoint was chosen for being the best on validation. The gap is small, so the model generalises well to unseen pairs.

## 9. Error analysis

- **Most errors are false positives: 517 FP against 150 FN.** About 78% of all errors are non-paraphrases predicted as paraphrases. This is why recall (0.957) is much higher than precision (0.867) for the Paraphrase class.
- **Why.** In PAWS the hardest non-paraphrases are word-scrambled pairs. They contain the same words as a true paraphrase, but swapped entities or roles change the meaning (for example *England through Scotland* vs *Scotland through England*). When the difference is a single swap of two entities, the model sometimes still sees "same content" and predicts paraphrase. The 150 false negatives show that the model rarely rejects a true paraphrase. *(This explanation follows from how PAWS is constructed and from the error counts. A pair-by-pair inspection of the 517 errors was not done.)*
- **Possible trade-off.** The prediction uses argmax, which equals a 0.5 probability threshold. Raising the threshold, chosen on validation only, could trade some recall for precision. This was not tried (see [Section 12](#12-limitations-and-future-work)).

## 10. Comparison with the other project models

| Model | Test split | Test accuracy | Test F1 (Paraphrase) | Test macro-F1 | Source |
|---|---|---:|---:|---:|---|
| **BERT (`bert-base-uncased`, fine-tuned)** | cleaned, 7,982 pairs | **0.9164** | **0.9100** | **0.9160** | `models/bert/bert_test_metrics.json` |
| BiLSTM + ESIM-style cross-attention (GloVe) | cleaned, 7,982 pairs | 0.8350 | 0.8239 | 0.8343 | `models/lstm/lstm_results.csv` |
| GRU + ESIM-style cross-attention | cleaned, 7,982 pairs | 0.8161 | 0.8005 | – | `models/gru/gru_results.csv` |
| V7 pair-attention HMM | official, 8,000 pairs | 0.8118 | 0.7792 | 0.8076 | `results/rnn_hmm_official_test_metrics.md` |
| BiRNN + cross-attention (vanilla RNN) | official, 8,000 pairs | 0.7668 | 0.7369 | 0.7637 | `results/rnn_hmm_official_test_metrics.md` |

**Comparison notes**

- **BERT is the best model on every metric.** Compared with the strongest non-Transformer models it gains:
  - **+8.1 accuracy points and +8.6 F1 points** over the LSTM, the next best model, measured on the same 7,982-pair test split;
  - **+10.0 accuracy points and +11.0 F1 points** over the GRU, on the same split;
  - **+10.5 accuracy points and +10.8 macro-F1 points** over the V7 HMM.
- **Split difference.** BERT, the GRU and the LSTM were tested on the **cleaned** split, where `clean_dataset.py` removed duplicate pairs (7,982 pairs). The HMM and RNN reports use the **official** 8,000-pair split. The 18-pair difference (0.2%) cannot explain an 8-point gap, but for a strictly identical comparison all models should be scored on the same file.
- **Confusion matrices, test split for each.** GRU: not recorded in `gru_results.csv`. LSTM: `[[3584, 875], [442, 3081]]`, 1,317 errors. V7 HMM: `[[3836, 628], [878, 2658]]`, 1,506 errors. BERT: `[[3942, 517], [150, 3373]]`, 667 errors. BERT makes fewer than half as many errors as the HMM. It especially cuts false negatives (878 → 150), meaning it misses far fewer true paraphrases.
- **Cost.** BERT has about 110M parameters, needs a GPU in practice, and took about 51 minutes to train on a T4. The recurrent and HMM models are far smaller and can run on a CPU. The accuracy gain comes with a much larger model.

## 11. Why BERT works so much better on PAWS

1. **Every token sees both sentences.** Self-attention over the joint `[CLS] s1 [SEP] s2 [SEP]` sequence lets the model compare each word directly with its counterpart and its role in the other sentence, at every layer. The GRU gets one cross-attention step on top of separate encodings.
2. **Pretraining supplies syntax and semantics.** The model already encodes who-did-what-to-whom relations, which is exactly what word scrambling changes. The from-scratch models must learn this from 49k pairs alone.
3. **Sentence-pair pretraining.** BERT's next-sentence-prediction pretraining already trained the `[CLS]` token and segment embeddings on two-segment input, the same format used here.
4. **No information loss in the input.** There are no `UNK` tokens and no 31-token cut. The original text is preserved except for lowercasing.

## 12. Limitations and future work

- **Single run.** Only one seed (42) was trained. Run-to-run variation from different seeds was not measured. Several seeds would give a mean and spread.
- **Epoch limit may have been binding.** Validation accuracy was still rising at epoch 4. Allowing 5 epochs, still within the planned 3–5 range, could improve the result slightly. Early stopping would protect against a decline.
- **No threshold tuning.** Predictions use argmax (0.5). Choosing a threshold on validation, as was done for the HMM and RNN, could balance the 517 false positives against the 150 false negatives.
- **No probability outputs saved.** ROC-AUC and calibration analysis need the per-pair probabilities. The script could be extended to save them.
- **Truncation not measured.** The share of pairs longer than 128 WordPiece tokens was not counted. PAWS pairs are typically well under this limit, so the effect is expected to be negligible.
- **Checkpoint not in the repository.** `best_model/` (about 440 MB) is excluded from Git and lives only in the Kaggle run's output. Using the model in the Streamlit app or re-evaluating it requires downloading that checkpoint or retraining.
- **Not yet integrated in the app.** The Streamlit app (`app.py`) currently shows the Transformer as a placeholder.
- **Larger or different encoders.** `bert-large`, RoBERTa or DeBERTa usually do better on PAWS, at a higher compute cost. They were outside the scope of this project, which required `bert-base-uncased`.

## 13. How to reproduce

Training needs a GPU. Kaggle was used:

1. Create a Kaggle notebook. In Settings, choose **Accelerator: GPU T4 x2** and **Internet: On**.
2. Run:

   ```text
   %cd /kaggle/working
   !git clone -q https://github.com/nourannmohamed/Paraphrase-Detection.git
   !cd Paraphrase-Detection/models/bert && python -u train_bert.py
   ```

3. When it finishes, `bert_results.csv`, `bert_test_metrics.json` and `best_model/` are in `Paraphrase-Detection/models/bert/`. Copy them to `/kaggle/working/` to download them from the Output tab.

Locally, with a CUDA GPU and a working `transformers` install (`pip install -r requirements.txt`):

```powershell
cd models/bert
python train_bert.py
```

Expected run time is about 50 minutes on a T4 for 4 epochs. Results can vary slightly across GPUs and library versions.

## 14. Main takeaways

1. A fine-tuned **`bert-base-uncased` cross-encoder is the best PAWS model in the project**: **0.9164 accuracy, 0.9100 F1, 0.9160 macro-F1** on the test split.
2. It beats the LSTM (0.8350) by about **8 accuracy points**, and the best GRU (0.8161) and HMM (0.8118) by about **10**. It makes fewer than half as many errors as the HMM.
3. The gain comes from **joint self-attention over both sentences** combined with **pretrained language knowledge**. Earlier models moved toward this through cross-attention and pair-alignment features; BERT applies it fully.
4. The few remaining errors are mostly **false positives** (517 vs 150): word-scrambled non-paraphrases that look like paraphrases.
5. The main cost is size and compute: **about 110M parameters, about 51 minutes on a T4 GPU**, and a 440 MB checkpoint that is kept out of Git.
