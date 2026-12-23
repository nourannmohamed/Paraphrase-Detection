# PAWS Paraphrase Detection: HMM and Vanilla RNN Project History

This report explains the PAWS work on the HMM and vanilla RNN systems: their design, experiments, validation decisions, and strongest recorded test results. It contains **PAWS results only**.

## Best results at a glance

| Model | Best configuration | PAWS test accuracy | PAWS test macro-F1 |
|---|---|---:|---:|
| HMM | V7 pair-attention categorical HMM | **0.8118** | **0.8076** |
| Vanilla RNN | Bidirectional RNN with cross-attention | 0.7668 | 0.7637 |

The best PAWS result is the V7 HMM. It exceeds the best RNN by 4.50 percentage points in accuracy and 4.39 points in macro-F1. The RNN is a separate comparison model; it was not fused with V7.

## Dataset and evaluation protocol

The models used the official PAWS `labeled_final` split:

| Split | Pairs | Not Paraphrase (0) | Paraphrase (1) |
|---|---:|---:|---:|
| Train | 49,401 | 27,572 | 21,829 |
| Validation | 8,000 | 4,461 | 3,539 |
| Test | 8,000 | 4,464 | 3,536 |

Validation was used for model and threshold choices. Test metrics below are final evaluations with the selected model and threshold held fixed. A project-wide caveat appears at the end: test numbers from earlier experiments were viewed during development, so the best-of-project test score is less independent than a fresh final benchmark.

## HMM system

### What the HMM predicts

The classifier encodes each sentence pair as a sequence of categorical observations. Training labels route each whole pair sequence to a paraphrase or non-paraphrase class model; sequence boundaries are preserved, so transitions are not learned across different pairs. Baum–Welch estimates the class-specific HMM parameters. At prediction time it scores the observation sequence under both models, forms a positive-minus-negative log-likelihood score, and compares that score with a decision threshold.

The HMM is the final classifier in V7. There is no logistic regression or SVM after the V7 HMM. Earlier logistic and SVM experiments were separate branches intended to improve decisions or add a lexical expert.

### HMM roadmap and experiment results

The table shows the headline accuracy and macro-F1 for each major step. Where a test result was not run or recorded, the table says so instead of treating validation as test.

| Stage | What changed | Split and headline result (accuracy / macro-F1) |
|---|---|---:|
| V1 frozen baseline | Flat sequence of 24 observations; `en_core_web_sm`; no WordNet or static vectors; five states per class; zero threshold | Test: 0.5316 / 0.5070 |
| V1 threshold variant | Same trained model; threshold selected using validation macro-F1 | Test: 0.6159 / 0.6106 |
| V2 resources and role fix | `en_core_web_md`, 300-dimensional static vectors, WordNet/OMW, and normalization of spaCy `obj`/`oprd` roles | Raw test: 0.6495 / 0.6452; tuned thresholds: up to 0.6668 / 0.6533 |
| HMM plus logistic layer | Logistic classifier trained on 30 HMM-derived features; validation-only tuning | Best macro-F1 variant test: 0.6755 / 0.6658 |
| HMM plus direct semantic features | Added mean-vector cosine and distance to the logistic input (32 features) | Test: 0.6748 / 0.6642 |
| Lexical SVM expert | Linear SVM with TF-IDF and 35 explicit pair features | Test: 0.7448 / 0.7413 |
| HMM + lexical SVM product of experts | Standardized HMM score plus weighted standardized lexical SVM score | Test: 0.7394 / 0.7368 |
| V3 pair-event HMM | Pair-aware event sequence; Baum–Welch initialization followed by three discriminative epochs | Test: 0.6845 / 0.6764 |
| V4 Wiki-Swap-only fine-tuning | Continued training from V3 on Wiki-Swap examples alone | Validation candidates: 0.6539 / 0.6438 and 0.6243 / 0.6186; neither beat V3 |
| V5 joint PAWS + Wiki-Swap | Stratified 25%, 50%, and 100% Wiki-Swap additions to PAWS train | Best validation: 0.6811 / 0.6745; no test run; did not beat V3 validation macro-F1 |
| V6 pair-alignment HMM | Richer aligned lexical, order, dependency, role, and pair-summary events | Validation: 0.7691 / 0.7663; test: 0.7671 / 0.7634 |
| V7 pair-attention HMM | V6-style pair events plus deterministic soft token-attention summaries | Validation: 0.8151 / 0.8118; test: **0.8118 / 0.8076** |

### V1: flat-observation baseline

The frozen baseline used five-state categorical HMMs, 100 Baum–Welch iterations, tolerance 0.001, positive seed 42, negative seed 43, and 24 observation symbols. Its parser was `en_core_web_sm`, which had no static vectors; WordNet was unavailable. That limited synonym and embedding-based evidence.

The 24 observation symbols were grouped as lexical relationships (IDs 0–7), word/phrase reordering (8–9), subject/object and voice/relation changes (10–15), and changes involving negation, number, date, entity, comparison, modality, tense, and quantifiers (16–23). The V1 full-train run recorded about 4,051 seconds of HMM fitting; test-side feature extraction and scoring were recorded separately at 235.49 seconds and 4.69 seconds.

At threshold 0, the test confusion matrix was `[[1232, 3232], [515, 3021]]`. Per-class metrics were:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Not Paraphrase (0) | 0.7052 | 0.2760 | 0.3967 | 4,464 |
| Paraphrase (1) | 0.4831 | 0.8544 | 0.6172 | 3,536 |

The zero threshold strongly favored predicting paraphrase. Choosing a threshold on validation improved macro-F1 to 0.6106 on test, but paraphrase recall fell to 0.5650. The change moved the decision boundary; it did not improve the HMM's underlying separation.

### V2: linguistic resources, roles, and thresholds

Installing `en_core_web_md` and WordNet enabled vector and lexical-semantic signals. The role-normalization fix handled the medium spaCy model's `oprd` label as an object/patient role alongside `obj`. The sequence cache was made resource-aware so old sequences would not be reused after changing parser or WordNet resources.

The corrected V2 HMM at threshold 0 reached test accuracy 0.6495, macro-F1 0.6452, and ROC-AUC 0.6998. Its class F1 scores were 0.6843 for non-paraphrases and 0.6061 for paraphrases. Validation-selected macro-F1 and balanced-accuracy thresholds raised test accuracy to about 0.666–0.667 and macro-F1 to about 0.653, while reducing paraphrase F1 to about 0.585–0.587.

A separate recall-prioritized threshold targeted at least 0.80 validation recall for paraphrases produced test paraphrase recall 0.7887 and paraphrase F1 0.6268, but test accuracy and macro-F1 fell to 0.5849 and 0.5796. The threshold frontier showed that the requested class-recall constraints could not both be met by moving the threshold alone.

### Logistic decision layer and semantic comparison

The first logistic layer used normalized counts of the 24 observations, HMM likelihood features, per-token likelihood difference, and sequence length (30 features). The macro-F1-tuned model scored 0.6755 accuracy and 0.6658 macro-F1 on test. Its class F1 scores were 0.7228 for non-paraphrases and 0.6088 for paraphrases. The minimum-class-F1 version was more balanced at 0.6391 macro-F1, with class F1 scores 0.6402 and 0.6381.

Adding mean sentence-vector cosine and distance expanded the input to 32 features. Its macro-F1 result, 0.6748 accuracy and 0.6642 macro-F1, was slightly below the 30-feature tuned model. This indicated that those simple pooled static-vector features did not add useful signal in this setup.

These experiments did show that an HMM score can be useful as a feature for a discriminative layer. They did not replace the later V7 HMM as the strongest PAWS model.

### Lexical SVM expert and product-of-experts trial

The lexical branch used a linear SVM with word 1–3-gram TF-IDF and 35 features: TF-IDF cosine; word and lemma n-gram precision, recall, and F1; position and order changes; alignment coverage; dependency changes; subject/object changes; entity, number, relation, negation, date, comparison, modality, and quantifier changes; and sentence-length ratio. `C`, class weighting, and threshold were selected on validation.

The macro-F1 lexical SVM reached test accuracy 0.7448 and macro-F1 0.7413. Its class F1 scores were 0.7712 for non-paraphrases and 0.7114 for paraphrases; confusion matrix `[[3441, 1023], [1019, 2517]]`.

The HMM product-of-experts combined a standardized HMM likelihood-difference score with a weighted standardized lexical SVM score. Its best macro-F1 result was accuracy 0.7394 and macro-F1 0.7368, below the SVM alone. The combination therefore did not improve the tested lexical expert.

### V3 and the Wiki-Swap experiments

V3 replaced the flat sequence with pair-aware events and retained up to 512 learned event symbols (plus an unknown symbol). Five-state HMMs were initialized with Baum–Welch and then discriminatively updated for three epochs. On validation, the discriminative pair-event HMM reached 0.6806 accuracy and 0.6722 macro-F1; its raw threshold-0 test score was 0.6845 accuracy, 0.6764 macro-F1, and 0.7366 ROC-AUC.

Wiki-Swap contributed 30,397 auxiliary training pairs, of which 27,467 were label 0 and 2,930 label 1 (9.6% positive). The first attempt fine-tuned V3 on Wiki-Swap alone. It lowered validation macro-F1 to 0.6438 after one epoch and 0.6186 after three, so it was rejected.

The proper follow-up combined original PAWS training data with label-stratified, nested samples of 25%, 50%, and 100% of Wiki-Swap, while keeping the V3 encoder vocabulary fixed. The best validation candidate used 25% (7,599 Wiki-Swap rows) and reached 0.6811 accuracy / 0.6745 macro-F1, just below V3's validation macro-F1 of 0.6747. This did not justify selecting it, and the test split was not loaded for this experiment.

### V6 pair alignment

V6 changed the event encoding rather than adding auxiliary data. It used the original 49,401 PAWS training pairs and no Wiki-Swap rows. Its 1,024 retained event symbols represented lexical-match type; word order and position displacement; POS/dependency preservation; dependency paths and aligned heads; neighboring aligned context; subject/object and semantic changes; and pair-level word/lemma overlap, coverage, position deviation, and order inversion.

Validation reached 0.7691 accuracy, 0.7663 macro-F1, and 0.8378 ROC-AUC. On the official test split it reached 0.7671 accuracy, 0.7634 macro-F1, and 0.8377 ROC-AUC. Class F1 was 0.7932 for non-paraphrases and 0.7335 for paraphrases.

### V7 pair attention: best HMM

V7 retained pair-alignment events and added deterministic soft-attention summaries. Attention is computed from token similarities; it is **not a learned neural attention layer**. The temperature was 0.15. The sequence includes per-alignment peak attention, normalized attention entropy, mutual-best-match status, same-POS attention mass, expected relative-position shift, attention-weighted similarity, and pair-level mean entropy and mutual-best rate.

The event vocabulary was fit on PAWS train only, with 1,024 retained symbols plus the unknown symbol. The class HMMs used five states, 100 Baum–Welch iterations, seed 42, then three discriminative epochs. Validation selected threshold `0.18644325` by macro-F1. The threshold was fixed before test evaluation.

V7 validation metrics were accuracy 0.8151, macro-F1 0.8118, balanced accuracy 0.8105, and ROC-AUC 0.8837. Full test metrics are in the final HMM table below.

## Vanilla RNN system

### What the RNN does

This is a **vanilla tanh RNN**, not an LSTM or GRU. It embeds each sentence and runs the same recurrent encoder over both sides. The original prototype concatenated the two final hidden states for classification. The stronger implementation compares the pair symmetrically, using sums, absolute differences, and elementwise products so swapping sentence order does not change the decision.

In the best RNN, each direction of a bidirectional encoder creates contextual token states. Cross-attention forms a scaled dot-product similarity matrix between the two sentences, applies softmax weights in both directions, and builds aligned token interactions from each state, its attended counterpart, their absolute difference, and their product. Masked mean and max pooling produce pair representations for the final classifier.

This differs from V7 HMM attention: RNN attention is derived from contextual hidden states and trained end-to-end; HMM attention is a deterministic similarity-based feature encoder whose categorical events are consumed by the HMM.

### RNN experiments

Validation macro-F1 was used for checkpoint/threshold decisions. Test values are shown only for runs with saved official test reports.

| Run | Change | Best validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---:|---:|---:|
| Initial unidirectional 128 | One tanh layer, 128 hidden, dropout 0.3 | 0.6520 | 0.6509 | 0.6453 |
| Unidirectional 128 macro run | Same basic size, separate run and validation-selected threshold | 0.6639 | 0.6735 | 0.6670 |
| Bidirectional 64 | Added both left and right context; no cross-attention | 0.6864 | 0.6666 | 0.6649 |
| Bidirectional 64, clip 0.5 | Lower gradient clipping limit | 0.6841 | Not evaluated | Not evaluated |
| Deep 2-layer 128 | Two recurrent layers | 0.6664 | Not evaluated | Not evaluated |
| Regularized 64 | Smaller model, more dropout and weight decay | 0.6384 | Not evaluated | Not evaluated |
| Regularized 96 | More dropout/embedding dropout and weight decay | 0.6463 | Not evaluated | Not evaluated |
| Bidirectional 64 + cross-attention | Contextual token matching across the sentence pair | **0.7799** | **0.7668** | **0.7637** |

Bidirectionality alone did not improve the test result over the best unidirectional run. The largest validation gain came from cross-sentence attention. The 0.5 clipping run, deeper model, and stronger regularization did not beat that result. The final attention run used gradient clipping at 1.0.

### Best RNN configuration

- Vocabulary: 34,004 tokens, fit on PAWS training text; unknown words map to `UNK`.
- Maximum sequence length: 31 tokens, based on the training length cutoff.
- Embedding: 128 dimensions.
- Recurrent network: one bidirectional vanilla RNN layer, 64 hidden units per direction.
- Cross-attention: bidirectional scaled dot-product attention over contextual token states.
- Dropout: 0.3; embedding dropout 0.
- Batch size 128; learning rate 0.001; weight decay 0.0001; gradient norm clipping 1.0; seed 42.
- Best validation epoch: 8 of 8 requested.
- Decision threshold: `-1.23005116`, selected on validation macro-F1 and held fixed on test.

## Full best-model metrics on PAWS test

Both models below were evaluated on the same 8,000 official test pairs. Labels are `0` = Not Paraphrase and `1` = Paraphrase.

### Aggregate metrics

| Metric | Best HMM: V7 pair attention | Best vanilla RNN: BiRNN + cross-attention |
|---|---:|---:|
| Accuracy | **0.8118** | 0.7668 |
| Macro precision | **0.8113** | 0.7636 |
| Macro recall | **0.8055** | 0.7639 |
| Macro-F1 | **0.8076** | 0.7637 |
| Weighted precision | **0.8116** | 0.7669 |
| Weighted recall | **0.8118** | 0.7668 |
| Weighted F1 | **0.8109** | 0.7668 |
| Balanced accuracy | **0.8055** | 0.7639 |
| ROC-AUC | **0.8818** | 0.8323 |
| Matthews correlation coefficient | **0.6168** | 0.5274 |
| Cohen's kappa | **0.6155** | 0.5274 |
| Error rate | **0.1883** | 0.2333 |

### Per-class metrics

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| V7 HMM | Not Paraphrase (0) | 0.8137 | 0.8593 | 0.8359 | 4,464 |
| V7 HMM | Paraphrase (1) | 0.8089 | 0.7517 | 0.7792 | 3,536 |
| Best RNN | Not Paraphrase (0) | 0.7923 | 0.7888 | 0.7905 | 4,464 |
| Best RNN | Paraphrase (1) | 0.7348 | 0.7390 | 0.7369 | 3,536 |

### Confusion matrices

Rows are gold labels `[0, 1]`; columns are predicted labels `[0, 1]`.

**V7 HMM**

```text
[[3836,  628],
 [ 878, 2658]]
```

**Best RNN**

```text
[[3521,  943],
 [ 923, 2613]]
```

The HMM test threshold was `0.18644325`; the RNN test threshold was `-1.23005116`. These thresholds operate on different score scales and must not be compared numerically. The saved evaluation runs recorded 2.99 seconds for HMM scoring and 4.44 seconds for RNN scoring; these are run-specific measurements, not a controlled speed benchmark.

## How to use both models

The current interface runs the HMM and RNN independently and displays a separate decision from each. This is the best-supported way to use both based on completed experiments: keep V7 as the primary PAWS classifier because it has the stronger held-out PAWS metrics, and use the RNN as an independent comparison model.

No HMM-plus-RNN ensemble or score-fusion model was trained or evaluated. The earlier tested fusion was HMM plus lexical SVM, and it scored below the SVM alone. Therefore, do not average the raw HMM and RNN scores or claim a fusion improvement. A future single combined decision would need score calibration and a stacker/weight search using validation or out-of-fold training scores only, followed by one final untouched test evaluation. Those results do not exist yet.

## Test-set limitation

The V6 and V7 reports state that their test sets were not used for training, tuning, or candidate selection. However, the PAWS test results for several earlier model variants were examined during the broader project, and those comparisons informed subsequent development. The reported V7 test score is the best observed result and its own threshold was validation-selected, but selecting a winner after repeated project-wide test comparisons can bias the apparent best score upward. A strict final scientific estimate would use a fresh untouched test set.

## Main takeaways

1. The biggest HMM gain came from changing the sequence representation: pair alignment, then deterministic pair-attention events. Threshold tuning alone could not fix weak class separation.
2. Word vectors and WordNet improved the early HMM, but the first flat HMM remained well below the later pair-aware model.
3. The first Wiki-Swap-only fine-tune hurt validation performance. Proper joint training did not beat the V3 validation macro-F1, so the final V6/V7 path returned to original PAWS training data and focused on the event encoder.
4. For the vanilla RNN, bidirectionality alone was not enough. Cross-sentence attention over contextual states gave the strongest result; extra depth or heavier regularization did not.
5. Best recorded PAWS model: V7 pair-attention HMM, **0.8118 accuracy / 0.8076 macro-F1**. Best RNN: bidirectional vanilla RNN with cross-attention, **0.7668 / 0.7637**.
