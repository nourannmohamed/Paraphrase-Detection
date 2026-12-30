# PAWS Paraphrase Checker

The Streamlit app compares two sentences with the saved vanilla RNN, pair-attention HMM, and fine-tuned BERT (Transformer, shown as "BERT"). It displays each model's prediction as **Paraphrase** or **Not Paraphrase**. LSTM and GRU are shown as placeholders.

## Run the app

Install the project and model dependencies, then start Streamlit from the repository root:

```powershell
py -m pip install -r requirements.txt
py -m pip install -r hmm/requirements.txt
py -m pip install -r models/rnn/requirements.txt
py -m pip install streamlit
py -m spacy download en_core_web_md
py -m streamlit run app.py
```

The app expects these checkpoint files to be present locally:

- `models/rnn/checkpoints/bidirectional64_cross_attention/best_model.pt`
- `hmm/models/v7_pair_attention_hmm_candidate.pkl`
- `models/bert/best_model/` (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`), downloaded from the Kaggle training run's output

Checkpoint files are excluded from Git. The RNN vocabulary and metadata remain in `models/rnn/artifacts/`. If a checkpoint is absent, the app shows a model-specific message instead of stopping the other model.

## Predictions

- The RNN uses its saved validation-selected threshold and train-fitted vocabulary.
- The HMM uses the threshold stored in its checkpoint and its saved event vocabulary.
- The Transformer feeds the pair to BERT as `[CLS] sentence1 [SEP] sentence2 [SEP]` (max 128 tokens) and predicts the higher-scoring class, as in training. It needs the `transformers` package.
- Neither model retrains or tunes from the text entered in the app.

**PROJECT DONE BY NOURAN,REETAJ AND ADHAM**
