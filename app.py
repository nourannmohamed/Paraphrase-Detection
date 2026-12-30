"""Streamlit interface for the PAWS paraphrase models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st
import torch

from models.gru.gru_model import GRUParaphraseModel
from models.rnn.data import load_vocabulary, tokenize
from models.rnn.rnn_model import RNNClassifier


PROJECT_ROOT = Path(__file__).resolve().parent
HMM_ROOT = PROJECT_ROOT / "hmm"
RNN_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "rnn"
    / "checkpoints"
    / "bidirectional64_cross_attention"
    / "best_model.pt"
)
HMM_CHECKPOINT = HMM_ROOT / "models" / "v7_pair_attention_hmm_candidate.pkl"
# The GRU uses the vocabulary it was trained with (dataset/processed/tokenized), not the RNN's.
GRU_CHECKPOINT = PROJECT_ROOT / "models" / "gru" / "gru_model.pt"
GRU_TOKENIZED_DIR = PROJECT_ROOT / "dataset" / "processed" / "tokenized"
# Fine-tuned bert-base-uncased folder (config.json, model.safetensors, tokenizer files).
BERT_CHECKPOINT = PROJECT_ROOT / "models" / "bert" / "best_model"
BERT_MAX_LENGTH = 128  # same limit as training (models/bert/train_bert.py)

if str(HMM_ROOT) not in sys.path:
    sys.path.insert(0, str(HMM_ROOT))

from paraphrase_hmm.hmm_classifier import HMMParaphraseClassifier


def encode_sentence(sentence: str, vocabulary: dict[str, int], max_length: int):
    tokens = tokenize(sentence)[:max_length]
    if not tokens:
        raise ValueError("Enter a sentence with at least one word or punctuation mark.")

    unknown_id = vocabulary["UNK"]
    pad_id = vocabulary["PAD"]
    token_ids = [vocabulary.get(token, unknown_id) for token in tokens]
    token_ids.extend([pad_id] * (max_length - len(token_ids)))
    return (
        torch.tensor([token_ids], dtype=torch.long),
        torch.tensor([len(tokens)], dtype=torch.long),
    )


@st.cache_resource(show_spinner="Loading the RNN checkpoint...")
def load_rnn():
    if not RNN_CHECKPOINT.exists():
        raise FileNotFoundError(f"RNN checkpoint not found: {RNN_CHECKPOINT}")
    checkpoint = torch.load(RNN_CHECKPOINT, map_location="cpu", weights_only=True)
    threshold_info = checkpoint.get("validation_threshold")
    if not threshold_info:
        raise ValueError("RNN checkpoint has no validation-selected threshold")

    model = RNNClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    vocabulary, metadata = load_vocabulary()
    return model, vocabulary, metadata, float(threshold_info["threshold"])


@st.cache_resource(show_spinner="Loading the GRU checkpoint...")
def load_gru():
    if not GRU_CHECKPOINT.exists():
        raise FileNotFoundError(f"GRU checkpoint not found: {GRU_CHECKPOINT}")
    with (GRU_TOKENIZED_DIR / "vocabulary.json").open(encoding="utf-8") as file:
        vocabulary = json.load(file)
    with (GRU_TOKENIZED_DIR / "metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)

    # Same sizes as training (the defaults in GRUParaphraseModel).
    model = GRUParaphraseModel(vocab_size=len(vocabulary), pad_id=vocabulary["PAD"])
    state_dict = torch.load(GRU_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, vocabulary, int(metadata["max_sequence_length"])


def predict_gru(sentence1: str, sentence2: str) -> str:
    model, vocabulary, max_length = load_gru()
    # The GRU finds each sentence's length from the padding, so the lengths are not needed.
    ids1, _ = encode_sentence(sentence1, vocabulary, max_length)
    ids2, _ = encode_sentence(sentence2, vocabulary, max_length)
    with torch.inference_mode():
        logit = model(ids1, ids2)
    # Same rule as training and testing: sigmoid(logit) >= 0.5 means paraphrase.
    return "Paraphrase" if torch.sigmoid(logit).item() >= 0.5 else "Not Paraphrase"


@st.cache_resource(show_spinner="Loading the HMM checkpoint...")
def load_hmm():
    if not HMM_CHECKPOINT.exists():
        raise FileNotFoundError(f"HMM checkpoint not found: {HMM_CHECKPOINT}")
    return HMMParaphraseClassifier.load(HMM_CHECKPOINT)


@st.cache_resource(show_spinner="Loading the BERT checkpoint...")
def load_bert():
    if not (BERT_CHECKPOINT / "model.safetensors").exists():
        raise FileNotFoundError(f"BERT checkpoint not found: {BERT_CHECKPOINT}")
    # Imported here so the other models still work if transformers is not installed.
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BERT_CHECKPOINT)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_CHECKPOINT)
    model.eval()
    return model, tokenizer


def predict_bert(sentence1: str, sentence2: str) -> str:
    model, tokenizer = load_bert()
    # Same input as training: [CLS] sentence1 [SEP] sentence2 [SEP].
    inputs = tokenizer(
        sentence1.strip(),
        sentence2.strip(),
        truncation=True,
        max_length=BERT_MAX_LENGTH,
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = model(**inputs).logits
    # Argmax, as in training and testing: label 1 = Paraphrase.
    return "Paraphrase" if int(logits.argmax(dim=1).item()) == 1 else "Not Paraphrase"


def predict_rnn(sentence1: str, sentence2: str) -> str:
    model, vocabulary, metadata, threshold = load_rnn()
    max_length = int(metadata["max_sequence_length"])
    ids1, length1 = encode_sentence(sentence1, vocabulary, max_length)
    ids2, length2 = encode_sentence(sentence2, vocabulary, max_length)
    with torch.inference_mode():
        logits = model(ids1, length1, ids2, length2)
    score = float((logits[0, 1] - logits[0, 0]).item())
    return "Paraphrase" if score > threshold else "Not Paraphrase"


def predict_hmm(sentence1: str, sentence2: str) -> str:
    result = load_hmm().predict(sentence1, sentence2)
    return result["label"]


def show_result(
    title: str,
    prediction: str | None,
    error: str | None = None,
    placeholder: bool = False,
) -> None:
    st.subheader(title)
    if prediction is not None:
        # A coloured box, like the warning/placeholder boxes in the other cards.
        if prediction == "Paraphrase":
            st.success(f"**{prediction}**")
        else:
            st.error(f"**{prediction}**")
    elif error:
        st.warning(error)
    elif placeholder:
        st.info("Placeholder — this model is not connected yet.")
    else:
        st.caption("Run a comparison to see the prediction.")


def main() -> None:
    st.set_page_config(page_title="PAWS Paraphrase Checker", page_icon="🔎")
    st.title("PAWS Paraphrase Checker")
    st.write("Enter two sentences and compare the predictions from each model.")

    with st.form("paraphrase_form"):
        left, right = st.columns(2)
        with left:
            sentence1 = st.text_area("Sentence 1", height=130)
        with right:
            sentence2 = st.text_area("Sentence 2", height=130)
        submitted = st.form_submit_button(
            "Check paraphrasing", type="primary", use_container_width=True
        )

    predictions: dict[str, str] = {}
    errors: dict[str, str] = {}
    if submitted:
        if not sentence1.strip() or not sentence2.strip():
            st.warning("Please enter both sentences.")
        else:
            st.subheader("Prediction progress")
            predictors = (
                ("RNN", predict_rnn),
                ("HMM", predict_hmm),
                ("GRU", predict_gru),
                ("BERT", predict_bert),
            )
            total = len(predictors)
            progress = st.progress(0, text=f"Starting model checks (0 of {total} complete)")

            for index, (name, predictor) in enumerate(predictors):
                progress.progress(
                    index * 100 // total,
                    text=f"{name} is running ({index} of {total} checks complete)",
                )
                with st.status(
                    f"{name}: loading checkpoint and predicting…",
                    state="running",
                    expanded=True,
                ) as model_status:
                    st.write("The model is processing the sentence pair.")
                    try:
                        predictions[name] = predictor(sentence1, sentence2)
                        model_status.update(
                            label=f"{name}: finished — {predictions[name]}",
                            state="complete",
                            expanded=False,
                        )
                    except Exception as exc:  # keep the other model running
                        errors[name] = str(exc)
                        model_status.update(
                            label=f"{name}: could not complete",
                            state="error",
                            expanded=True,
                        )
                        st.error(str(exc))

                completed = index + 1
                message = (
                    f"All model checks finished ({total} of {total} complete)"
                    if completed == total
                    else f"{name} finished. {predictors[completed][0]} is starting "
                    f"({completed} of {total} complete)"
                )
                progress.progress(completed * 100 // total, text=message)

    st.divider()
    columns = st.columns(5)
    model_names = ("RNN", "HMM", "LSTM", "GRU", "BERT")
    for column, name in zip(columns, model_names):
        with column:
            with st.container(border=True):
                show_result(
                    name,
                    predictions.get(name),
                    errors.get(name),
                    placeholder=name == "LSTM",
                )

    st.caption(
        "RNN, HMM, GRU, and BERT (fine-tuned Transformer) use their saved PAWS checkpoints. "
        "LSTM is a placeholder."
    )
    st.caption("PROJECT DONE BY NOURAN,REETAJ AND ADHAM")


if __name__ == "__main__":
    main()
