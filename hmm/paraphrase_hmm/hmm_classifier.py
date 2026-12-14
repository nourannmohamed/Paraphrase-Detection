"""Two independent categorical HMMs and likelihood-ratio prediction."""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Iterable, Optional

import numpy as np

from .config import HMMConfig, N_OBSERVATIONS, OBSERVATION_NAMES
from .features.encoder import EncodedPair, ObservationEncoder
from .logging_utils import get_logger

logger = get_logger("hmm")


class LoggingConvergenceMonitor:
    """Pickle-friendly hmmlearn monitor that reports every EM iteration."""

    def __init__(self, tol: float, n_iter: int, name: str):
        from hmmlearn.base import ConvergenceMonitor

        self._monitor = ConvergenceMonitor(tol, n_iter, verbose=False)
        self.name = name

    def __getattr__(self, attribute):
        # During pickle unpickling, ``_monitor`` is not populated yet.
        # Avoid recursively calling __getattr__ in that initialization phase.
        monitor = self.__dict__.get("_monitor")
        if monitor is None:
            raise AttributeError(attribute)
        return getattr(monitor, attribute)

    def report(self, log_prob):
        previous = self._monitor.history[-1] if self._monitor.history else None
        self._monitor.report(log_prob)
        delta = float("nan") if previous is None else log_prob - previous
        logger.info(
            "%s | Baum-Welch iteration %d/%d | log_likelihood=%.6f | delta=%+.6f",
            self.name,
            self._monitor.iter,
            self._monitor.n_iter,
            log_prob,
            delta,
        )




def _require_hmmlearn():
    try:
        from hmmlearn.hmm import CategoricalHMM

        return CategoricalHMM
    except ImportError as exc:
        raise ImportError("hmmlearn is required for HMM training. Install requirements.txt first.") from exc


def train_hmm(
    sequences: Iterable[Iterable[int]],
    config: HMMConfig,
    model_name: str = "hmm",
    n_features: int = N_OBSERVATIONS,
):
    CategoricalHMM = _require_hmmlearn()
    arrays = [np.asarray(list(sequence), dtype=np.int64) for sequence in sequences]
    arrays = [array for array in arrays if array.size]
    if not arrays:
        raise ValueError("Cannot train an HMM on zero non-empty sequences")
    lengths = [len(array) for array in arrays]
    X = np.concatenate(arrays).reshape(-1, 1)
    # A tiny smoke fixture cannot identify more states than observations.
    # Full PAWS runs have many more observations, so the requested count is
    # retained there; this guard only makes offline debugging well-defined.
    effective_states = min(config.n_states, max(1, len(X)))
    logger.info("Training categorical HMM: sequences=%d observations=%d requested_states=%d effective_states=%d seed=%d", len(arrays), len(X), config.n_states, effective_states, config.seed)
    def fit_with_prior(prior: float):
        kwargs = dict(n_components=effective_states, n_features=n_features, n_iter=config.n_iter, tol=config.tol, random_state=config.seed, verbose=False)
        try:
            kwargs.update(startprob_prior=prior, transmat_prior=prior, emissionprob_prior=prior)
            candidate = CategoricalHMM(**kwargs)
        except TypeError:
            candidate = CategoricalHMM(**{key: value for key, value in kwargs.items() if key not in {"emissionprob_prior"}})
        candidate.monitor_ = LoggingConvergenceMonitor(candidate.monitor_.tol, candidate.monitor_.n_iter, model_name)
        candidate.fit(X, lengths)
        return candidate

    def stabilize(candidate) -> bool:
        """Apply a tiny probability floor after EM to prevent -inf scores."""
        for attribute in ("startprob_", "transmat_", "emissionprob_"):
            matrix = np.asarray(getattr(candidate, attribute), dtype=float)
            if not np.isfinite(matrix).all():
                return False
            matrix = np.maximum(matrix, 1e-12)
            matrix /= matrix.sum(axis=-1, keepdims=True)
            setattr(candidate, attribute, matrix)
        return True

    model = fit_with_prior(max(config.smoothing, 1e-2))
    # Very small fixtures can still cause a degenerate EM update when the
    # requested prior is tiny. Retry with a proper Dirichlet prior before
    # failing; full PAWS runs use the first fit and remain Baum-Welch models.
    if not stabilize(model):
        logger.warning("HMM fit produced invalid probabilities; retrying with stronger smoothing")
        model = fit_with_prior(max(config.smoothing, 1.0))
        if not stabilize(model):
            raise FloatingPointError("HMM learned NaN or infinite probabilities")
    for matrix in (model.startprob_, model.transmat_, model.emissionprob_):
        if not np.allclose(matrix.sum(axis=-1), 1.0, atol=1e-5):
            raise ValueError("HMM probabilities are not normalized")
    history = getattr(getattr(model, "monitor_", None), "history", [])
    history_values = list(history.values()) if hasattr(history, "values") else list(history)
    final_delta = history_values[-1] - history_values[-2] if len(history_values) > 1 else float("inf")
    converged_by_tolerance = final_delta < config.tol
    logger.info(
        "HMM training complete: iterations=%d final_log_likelihood=%s final_delta=%s converged_by_tolerance=%s reached_iteration_limit=%s",
        len(history_values),
        history_values[-1] if history_values else "n/a",
        final_delta,
        converged_by_tolerance,
        len(history_values) >= config.n_iter,
    )
    return model


@dataclass
class HMMParaphraseClassifier:
    config: HMMConfig = HMMConfig()
    encoder: ObservationEncoder | None = None
    positive_hmm: object | None = None
    negative_hmm: object | None = None
    positive_prior: float = 0.5
    negative_prior: float = 0.5
    classification_threshold: float | None = None
    training_metadata: dict = None

    def __post_init__(self):
        if self.encoder is None:
            self.encoder = ObservationEncoder()
        if self.classification_threshold is None:
            self.classification_threshold = self.config.classification_threshold
        if self.training_metadata is None:
            self.training_metadata = {}

    def fit(self, sequences: list[list[int]], labels: Iterable[int]) -> "HMMParaphraseClassifier":
        labels = np.asarray(list(labels), dtype=int)
        if len(labels) != len(sequences):
            raise ValueError("sequences and labels must have the same length")
        if not set(labels).issubset({0, 1}) or not set(labels):
            raise ValueError("labels must contain at least one binary class")
        positive = [sequence for sequence, label in zip(sequences, labels) if label == 1]
        negative = [sequence for sequence, label in zip(sequences, labels) if label == 0]
        if not positive or not negative:
            raise ValueError("Both classes need at least one non-empty sequence")
        logger.info("Fitting two-class HMM classifier: total=%d positive=%d negative=%d", len(labels), len(positive), len(negative))
        started = perf_counter()
        positive_started = perf_counter()
        n_features = getattr(self.encoder, "n_symbols", N_OBSERVATIONS)
        self.positive_hmm = train_hmm(positive, self.config, model_name="positive_hmm", n_features=n_features)
        positive_duration = perf_counter() - positive_started
        negative_started = perf_counter()
        self.negative_hmm = train_hmm(
            negative,
            HMMConfig(**{**asdict(self.config), "seed": self.config.seed + 1}),
            model_name="negative_hmm",
            n_features=n_features,
        )
        discriminative_history = []
        if self.config.discriminative_epochs > 0:
            from .discriminative import discriminatively_finetune_hmms

            self.positive_hmm, self.negative_hmm, discriminative_history = discriminatively_finetune_hmms(
                self.positive_hmm,
                self.negative_hmm,
                sequences,
                labels,
                self.config,
                class_prior=(len(positive) / len(labels), len(negative) / len(labels)),
            )
        negative_duration = perf_counter() - negative_started
        self.positive_prior = len(positive) / len(labels)
        self.negative_prior = len(negative) / len(labels)
        def monitor_history(model):
            history = getattr(getattr(model, "monitor_", None), "history", [])
            return list(history.values()) if hasattr(history, "values") else list(history)

        history = {"positive": monitor_history(self.positive_hmm), "negative": monitor_history(self.negative_hmm)}
        self.training_metadata = {"duration_seconds": perf_counter() - started, "positive_duration_seconds": positive_duration, "negative_duration_seconds": negative_duration, "n_sequences": len(labels), "history": history, "discriminative_history": discriminative_history, "config": asdict(self.config)}
        logger.info("Two-HMM classifier fit complete in %.2fs; priors positive=%.4f negative=%.4f", self.training_metadata["duration_seconds"], self.positive_prior, self.negative_prior)
        return self

    def fine_tune_discriminatively(
        self,
        sequences: list[list[int]],
        labels: Iterable[int],
        epochs: int | None = None,
        class_balance: bool | None = None,
    ) -> list[dict]:
        """Fine-tune the fitted class HMMs using labeled training sequences."""
        if not self.fitted:
            raise RuntimeError("Fit the classifier before discriminative fine-tuning")
        labels = np.asarray(list(labels), dtype=int)
        if len(labels) != len(sequences):
            raise ValueError("sequences and labels must have the same length")
        if epochs is not None:
            if epochs < 1:
                raise ValueError("epochs must be positive")
            self.config = replace(self.config, discriminative_epochs=epochs)
        if class_balance is not None:
            self.config = replace(
                self.config, discriminative_class_balance=class_balance
            )
        started = perf_counter()
        from .discriminative import discriminatively_finetune_hmms

        self.positive_hmm, self.negative_hmm, history = discriminatively_finetune_hmms(
            self.positive_hmm,
            self.negative_hmm,
            sequences,
            labels,
            self.config,
            class_prior=(self.positive_prior, self.negative_prior),
        )
        self.training_metadata["discriminative_history"] = history
        self.training_metadata["discriminative_duration_seconds"] = perf_counter() - started
        self.training_metadata["config"] = asdict(self.config)
        logger.info(
            "Classifier discriminative fine-tuning complete: epochs=%d duration=%.1fs",
            len(history),
            self.training_metadata["discriminative_duration_seconds"],
        )
        return history

    @property
    def fitted(self) -> bool:
        return self.positive_hmm is not None and self.negative_hmm is not None

    @staticmethod
    def _score(model, sequence: Iterable[int]) -> float:
        values = np.asarray(list(sequence), dtype=np.int64)
        if values.size == 0:
            raise ValueError("Cannot score an empty observation sequence")
        return float(model.score(values.reshape(-1, 1)))

    def predict_sequence(self, sequence: Iterable[int], use_empirical_prior: Optional[bool] = None, include_viterbi: bool = False, classification_threshold: Optional[float] = None) -> dict:
        if not self.fitted:
            raise RuntimeError("Fit the classifier before prediction")
        positive_ll = self._score(self.positive_hmm, sequence)
        negative_ll = self._score(self.negative_hmm, sequence)
        if use_empirical_prior is None:
            use_empirical_prior = self.config.class_prior_mode == "empirical"
        positive_score = positive_ll + (np.log(self.positive_prior) if use_empirical_prior else np.log(0.5))
        negative_score = negative_ll + (np.log(self.negative_prior) if use_empirical_prior else np.log(0.5))
        threshold = getattr(self, "classification_threshold", 0.0) if classification_threshold is None else classification_threshold
        score_difference = float(positive_score - negative_score)
        result = {
            "prediction": int(score_difference > threshold),
            "label": "Paraphrase" if score_difference > threshold else "Not Paraphrase",
            "positive_log_likelihood": positive_ll,
            "negative_log_likelihood": negative_ll,
            "positive_score": float(positive_score),
            "negative_score": float(negative_score),
            "score_difference": score_difference,
            "classification_threshold": float(threshold),
        }
        if include_viterbi:
            values = np.asarray(list(sequence), dtype=np.int64).reshape(-1, 1)
            result["positive_viterbi_states"] = self.positive_hmm.predict(values).tolist()
            result["negative_viterbi_states"] = self.negative_hmm.predict(values).tolist()
        return result

    def predict(self, sentence1: str, sentence2: str, use_empirical_prior: Optional[bool] = None, enabled_ids: Optional[set[int]] = None, include_viterbi: bool = False, classification_threshold: Optional[float] = None) -> dict:
        encoded = self.encoder.encode_texts(sentence1, sentence2, enabled_ids=enabled_ids)
        result = self.predict_sequence(encoded.observation_ids, use_empirical_prior, include_viterbi, classification_threshold)
        result.update({"observations": encoded.observation_ids, "observation_names": encoded.observations, "alignment": [item.to_dict() for item in encoded.alignments], "trace": encoded.trace})
        return result

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle)

    @classmethod
    def load(cls, path: str | Path) -> "HMMParaphraseClassifier":
        with Path(path).open("rb") as handle:
            model = pickle.load(handle)
        if not isinstance(model, cls):
            raise TypeError(f"{path} does not contain {cls.__name__}")
        return model

    def learned_state_summary(self, top_k: int = 5) -> dict:
        if not self.fitted:
            raise RuntimeError("Fit the classifier first")
        result = {}
        for name, model in (("positive", self.positive_hmm), ("negative", self.negative_hmm)):
            result[name] = []
            for index, row in enumerate(model.emissionprob_):
                best = np.argsort(row)[::-1][:top_k]
                names = getattr(self.encoder, "symbol_names", [OBSERVATION_NAMES[i] for i in range(N_OBSERVATIONS)])
                result[name].append({"state": index, "top_observations": [(int(value), names[int(value)], float(row[value])) for value in best]})
        return result

    def learned_parameters(self) -> dict:
        """Return copies of learned distributions for reports and plots."""
        if not self.fitted:
            raise RuntimeError("Fit the classifier first")
        return {
            "positive": {"startprob": self.positive_hmm.startprob_.copy(), "transmat": self.positive_hmm.transmat_.copy(), "emissionprob": self.positive_hmm.emissionprob_.copy()},
            "negative": {"startprob": self.negative_hmm.startprob_.copy(), "transmat": self.negative_hmm.transmat_.copy(), "emissionprob": self.negative_hmm.emissionprob_.copy()},
        }
