"""Conditional-likelihood fine-tuning for a pair of categorical HMMs."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from .config import HMMConfig
from .logging_utils import get_logger

logger = get_logger("discriminative")


def _as_log_parameter(torch, probabilities: np.ndarray):
    values = torch.as_tensor(np.asarray(probabilities), dtype=torch.float32).clamp_min(1e-12)
    return torch.nn.Parameter(values.log())


def _forward_log_likelihoods(torch, sequences, log_start, log_transition, log_emission):
    """Compute batched categorical-HMM likelihoods for variable-length rows."""
    lengths = torch.as_tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    width = int(lengths.max().item())
    padded = torch.zeros((len(sequences), width), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        padded[row, : len(sequence)] = torch.as_tensor(sequence, dtype=torch.long)

    alpha = log_start.unsqueeze(0) + log_emission[:, padded[:, 0]].transpose(0, 1)
    for position in range(1, width):
        next_alpha = torch.logsumexp(
            alpha.unsqueeze(2) + log_transition.unsqueeze(0), dim=1
        ) + log_emission[:, padded[:, position]].transpose(0, 1)
        alpha = torch.where((lengths > position).unsqueeze(1), next_alpha, alpha)
    return torch.logsumexp(alpha, dim=1)


def _conditional_scores(torch, sequences, positive_parameters, negative_parameters):
    positive = _forward_log_likelihoods(torch, sequences, *positive_parameters)
    negative = _forward_log_likelihoods(torch, sequences, *negative_parameters)
    return positive - negative


def discriminatively_finetune_hmms(
    positive_hmm,
    negative_hmm,
    sequences,
    labels,
    config: HMMConfig,
    class_prior: tuple[float, float] = (0.5, 0.5),
):
    """Tune Baum-Welch HMM probabilities by binary conditional likelihood.

    The two HMMs remain the predictor. Adam updates their start, transition,
    and emission distributions to minimize the class-conditional cross-entropy,
    with a KL penalty that keeps the parameters near their Baum-Welch values.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for discriminative HMM fine-tuning; install requirements.txt"
        ) from exc

    sequences = [np.asarray(sequence, dtype=np.int64).tolist() for sequence in sequences]
    labels = np.asarray(list(labels), dtype=np.float32)
    if len(sequences) != len(labels):
        raise ValueError("sequences and labels must have the same length")
    keep = [index for index, sequence in enumerate(sequences) if sequence]
    sequences = [sequences[index] for index in keep]
    labels = labels[keep]
    if not sequences or set(labels.tolist()) != {0.0, 1.0}:
        raise ValueError("Discriminative fine-tuning requires non-empty sequences from both classes")
    class_weights = None
    if config.discriminative_class_balance:
        positive_count = int(np.sum(labels == 1))
        negative_count = int(np.sum(labels == 0))
        class_weights = {
            0: len(labels) / (2.0 * negative_count),
            1: len(labels) / (2.0 * positive_count),
        }
    if config.discriminative_epochs < 1:
        return positive_hmm, negative_hmm, []

    torch.set_num_threads(max(1, min(torch.get_num_threads(), 4)))
    torch.manual_seed(config.seed)
    positive_parameters = [
        _as_log_parameter(torch, positive_hmm.startprob_),
        _as_log_parameter(torch, positive_hmm.transmat_),
        _as_log_parameter(torch, positive_hmm.emissionprob_),
    ]
    negative_parameters = [
        _as_log_parameter(torch, negative_hmm.startprob_),
        _as_log_parameter(torch, negative_hmm.transmat_),
        _as_log_parameter(torch, negative_hmm.emissionprob_),
    ]
    parameters = positive_parameters + negative_parameters
    initial_probabilities = [
        parameter.detach().softmax(dim=-1) for parameter in parameters
    ]
    optimizer = torch.optim.Adam(parameters, lr=config.discriminative_learning_rate)
    prior_offset = 0.0
    if config.class_prior_mode == "empirical":
        positive_prior, negative_prior = class_prior
        prior_offset = float(np.log(positive_prior) - np.log(negative_prior))

    rng = np.random.default_rng(config.seed)
    history = []
    logger.info(
        "Starting discriminative HMM fine-tuning: sequences=%d states=%d symbols=%d epochs=%d batch_size=%d lr=%g kl=%g",
        len(sequences),
        positive_hmm.n_components,
        positive_hmm.n_features,
        config.discriminative_epochs,
        config.discriminative_batch_size,
        config.discriminative_learning_rate,
        config.discriminative_regularization,
    )
    started = perf_counter()
    for epoch in range(config.discriminative_epochs):
        epoch_started = perf_counter()
        order = rng.permutation(len(sequences))
        total_loss = 0.0
        total_correct = 0
        seen = 0
        batch_count = (len(order) + config.discriminative_batch_size - 1) // config.discriminative_batch_size
        for batch_number, start in enumerate(range(0, len(order), config.discriminative_batch_size), start=1):
            indices = order[start : start + config.discriminative_batch_size]
            batch_sequences = [sequences[index] for index in indices]
            batch_labels = torch.as_tensor(labels[indices], dtype=torch.float32)
            log_positive = [torch.log_softmax(parameter, dim=-1) for parameter in positive_parameters]
            log_negative = [torch.log_softmax(parameter, dim=-1) for parameter in negative_parameters]
            logits = _conditional_scores(torch, batch_sequences, log_positive, log_negative) + prior_offset
            per_sequence_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, batch_labels, reduction="none"
            )
            if class_weights is None:
                loss = per_sequence_loss.mean()
            else:
                sample_weights = torch.where(
                    batch_labels > 0.5,
                    torch.as_tensor(class_weights[1], dtype=torch.float32),
                    torch.as_tensor(class_weights[0], dtype=torch.float32),
                )
                loss = (per_sequence_loss * sample_weights).sum() / sample_weights.sum()

            kl_penalty = torch.zeros((), dtype=torch.float32)
            for parameter, initial in zip(parameters, initial_probabilities):
                current_log = torch.log_softmax(parameter, dim=-1)
                kl = initial * (initial.clamp_min(1e-12).log() - current_log)
                if kl.ndim > 1:
                    kl = kl.sum(dim=-1).mean()
                else:
                    kl = kl.sum()
                kl_penalty = kl_penalty + kl
            loss = loss + config.discriminative_regularization * kl_penalty

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
            optimizer.step()

            count = len(indices)
            total_loss += float(loss.detach()) * count
            total_correct += int(((logits.detach() > 0).to(torch.int64) == batch_labels.to(torch.int64)).sum())
            seen += count
            if batch_number == 1 or batch_number % 50 == 0 or batch_number == batch_count:
                logger.info(
                    "Discriminative epoch %d/%d progress: batch %d/%d (%d/%d sequences)",
                    epoch + 1,
                    config.discriminative_epochs,
                    batch_number,
                    batch_count,
                    seen,
                    len(sequences),
                )

        epoch_result = {
            "epoch": epoch + 1,
            "mean_objective": total_loss / max(seen, 1),
            "training_accuracy": total_correct / max(seen, 1),
            "duration_seconds": perf_counter() - epoch_started,
        }
        history.append(epoch_result)
        logger.info(
            "Discriminative epoch %d/%d complete: objective=%.6f train_accuracy=%.4f duration=%.1fs",
            epoch + 1,
            config.discriminative_epochs,
            epoch_result["mean_objective"],
            epoch_result["training_accuracy"],
            epoch_result["duration_seconds"],
        )

    for hmm, hmm_parameters in (
        (positive_hmm, positive_parameters),
        (negative_hmm, negative_parameters),
    ):
        start, transition, emission = [
            torch.softmax(parameter.detach(), dim=-1).cpu().numpy()
            for parameter in hmm_parameters
        ]
        hmm.startprob_ = start / start.sum()
        hmm.transmat_ = transition / transition.sum(axis=1, keepdims=True)
        hmm.emissionprob_ = emission / emission.sum(axis=1, keepdims=True)

    logger.info(
        "Discriminative HMM fine-tuning complete: epochs=%d duration=%.1fs",
        len(history),
        perf_counter() - started,
    )
    return positive_hmm, negative_hmm, history
