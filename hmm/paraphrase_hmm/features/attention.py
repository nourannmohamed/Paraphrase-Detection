"""Deterministic soft cross-sentence attention for HMM event extraction."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..alignment import Alignment, build_similarity_matrix
from ..config import PairAttentionObservation as AttentionObs
from ..preprocessing import ParsedSentence


def _softmax(values: np.ndarray, temperature: float) -> np.ndarray:
    scaled = (values - np.max(values)) / temperature
    weights = np.exp(scaled)
    return weights / weights.sum()


def _normalized_entropy(probabilities: np.ndarray) -> float:
    if len(probabilities) <= 1:
        return 0.0
    positive = probabilities[probabilities > 0]
    return float(-np.sum(positive * np.log(positive)) / np.log(len(probabilities)))


def _three_way(value: float, low: float, high: float, low_obs, mid_obs, high_obs):
    if value < low:
        return low_obs
    if value < high:
        return mid_obs
    return high_obs


def soft_alignment_events(
    sentence1: ParsedSentence,
    sentence2: ParsedSentence,
    alignments: list[Alignment],
    temperature: float = 0.15,
    similarities: Optional[np.ndarray] = None,
) -> tuple[dict[tuple[int, int], dict], list[AttentionObs], dict]:
    """Return soft-attention events for hard-aligned tokens and pair summaries.

    Attention scores come from the same train-independent token similarity used
    by the pair aligner (exact/lemma/WordNet/vector similarity, POS, and a weak
    position prior). Row and column softmaxes create attention in both
    sentence directions. The HMM receives only categorical event symbols.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    left = sentence1.content_tokens
    right = sentence2.content_tokens
    if not left or not right:
        return {}, [AttentionObs.ATTENTION_GLOBAL_ENTROPY_HIGH,
                    AttentionObs.ATTENTION_MUTUAL_RATE_LOW], {
                        "global_entropy": 1.0,
                        "mutual_rate": 0.0,
                        "temperature": temperature,
                    }

    if similarities is None:
        similarities = build_similarity_matrix(sentence1, sentence2)
    row_attention = np.stack([_softmax(row, temperature) for row in similarities])
    column_attention = np.stack(
        [_softmax(similarities[:, column], temperature) for column in range(similarities.shape[1])],
        axis=1,
    )
    left_position = {token.index: index for index, token in enumerate(left)}
    right_position = {token.index: index for index, token in enumerate(right)}
    left_best = row_attention.argmax(axis=1)
    right_best = column_attention.argmax(axis=0)

    events: dict[tuple[int, int], dict] = {}
    mutual_matches = 0
    for alignment in alignments:
        i = left_position.get(alignment.index1)
        j = right_position.get(alignment.index2)
        if i is None or j is None:
            continue
        row = row_attention[i]
        column = column_attention[:, j]
        peak = float((row.max() + column.max()) / 2.0)
        entropy = (_normalized_entropy(row) + _normalized_entropy(column)) / 2.0
        reciprocal = bool(left_best[i] == j and right_best[j] == i)
        mutual_matches += int(reciprocal)

        row_pos_mass = sum(row[k] for k, token in enumerate(right) if left[i].pos == token.pos)
        column_pos_mass = sum(
            column[k] for k, token in enumerate(left) if token.pos == right[j].pos
        )
        pos_mass = float((row_pos_mass + column_pos_mass) / 2.0)

        left_relative = (i + 0.5) / len(left)
        right_relative = (j + 0.5) / len(right)
        row_shift = sum(
            row[k] * abs(left_relative - (k + 0.5) / len(right))
            for k in range(len(right))
        )
        column_shift = sum(
            column[k] * abs((k + 0.5) / len(left) - right_relative)
            for k in range(len(left))
        )
        shift = float((row_shift + column_shift) / 2.0)
        match_quality = float(
            (np.dot(row, similarities[i]) + np.dot(column, similarities[:, j])) / 2.0
        )

        observations = [
            _three_way(
                peak,
                0.45,
                0.75,
                AttentionObs.ATTENTION_PEAK_LOW,
                AttentionObs.ATTENTION_PEAK_MID,
                AttentionObs.ATTENTION_PEAK_HIGH,
            ),
            _three_way(
                entropy,
                0.35,
                0.70,
                AttentionObs.ATTENTION_ENTROPY_LOW,
                AttentionObs.ATTENTION_ENTROPY_MID,
                AttentionObs.ATTENTION_ENTROPY_HIGH,
            ),
            AttentionObs.ATTENTION_MUTUAL_BEST
            if reciprocal
            else AttentionObs.ATTENTION_NOT_MUTUAL_BEST,
            _three_way(
                pos_mass,
                0.40,
                0.75,
                AttentionObs.ATTENTION_POS_MASS_LOW,
                AttentionObs.ATTENTION_POS_MASS_MID,
                AttentionObs.ATTENTION_POS_MASS_HIGH,
            ),
            _three_way(
                shift,
                0.15,
                0.40,
                AttentionObs.ATTENTION_SHIFT_NEAR,
                AttentionObs.ATTENTION_SHIFT_MID,
                AttentionObs.ATTENTION_SHIFT_FAR,
            ),
            _three_way(
                match_quality,
                0.34,
                0.70,
                AttentionObs.ATTENTION_MATCH_QUALITY_LOW,
                AttentionObs.ATTENTION_MATCH_QUALITY_MID,
                AttentionObs.ATTENTION_MATCH_QUALITY_HIGH,
            ),
        ]
        events[(alignment.index1, alignment.index2)] = {
            "observations": observations,
            "trace": {
                "peak_attention": peak,
                "normalized_entropy": float(entropy),
                "mutual_best": reciprocal,
                "same_pos_attention_mass": pos_mass,
                "expected_position_shift": shift,
                "expected_similarity": match_quality,
            },
        }

    all_entropies = [
        *(_normalized_entropy(row) for row in row_attention),
        *(_normalized_entropy(column) for column in column_attention.T),
    ]
    global_entropy = float(np.mean(all_entropies)) if all_entropies else 1.0
    mutual_rate = mutual_matches / len(alignments) if alignments else 0.0
    summary_observations = [
        _three_way(
            global_entropy,
            0.35,
            0.70,
            AttentionObs.ATTENTION_GLOBAL_ENTROPY_LOW,
            AttentionObs.ATTENTION_GLOBAL_ENTROPY_MID,
            AttentionObs.ATTENTION_GLOBAL_ENTROPY_HIGH,
        ),
        _three_way(
            mutual_rate,
            0.34,
            0.70,
            AttentionObs.ATTENTION_MUTUAL_RATE_LOW,
            AttentionObs.ATTENTION_MUTUAL_RATE_MID,
            AttentionObs.ATTENTION_MUTUAL_RATE_HIGH,
        ),
    ]
    return events, summary_observations, {
        "global_entropy": global_entropy,
        "mutual_rate": float(mutual_rate),
        "temperature": float(temperature),
    }
