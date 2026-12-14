"""Global token alignment using Hungarian assignment with explicit dummies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import FeatureConfig
from .preprocessing import ParsedSentence, TokenInfo


@dataclass(frozen=True)
class Alignment:
    token1: str
    token2: str
    index1: int
    index2: int
    similarity: float
    lemma1: str
    lemma2: str
    pos1: str
    pos2: str
    dependency1: str
    dependency2: str

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=32768)
def _wordnet_relation_cached(lemma1: str, pos1: str, lemma2: str, pos2: str) -> tuple[bool, bool]:
    try:
        from nltk.corpus import wordnet as wn

        def synsets(lemma: str, pos_name: str):
            pos = {"NOUN": wn.NOUN, "VERB": wn.VERB, "ADJ": wn.ADJ, "ADV": wn.ADV}.get(pos_name)
            return wn.synsets(lemma, pos=pos) if pos else wn.synsets(lemma)

        left_sets, right_sets = synsets(lemma1, pos1), synsets(lemma2, pos2)
        if not left_sets or not right_sets:
            return False, False
        right_lemmas = {lemma.name().replace("_", " ").casefold() for syn in right_sets for lemma in syn.lemmas()}
        left_lemmas = {lemma.name().replace("_", " ").casefold() for syn in left_sets for lemma in syn.lemmas()}
        synonym = bool(lemma1 in right_lemmas or lemma2 in left_lemmas or set(left_sets) & set(right_sets))
        antonym = any(ant.name().casefold().replace("_", " ") in right_lemmas for syn in left_sets for lemma in syn.lemmas() for ant in lemma.antonyms())
        return synonym, antonym
    except (ImportError, LookupError):
        return False, False


def _wordnet_relation(left: TokenInfo, right: TokenInfo) -> tuple[bool, bool]:
    return _wordnet_relation_cached(left.lemma, left.pos, right.lemma, right.pos)


def token_similarity(left: TokenInfo, right: TokenInfo, n_left: int, n_right: int) -> float:
    if left.norm == right.norm:
        base = 1.0
    elif left.lemma == right.lemma:
        base = 0.92
    else:
        synonym, antonym = _wordnet_relation(left, right)
        if synonym or antonym:
            base = 0.78
        elif left.vector is not None and right.vector is not None:
            denom = np.linalg.norm(left.vector) * np.linalg.norm(right.vector)
            base = 0.66 * float(np.dot(left.vector, right.vector) / denom) if denom else 0.0
        else:
            base = 0.0
    if left.pos and right.pos:
        base += 0.06 if left.pos == right.pos else (-0.08 if left.pos != "" and right.pos != "" else 0.0)
    # Position is deliberately weak: it breaks ties but cannot defeat lexical evidence.
    position = abs((left.index + 0.5) / max(n_left, 1) - (right.index + 0.5) / max(n_right, 1))
    return float(max(0.0, min(1.0, base + 0.03 * (1.0 - position))))


def build_similarity_matrix(sentence1: ParsedSentence, sentence2: ParsedSentence) -> np.ndarray:
    left, right = sentence1.content_tokens, sentence2.content_tokens
    matrix = np.zeros((len(left), len(right)), dtype=np.float64)
    for i, token1 in enumerate(left):
        for j, token2 in enumerate(right):
            matrix[i, j] = token_similarity(token1, token2, len(left), len(right))
    return matrix


def align_tokens(sentence1: ParsedSentence, sentence2: ParsedSentence, config: FeatureConfig | None = None) -> tuple[list[Alignment], list[TokenInfo], list[TokenInfo], np.ndarray]:
    """Return accepted alignments, unmatched tokens from each side and the score matrix."""
    config = config or FeatureConfig()
    left, right = sentence1.content_tokens, sentence2.content_tokens
    if not left or not right:
        return [], left, right, np.zeros((len(left), len(right)))
    scores = build_similarity_matrix(sentence1, sentence2)
    size = max(len(left), len(right))
    padded = np.zeros((size, size), dtype=np.float64)
    padded[: len(left), : len(right)] = scores
    # Dummies score 1 - threshold, so weak pairs are more cheaply left unmatched.
    dummy_score = config.alignment_threshold
    if len(left) < size:
        padded[len(left):, :] = dummy_score
    if len(right) < size:
        padded[:, len(right):] = dummy_score
    # Stable minuscule tie-breaker makes repeated words deterministic.
    tie = np.fromfunction(lambda i, j: (i * size + j) * 1e-9, padded.shape)
    rows, cols = linear_sum_assignment(-(padded - tie))
    accepted: list[Alignment] = []
    matched_left: set[int] = set()
    matched_right: set[int] = set()
    for row, col in zip(rows, cols):
        if row >= len(left) or col >= len(right):
            continue
        similarity = float(scores[row, col])
        if similarity < config.alignment_threshold:
            continue
        one, two = left[row], right[col]
        # Identical entities are protected from a tempting context-only match.
        if one.ent_type and two.ent_type and one.norm != two.norm and similarity < 0.9:
            continue
        accepted.append(Alignment(one.text, two.text, one.index, two.index, similarity, one.lemma, two.lemma, one.pos, two.pos, one.dep, two.dep))
        matched_left.add(row)
        matched_right.add(col)
    accepted.sort(key=lambda item: (item.index1, item.index2))
    unmatched_left = [token for index, token in enumerate(left) if index not in matched_left]
    unmatched_right = [token for index, token in enumerate(right) if index not in matched_right]
    return accepted, unmatched_left, unmatched_right, scores


def align_phrases(sentence1: ParsedSentence, sentence2: ParsedSentence, alignments: list[Alignment]) -> list[dict]:
    """Align phrase anchors by their aligned token sets and retain phrase order."""
    by_left = {item.index1: item for item in alignments}
    right_by_left = {item.index1: item.index2 for item in alignments}
    result = []
    for phrase1 in sentence1.phrases:
        mapped = [right_by_left[index] for index in phrase1.token_indices if index in right_by_left]
        if not mapped:
            continue
        candidates = [phrase2 for phrase2 in sentence2.phrases if set(mapped) & set(phrase2.token_indices)]
        if not candidates:
            continue
        phrase2 = min(candidates, key=lambda item: (abs(min(mapped) - min(item.token_indices)), item.text))
        result.append({"kind": phrase1.kind, "phrase1": phrase1.text, "phrase2": phrase2.text, "order1": min(phrase1.token_indices), "order2": min(phrase2.token_indices)})
    return result


def alignment_to_dicts(alignments: list[Alignment]) -> list[dict]:
    return [item.to_dict() for item in alignments]
