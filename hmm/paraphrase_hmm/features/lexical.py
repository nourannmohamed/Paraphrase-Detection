"""Token-level lexical relationships."""

from __future__ import annotations

from ..alignment import Alignment, _wordnet_relation
from ..config import FeatureConfig, Observation
from ..preprocessing import TokenInfo


def lexical_observation(left: TokenInfo, right: TokenInfo, config: FeatureConfig | None = None) -> Observation:
    if left.norm == right.norm:
        return Observation.EXACT_MATCH
    if left.lemma == right.lemma:
        return Observation.LEMMA_MATCH
    synonym, antonym = _wordnet_relation(left, right)
    if antonym:
        return Observation.ANTONYM
    if synonym:
        return Observation.SYNONYM
    config = config or FeatureConfig()
    if config.use_embeddings and left.vector is not None and right.vector is not None:
        import numpy as np

        denom = np.linalg.norm(left.vector) * np.linalg.norm(right.vector)
        similarity = float(np.dot(left.vector, right.vector) / denom) if denom else 0.0
        if similarity >= config.semantic_similarity_threshold:
            return Observation.SEMANTIC_SIMILARITY
    return Observation.WORD_SUBSTITUTION


def lexical_observation_for_alignment(alignment: Alignment, left: TokenInfo, right: TokenInfo, config: FeatureConfig | None = None) -> Observation:
    return lexical_observation(left, right, config)
