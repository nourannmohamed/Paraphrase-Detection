"""Small, serializable configuration objects used throughout the project."""

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Optional, Tuple


class Observation(IntEnum):
    EXACT_MATCH = 0
    LEMMA_MATCH = 1
    SYNONYM = 2
    ANTONYM = 3
    SEMANTIC_SIMILARITY = 4
    WORD_SUBSTITUTION = 5
    INSERTION = 6
    DELETION = 7
    WORD_REORDERED = 8
    PHRASE_REORDERED = 9
    SUBJECT_CHANGED = 10
    OBJECT_CHANGED = 11
    ROLE_PRESERVED = 12
    ROLE_CHANGED = 13
    VOICE_CHANGED = 14
    RELATION_CHANGED = 15
    NEGATION_CHANGED = 16
    NUMBER_CHANGED = 17
    DATE_CHANGED = 18
    ENTITY_CHANGED = 19
    COMPARISON_CHANGED = 20
    MODALITY_CHANGED = 21
    TENSE_CHANGED = 22
    QUANTIFIER_CHANGED = 23


class PairAlignmentObservation(IntEnum):
    """Additional categorical signals exclusive to the pair-alignment encoder."""

    ALIGN_POS_PRESERVED = 24
    ALIGN_POS_CHANGED = 25
    ALIGN_DEP_PRESERVED = 26
    ALIGN_DEP_CHANGED = 27
    ALIGN_PATH_PRESERVED = 28
    ALIGN_PATH_CHANGED = 29
    ALIGN_HEADS_MATCH = 30
    ALIGN_HEADS_DIFFER = 31
    ALIGN_PREV_CONTEXT_MATCH = 32
    ALIGN_PREV_CONTEXT_DIFFERS = 33
    ALIGN_NEXT_CONTEXT_MATCH = 34
    ALIGN_NEXT_CONTEXT_DIFFERS = 35
    ALIGN_POSITION_NEAR = 36
    ALIGN_POSITION_MID = 37
    ALIGN_POSITION_FAR = 38
    PAIR_WORD_UNIGRAM_LOW = 39
    PAIR_WORD_UNIGRAM_MID = 40
    PAIR_WORD_UNIGRAM_HIGH = 41
    PAIR_WORD_BIGRAM_LOW = 42
    PAIR_WORD_BIGRAM_MID = 43
    PAIR_WORD_BIGRAM_HIGH = 44
    PAIR_LEMMA_BIGRAM_LOW = 45
    PAIR_LEMMA_BIGRAM_MID = 46
    PAIR_LEMMA_BIGRAM_HIGH = 47
    PAIR_ALIGNMENT_COVERAGE_LOW = 48
    PAIR_ALIGNMENT_COVERAGE_MID = 49
    PAIR_ALIGNMENT_COVERAGE_HIGH = 50
    PAIR_POSITION_DEVIATION_LOW = 51
    PAIR_POSITION_DEVIATION_MID = 52
    PAIR_POSITION_DEVIATION_HIGH = 53
    PAIR_ORDER_INVERSION_LOW = 54
    PAIR_ORDER_INVERSION_MID = 55
    PAIR_ORDER_INVERSION_HIGH = 56


class PairAttentionObservation(IntEnum):
    """Categorical summaries of soft cross-sentence token attention."""

    ATTENTION_PEAK_LOW = 57
    ATTENTION_PEAK_MID = 58
    ATTENTION_PEAK_HIGH = 59
    ATTENTION_ENTROPY_LOW = 60
    ATTENTION_ENTROPY_MID = 61
    ATTENTION_ENTROPY_HIGH = 62
    ATTENTION_MUTUAL_BEST = 63
    ATTENTION_NOT_MUTUAL_BEST = 64
    ATTENTION_POS_MASS_LOW = 65
    ATTENTION_POS_MASS_MID = 66
    ATTENTION_POS_MASS_HIGH = 67
    ATTENTION_SHIFT_NEAR = 68
    ATTENTION_SHIFT_MID = 69
    ATTENTION_SHIFT_FAR = 70
    ATTENTION_MATCH_QUALITY_LOW = 71
    ATTENTION_MATCH_QUALITY_MID = 72
    ATTENTION_MATCH_QUALITY_HIGH = 73
    ATTENTION_GLOBAL_ENTROPY_LOW = 74
    ATTENTION_GLOBAL_ENTROPY_MID = 75
    ATTENTION_GLOBAL_ENTROPY_HIGH = 76
    ATTENTION_MUTUAL_RATE_LOW = 77
    ATTENTION_MUTUAL_RATE_MID = 78
    ATTENTION_MUTUAL_RATE_HIGH = 79


OBSERVATION_NAMES = {item.value: item.name for item in Observation}
PAIR_ALIGNMENT_OBSERVATION_NAMES = {
    item.value: item.name for item in PairAlignmentObservation
}
PAIR_ATTENTION_OBSERVATION_NAMES = {
    item.value: item.name for item in PairAttentionObservation
}
ALL_OBSERVATION_NAMES = (
    OBSERVATION_NAMES
    | PAIR_ALIGNMENT_OBSERVATION_NAMES
    | PAIR_ATTENTION_OBSERVATION_NAMES
)
N_OBSERVATIONS = len(Observation)
N_PAIR_ALIGNMENT_OBSERVATIONS = max(PAIR_ALIGNMENT_OBSERVATION_NAMES) + 1
N_PAIR_ATTENTION_OBSERVATIONS = max(ALL_OBSERVATION_NAMES) + 1


@dataclass(frozen=True)
class FeatureConfig:
    """Thresholds and switches for deterministic feature extraction."""

    alignment_threshold: float = 0.34
    semantic_similarity_threshold: float = 0.67
    use_embeddings: bool = True
    include_punctuation: bool = False
    batch_size: int = 64
    max_sentence_cache: Optional[int] = None


@dataclass(frozen=True)
class HMMConfig:
    n_states: int = 5
    n_iter: int = 100
    tol: float = 1e-3
    seed: int = 42
    class_prior_mode: str = "equal"
    # Dirichlet priors keep rarely observed categorical symbols finite,
    # especially in the small smoke fixtures used by the unit tests.
    smoothing: float = 1.0
    # Applied to positive_score - negative_score at prediction time.
    # Zero means the default equal-likelihood decision boundary.
    classification_threshold: float = 0.0
    # Optional conditional-likelihood fine-tuning after Baum-Welch. Keep zero
    # for the historical generative HMM; new experiments opt in explicitly.
    discriminative_epochs: int = 0
    discriminative_batch_size: int = 256
    discriminative_learning_rate: float = 0.01
    discriminative_regularization: float = 0.01
    # Optional inverse-frequency weighting, useful for auxiliary sets with
    # a label balance that differs from the official PAWS train split.
    discriminative_class_balance: bool = False


@dataclass(frozen=True)
class ProjectPaths:
    root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def results(self) -> Path:
        return self.root / "results"


DEFAULT_PATHS = ProjectPaths()
DEFAULT_SEEDS: Tuple[int, ...] = (42, 123, 456)
