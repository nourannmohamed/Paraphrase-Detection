"""Semantic-aware paraphrase detection with class-conditional categorical HMMs."""

from .config import Observation, OBSERVATION_NAMES, FeatureConfig, HMMConfig
from .hmm_classifier import HMMParaphraseClassifier

__all__ = [
    "Observation",
    "OBSERVATION_NAMES",
    "FeatureConfig",
    "HMMConfig",
    "HMMParaphraseClassifier",
]
