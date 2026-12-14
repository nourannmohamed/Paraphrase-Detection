"""Command-line prediction helper."""

from __future__ import annotations

import argparse
import json

from .hmm_classifier import HMMParaphraseClassifier
from .logging_utils import configure_logging, get_logger

logger = get_logger("predict")


def predict(sentence1: str, sentence2: str, model_path: str = "models/hmm_v4.pkl") -> dict:
    logger.info("Loading model from %s", model_path)
    logger.info("Scoring custom sentence pair")
    return HMMParaphraseClassifier.load(model_path).predict(sentence1, sentence2, include_viterbi=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sentence1")
    parser.add_argument("sentence2")
    parser.add_argument("--model", default="models/hmm_v4.pkl")
    parser.add_argument("--log-file", default="logs/predict.log", help="Write progress logs to this file")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()
    configure_logging(args.log_file, args.log_level)
    print(json.dumps(predict(args.sentence1, args.sentence2, args.model), indent=2, default=float))


if __name__ == "__main__":
    main()
