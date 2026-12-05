"""Configuration for the LSTM model."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOKENIZED_DATA_DIR = PROJECT_ROOT / "dataset" / "processed" / "tokenized"
RESULTS_DIR = PROJECT_ROOT / "models" / "lstm" / "results"
BASELINE_DIR = RESULTS_DIR / "baseline"
IMPROVED_DIR = RESULTS_DIR / "improved"


def experiment_directory(experiment_name):
    return RESULTS_DIR / experiment_name


def checkpoint_directory(experiment_name):
    return experiment_directory(experiment_name) / "checkpoints"


def plots_directory(experiment_name):
    return experiment_directory(experiment_name) / "plots"

TRAIN_DATA_PATH = TOKENIZED_DATA_DIR / "train.csv"
VALIDATION_DATA_PATH = TOKENIZED_DATA_DIR / "validation.csv"
TEST_DATA_PATH = TOKENIZED_DATA_DIR / "test.csv"
VOCABULARY_PATH = TOKENIZED_DATA_DIR / "vocabulary.json"
METADATA_PATH = TOKENIZED_DATA_DIR / "metadata.json"

EMBEDDING_DIMENSION = 96
HIDDEN_DIMENSION = 96
LSTM_LAYERS = 1
DROPOUT = 0.35
BATCH_SIZE = 128
LEARNING_RATE = 0.0007
WEIGHT_DECAY = 0.0001
LR_PATIENCE = 1
LR_FACTOR = 0.5
EARLY_STOPPING_PATIENCE = 2
MIN_DELTA = 0.0005
EPOCHS = 10
RANDOM_SEED = 42

PAD_ID = 0
UNK_ID = 1
MAX_SEQUENCE_LENGTH = 31
NUM_CLASSES = 2
NUM_WORKERS = 0
