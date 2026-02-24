"""Nail Anemia Detection - Configuration module."""

# Data paths
DATA_DIR = "data/"
METADATA_PATH = "data/metadata.csv"
IMAGE_DIR = "data/raw/"

# Random seed for reproducibility
RANDOM_SEED = 42

# Split configuration
TEST_SIZE = 0.2  # Fraction for hold-out test set
N_SPLITS = 5  # Number of CV folds

# Model configuration
IMAGE_SIZE = 224
BATCH_SIZE = 32

# Label mapping
LABEL_MAP = {"normal": 0, "anemic": 1}
LABEL_NAMES = {0: "normal", 1: "anemic"}
