"""Feature extraction module for nail anemia detection."""

from src.features.extractor import FeatureExtractor, extract_features
from src.features.embeddings import (
    save_embeddings,
    load_embeddings,
    EmbeddingDataset,
    precompute_all_embeddings,
)

__all__ = [
    "FeatureExtractor",
    "extract_features",
    "save_embeddings",
    "load_embeddings",
    "EmbeddingDataset",
    "precompute_all_embeddings",
]
