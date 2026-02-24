"""
Training module for linear probe classifier.

Provides:
- LinearClassifier: Model for frozen embedding classification
- Loss functions: WeightedBCELoss, FocalLoss, RecallFocusedLoss
- Metrics: compute_metrics, EarlyStopping
- Trainer: Training loop with checkpointing
- Ensemble: EnsembleTrainer, EnsembleModel for model aggregation
"""

from src.training.classifier import LinearClassifier
from src.training.losses import WeightedBCELoss, FocalLoss, RecallFocusedLoss
from src.training.metrics import compute_metrics, EarlyStopping
from src.training.trainer import Trainer
from src.training.ensemble import EnsembleTrainer, EnsembleModel

__all__ = [
    'LinearClassifier',
    'WeightedBCELoss',
    'FocalLoss',
    'RecallFocusedLoss',
    'compute_metrics',
    'EarlyStopping',
    'Trainer',
    'EnsembleTrainer',
    'EnsembleModel',
]
