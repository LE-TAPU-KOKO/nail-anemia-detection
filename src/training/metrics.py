"""
Metrics computation for binary classification.

Provides metrics for training and evaluation:
- accuracy, recall, precision, f2, specificity, auc
- EarlyStopping callback for training

Optimized for the clinical use case where recall (sensitivity) is critical.
"""

from typing import Dict, Optional

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def specificity_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    zero_division: int = 0
) -> float:
    """
    Compute specificity (true negative rate).
    
    Specificity = TN / (TN + FP)
    
    Args:
        y_true: True binary labels
        y_pred: Predicted binary labels
        zero_division: Value to return when denominator is zero
    
    Returns:
        Specificity score in range [0, 1]
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    denominator = tn + fp
    if denominator == 0:
        return float(zero_division)
    
    return tn / denominator


def compute_metrics(
    logits,
    labels,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute classification metrics for binary classification.
    
    Metrics computed:
        - accuracy: Overall correctness
        - recall: True positive rate (sensitivity) - CRITICAL for 100% target
        - precision: Positive predictive value
        - f2: F-beta score with beta=2 (favors recall over precision)
        - specificity: True negative rate
        - auc: ROC-AUC score (requires probability predictions)
    
    Args:
        logits: Raw logits from model [N, 1] or [N], or probabilities (numpy array)
        labels: Binary ground truth labels [N] or [N, 1] (tensor or numpy array)
        threshold: Classification threshold for binary predictions
    
    Returns:
        Dictionary mapping metric names to float values
    
    Example:
        >>> logits = torch.tensor([[2.0], [-1.0], [3.0], [-2.0]])
        >>> labels = torch.tensor([1, 0, 1, 0])
        >>> metrics = compute_metrics(logits, labels)
        >>> print(f"Recall: {metrics['recall']:.4f}")
    """
    # Handle tensor or numpy input
    if isinstance(logits, torch.Tensor):
        if logits.dim() == 2 and logits.shape[1] == 1:
            logits = logits.squeeze(1)
        probs = torch.sigmoid(logits).numpy()
    else:
        # Assume numpy array - could be logits or probs
        probs = np.array(logits)
        if probs.ndim == 2 and probs.shape[1] == 1:
            probs = probs.squeeze(1)
        # If values are outside [0,1], apply sigmoid
        if probs.min() < 0 or probs.max() > 1:
            probs = 1 / (1 + np.exp(-probs))
    
    if isinstance(labels, torch.Tensor):
        if labels.dim() == 2 and labels.shape[1] == 1:
            labels = labels.squeeze(1)
        labels_np = labels.numpy().astype(int)
    else:
        labels_np = np.array(labels)
        # Handle NaN values
        labels_np = np.nan_to_num(labels_np).astype(int)
        if labels_np.ndim == 2 and labels_np.shape[1] == 1:
            labels_np = labels_np.squeeze(1)
    
    preds = (probs >= threshold).astype(int)
    
    # Compute metrics
    metrics = {
        'accuracy': accuracy_score(labels_np, preds),
        'recall': recall_score(labels_np, preds, zero_division=0),
        'precision': precision_score(labels_np, preds, zero_division=0),
        'f2': fbeta_score(labels_np, preds, beta=2, zero_division=0),
        'specificity': specificity_score(labels_np, preds),
    }
    
    # AUC requires at least one positive and one negative sample
    if len(np.unique(labels_np)) > 1:
        metrics['auc'] = roc_auc_score(labels_np, probs)
    else:
        metrics['auc'] = 0.5  # Undefined, return neutral value
    
    return metrics


class EarlyStopping:
    """
    Early stopping callback to prevent overfitting.
    
    Monitors a metric during training and signals to stop when
    the metric stops improving for a given number of epochs.
    
    Args:
        patience: Number of epochs to wait for improvement before stopping
        mode: 'max' for metrics to maximize (e.g., recall, accuracy),
              'min' for metrics to minimize (e.g., loss)
        metric: Name of the metric to monitor (for logging)
        min_delta: Minimum change to qualify as an improvement
    
    Example:
        >>> es = EarlyStopping(patience=10, mode='max', metric='recall')
        >>> for epoch in range(100):
        ...     metrics = train_one_epoch()
        ...     if es(metrics):
        ...         print(f"Early stopping at epoch {epoch}")
        ...         break
    """
    
    def __init__(
        self,
        patience: int = 10,
        mode: str = 'max',
        metric: str = 'recall',
        min_delta: float = 0.0
    ):
        self.patience = patience
        self.mode = mode
        self.metric = metric
        self.min_delta = min_delta
        
        self.best_score: Optional[float] = None
        self.counter = 0
        self.best_metrics: Optional[Dict[str, float]] = None
    
    def __call__(self, metrics: Dict[str, float]) -> bool:
        """
        Check if training should stop.
        
        Args:
            metrics: Dictionary of metric values (must contain self.metric)
        
        Returns:
            True if training should stop, False otherwise
        """
        if self.metric not in metrics:
            raise ValueError(f"Metric '{self.metric}' not found in metrics dict")
        
        score = metrics[self.metric]
        
        # First epoch
        if self.best_score is None:
            self.best_score = score
            self.best_metrics = metrics.copy()
            return False
        
        # Check if improved
        improved = False
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:  # mode == 'min'
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.best_metrics = metrics.copy()
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        
        return False
    
    def reset(self) -> None:
        """Reset early stopping state."""
        self.best_score = None
        self.counter = 0
        self.best_metrics = None
    
    def get_best_score(self) -> Optional[float]:
        """Get the best score observed so far."""
        return self.best_score
    
    def get_best_metrics(self) -> Optional[Dict[str, float]]:
        """Get the metrics dict at the best epoch."""
        return self.best_metrics
    
    def __repr__(self) -> str:
        return (
            f"EarlyStopping("
            f"patience={self.patience}, "
            f"mode='{self.mode}', "
            f"metric='{self.metric}')"
        )
