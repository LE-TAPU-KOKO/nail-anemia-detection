"""
Threshold tuning for recall optimization.

Provides utilities for finding optimal decision thresholds to achieve
target recall (e.g., 100% for clinical use cases where missing positives
is unacceptable).
"""

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import roc_curve, confusion_matrix


def find_threshold_for_recall(
    probs: np.ndarray,
    labels: np.ndarray,
    target_recall: float = 1.0,
    maximize_specificity: bool = True
) -> Tuple[float, Dict]:
    """
    Find decision threshold that achieves target recall.
    
    For 100% recall target:
    - Find threshold that classifies ALL positives correctly (TPR >= target_recall)
    - Among valid thresholds, pick one with best specificity (fewest FPs)
    
    Args:
        probs: Predicted probabilities [N]
        labels: True binary labels [N]
        target_recall: Target true positive rate (default: 1.0 for 100% recall)
        maximize_specificity: If True, among valid thresholds, choose one with
                             highest specificity (default: True)
    
    Returns:
        Tuple of (threshold, info_dict) where info_dict contains:
            - 'recall': Achieved recall at threshold
            - 'specificity': Achieved specificity at threshold
            - 'accuracy': Achieved accuracy at threshold
            - 'precision': Achieved precision at threshold
            - 'f2': F2 score at threshold
    
    Example:
        >>> probs = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
        >>> labels = np.array([0, 0, 0, 1, 1, 1])
        >>> threshold, info = find_threshold_for_recall(probs, labels, target_recall=1.0)
        >>> print(f"Threshold: {threshold:.3f}, Recall: {info['recall']:.2f}")
    """
    # Get ROC curve points
    fpr, tpr, thresholds = roc_curve(labels, probs)
    
    # Find thresholds that achieve target recall
    valid_idx = np.where(tpr >= target_recall)[0]
    
    if len(valid_idx) == 0:
        # Target recall not achievable - return lowest threshold
        # (most permissive, will give highest possible recall)
        best_idx = 0
        threshold = thresholds[0]
    else:
        if maximize_specificity:
            # Among valid thresholds, find one with lowest FPR (highest specificity)
            # FPR = 1 - specificity, so minimize FPR
            best_idx = valid_idx[np.argmin(fpr[valid_idx])]
        else:
            # Just pick the first valid one
            best_idx = valid_idx[0]
        
        threshold = thresholds[best_idx]
    
    # Compute metrics at chosen threshold
    preds = (probs >= threshold).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    
    # F2 score (favors recall)
    f2 = (5 * precision * recall) / (4 * precision + recall) if (4 * precision + recall) > 0 else 0.0
    
    info = {
        'recall': float(recall),
        'specificity': float(specificity),
        'accuracy': float(accuracy),
        'precision': float(precision),
        'f2': float(f2),
        'threshold': float(threshold)
    }
    
    return float(threshold), info


class ThresholdOptimizer:
    """
    Optimize decision threshold for recall-focused metrics.
    
    Clinical use case: Find threshold that guarantees 100% recall
    (zero missed anemic patients) while maximizing specificity.
    
    Args:
        target_recall: Target true positive rate (default: 1.0 for 100%)
    
    Example:
        >>> optimizer = ThresholdOptimizer(target_recall=1.0)
        >>> optimizer.fit(val_probs, val_labels)
        >>> test_preds = optimizer.predict(test_probs)
        >>> print(optimizer.get_report())
    """
    
    def __init__(self, target_recall: float = 1.0):
        self.target_recall = target_recall
        self.best_threshold = 0.5
        self.metrics_at_threshold: Dict = {}
    
    def fit(
        self,
        probs: np.ndarray,
        labels: np.ndarray
    ) -> 'ThresholdOptimizer':
        """
        Find optimal threshold on validation data.
        
        Args:
            probs: Predicted probabilities [N]
            labels: True binary labels [N]
        
        Returns:
            self for method chaining
        """
        self.best_threshold, self.metrics_at_threshold = find_threshold_for_recall(
            probs, labels, target_recall=self.target_recall
        )
        return self
    
    def predict(self, probs: np.ndarray) -> np.ndarray:
        """
        Apply learned threshold to probabilities.
        
        Args:
            probs: Predicted probabilities [N]
        
        Returns:
            Binary predictions [N] as {0, 1}
        """
        return (probs >= self.best_threshold).astype(int)
    
    def get_report(self) -> str:
        """
        Return formatted report of threshold optimization.
        
        Returns:
            Multi-line string with optimization results
        """
        lines = [
            f"Threshold Optimization Report",
            f"=" * 40,
            f"Target Recall: {self.target_recall:.1%}",
            f"Best Threshold: {self.best_threshold:.4f}",
            f"",
            f"Metrics at Optimized Threshold:",
        ]
        
        for metric, value in self.metrics_at_threshold.items():
            if metric != 'threshold':
                lines.append(f"  {metric.capitalize()}: {value:.4f}")
        
        return "\n".join(lines)
    
    def __repr__(self) -> str:
        return f"ThresholdOptimizer(target_recall={self.target_recall}, threshold={self.best_threshold:.4f})"
