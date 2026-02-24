"""
Evaluation module for cross-validation and threshold optimization.

Provides:
- ThresholdOptimizer: Find optimal threshold for target recall
- find_threshold_for_recall: Function for threshold selection
- CrossValidator: Patient-level cross-validation
- run_cross_validation: Convenience function for CV pipeline
"""

from src.evaluation.threshold import find_threshold_for_recall, ThresholdOptimizer
from src.evaluation.cross_validation import CrossValidator, run_cross_validation, FoldResult, CVResult

__all__ = [
    'find_threshold_for_recall',
    'ThresholdOptimizer',
    'CrossValidator',
    'run_cross_validation',
    'FoldResult',
    'CVResult',
]
