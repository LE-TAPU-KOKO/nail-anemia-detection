"""
Inference module for nail anemia detection.

Provides:
- TTAWrapper: Test-Time Augmentation for robust predictions
- AnemiaInferencePipeline: Full production inference pipeline
- MedGemmaClient: Integration with MedGemma reasoning engine
"""

from src.inference.tta import TTAWrapper
from src.inference.pipeline import AnemiaInferencePipeline
from src.inference.medgemma import MedGemmaClient

__all__ = ['TTAWrapper', 'AnemiaInferencePipeline', 'MedGemmaClient']
