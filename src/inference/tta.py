"""
Test-Time Augmentation (TTA) wrapper for robust inference.

Applies multiple conservative augmentations at inference time
and aggregates predictions for more reliable results.

CRITICAL: TTA transforms must be conservative to preserve the
pallor signal that indicates anemia. Only use brightness/contrast
variations and horizontal flips - NO hue/saturation changes.
"""

from typing import List, Optional, Union
import torch
import torch.nn as nn
from PIL import Image
import numpy as np

from src.preprocessing.transforms import get_tta_transforms


class TTAWrapper:
    """
    Test-Time Augmentation wrapper for improved inference reliability.
    
    Applies multiple transforms to each input image and aggregates
    predictions for more robust results.
    
    Args:
        model: Model with predict_proba() method (takes tensor, returns probability)
        n_augmentations: Number of TTA variants to use (default: 5)
        aggregation: How to combine predictions - 'mean', 'max', or 'gmean'
        device: 'cpu' or 'cuda'
    
    Example:
        >>> model = MyClassifier()
        >>> tta = TTAWrapper(model, n_augmentations=5)
        >>> prob = tta.predict(image)  # Returns aggregated probability
    """
    
    def __init__(
        self,
        model: nn.Module,
        n_augmentations: int = 5,
        aggregation: str = 'mean',
        device: str = 'cpu'
    ):
        self.model = model
        self.n_augmentations = min(n_augmentations, 5)  # Max 5 transforms available
        self.aggregation = aggregation
        self.device = device
        
        # Load transforms from existing get_tta_transforms()
        all_transforms = get_tta_transforms()
        self.transforms = all_transforms[:self.n_augmentations]
        
        if aggregation not in ['mean', 'max', 'gmean']:
            raise ValueError(f"Unknown aggregation: {aggregation}. Use 'mean', 'max', or 'gmean'.")
    
    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        return_all: bool = False
    ) -> Union[float, tuple]:
        """
        Apply TTA and return aggregated probability.
        
        Args:
            image: PIL Image of nail
            return_all: If True, return (aggregated_prob, all_probs)
        
        Returns:
            Aggregated probability (0.0-1.0), or tuple if return_all=True
        """
        probs = []
        
        for transform in self.transforms:
            # Apply transform to get tensor
            tensor = transform(image)
            if tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)  # Add batch dimension
            tensor = tensor.to(self.device)
            
            # Get probability from model
            if hasattr(self.model, 'predict_proba'):
                prob = self.model.predict_proba(tensor)
                if isinstance(prob, torch.Tensor):
                    prob = prob.item()
            else:
                # Fallback: sigmoid of logits
                logits = self.model(tensor)
                prob = torch.sigmoid(logits).item()
            
            probs.append(prob)
        
        # Aggregate predictions
        if self.aggregation == 'mean':
            aggregated = sum(probs) / len(probs)
        elif self.aggregation == 'max':
            # 'max' is conservative for recall - if any TTA says anemic, flag it
            aggregated = max(probs)
        elif self.aggregation == 'gmean':
            # Geometric mean
            probs_clipped = [max(p, 1e-10) for p in probs]  # Avoid log(0)
            aggregated = float(np.exp(np.mean(np.log(probs_clipped))))
        
        if return_all:
            return aggregated, probs
        return aggregated
    
    def __repr__(self) -> str:
        return (
            f"TTAWrapper("
            f"n_augmentations={self.n_augmentations}, "
            f"aggregation='{self.aggregation}', "
            f"device='{self.device}')"
        )
