"""
Linear probe classifier for frozen embeddings.

Simple classifier architecture for pre-computed 2048-dim embeddings
from frozen ResNet50 backbone. Designed for small datasets (150 patients)
where complex architectures would overfit.
"""

from typing import Optional

import torch
import torch.nn as nn


class LinearClassifier(nn.Module):
    """
    Linear probe classifier for frozen embeddings.
    
    Architecture:
        input_dim -> hidden_dim -> ReLU -> Dropout -> output_dim
        
    For 2048-dim ResNet50 embeddings:
        - Default: 2048 -> 512 -> 1 (logits output)
        - Simpler: 2048 -> 1 (pure linear probe, set use_hidden=False)
    
    Output is raw logits (not sigmoid) for use with BCEWithLogitsLoss.
    
    Args:
        input_dim: Input embedding dimension (default: 2048 for ResNet50)
        hidden_dim: Hidden layer dimension (default: 512)
        dropout: Dropout probability (default: 0.3)
        use_hidden: If False, use pure linear probe without hidden layer
    
    Example:
        >>> model = LinearClassifier(input_dim=2048, hidden_dim=512)
        >>> embeddings = torch.randn(32, 2048)
        >>> logits = model(embeddings)  # Shape: [32, 1]
        >>> probs = torch.sigmoid(logits)  # Get probabilities
    """
    
    def __init__(
        self,
        input_dim: int = 2048,
        hidden_dim: int = 512,
        dropout: float = 0.3,
        use_hidden: bool = True
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.use_hidden = use_hidden
        
        if use_hidden:
            self.classifier = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1)
            )
        else:
            # Pure linear probe: input_dim -> 1
            self.classifier = nn.Linear(input_dim, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input embeddings [batch_size, input_dim]
        
        Returns:
            Logits [batch_size, 1] (apply sigmoid externally for probabilities)
        """
        return self.classifier(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability predictions.
        
        Args:
            x: Input embeddings [batch_size, input_dim]
        
        Returns:
            Probabilities [batch_size, 1] in range [0, 1]
        """
        logits = self.forward(x)
        return torch.sigmoid(logits)
    
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Get binary predictions.
        
        Args:
            x: Input embeddings [batch_size, input_dim]
            threshold: Classification threshold (default: 0.5)
        
        Returns:
            Binary predictions [batch_size, 1] as {0, 1}
        """
        probs = self.predict_proba(x)
        return (probs >= threshold).float()
    
    def __repr__(self) -> str:
        return (
            f"LinearClassifier("
            f"input_dim={self.input_dim}, "
            f"hidden_dim={self.hidden_dim}, "
            f"dropout={self.dropout}, "
            f"use_hidden={self.use_hidden})"
        )
