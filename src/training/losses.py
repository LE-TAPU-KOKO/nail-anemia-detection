"""
Loss functions for anemia detection training.

Provides three loss functions optimized for high recall:
1. WeightedBCELoss: Standard weighted binary cross-entropy
2. FocalLoss: Focuses on hard-to-classify examples
3. RecallFocusedLoss: Asymmetric loss that penalizes false negatives more heavily

All losses use BCEWithLogitsLoss internally for numerical stability.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCELoss(nn.Module):
    """
    Weighted binary cross-entropy loss for recall optimization.
    
    Applies higher weight to positive class to encourage the model
    to predict more positives, improving recall at the cost of
    some precision.
    
    Args:
        pos_weight: Weight for positive class (default: 5.0).
                    Higher values = more recall focus.
    
    Example:
        >>> loss_fn = WeightedBCELoss(pos_weight=5.0)
        >>> logits = torch.randn(4, 1)
        >>> targets = torch.randint(0, 2, (4, 1)).float()
        >>> loss = loss_fn(logits, targets)
    """
    
    def __init__(self, pos_weight: float = 5.0):
        super().__init__()
        self.pos_weight = pos_weight
        # Register as buffer so it moves with the model to GPU
        self.register_buffer(
            'pos_weight_tensor',
            torch.tensor([pos_weight])
        )
    
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute weighted BCE loss.
        
        Args:
            logits: Raw logits [batch_size, 1] or [batch_size]
            targets: Binary targets [batch_size, 1] or [batch_size]
        
        Returns:
            Scalar loss value
        """
        # Ensure correct shapes
        if logits.dim() == 1:
            logits = logits.unsqueeze(1)
        if targets.dim() == 1:
            targets = targets.unsqueeze(1)
        
        return F.binary_cross_entropy_with_logits(
            logits,
            targets.float(),
            pos_weight=self.pos_weight_tensor,
            reduction='mean'
        )
    
    def __repr__(self) -> str:
        return f"WeightedBCELoss(pos_weight={self.pos_weight})"


class FocalLoss(nn.Module):
    """
    Focal loss for hard example mining.
    
    Reduces loss for well-classified examples and focuses on
    hard-to-classify cases. Useful when there's class imbalance
    and you want the model to focus on difficult samples.
    
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: Weighting factor for positive class (default: 0.25)
        gamma: Focusing parameter (default: 2.0). Higher gamma = 
               more focus on hard examples.
    
    Example:
        >>> loss_fn = FocalLoss(alpha=0.25, gamma=2.0)
        >>> logits = torch.randn(4, 1)
        >>> targets = torch.randint(0, 2, (4, 1)).float()
        >>> loss = loss_fn(logits, targets)
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            logits: Raw logits [batch_size, 1] or [batch_size]
            targets: Binary targets [batch_size, 1] or [batch_size]
        
        Returns:
            Scalar loss value
        """
        # Ensure correct shapes
        if logits.dim() == 1:
            logits = logits.unsqueeze(1)
        if targets.dim() == 1:
            targets = targets.unsqueeze(1)
        
        targets = targets.float()
        
        # Compute BCE without reduction
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )
        
        # Compute p_t (probability of true class)
        probs = torch.sigmoid(logits)
        p_t = torch.where(targets == 1, probs, 1 - probs)
        
        # Compute focal weight
        focal_weight = (1 - p_t) ** self.gamma
        
        # Apply alpha weighting
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        
        # Final focal loss
        focal_loss = alpha_t * focal_weight * bce
        
        return focal_loss.mean()
    
    def __repr__(self) -> str:
        return f"FocalLoss(alpha={self.alpha}, gamma={self.gamma})"


class RecallFocusedLoss(nn.Module):
    """
    Asymmetric loss that penalizes false negatives more heavily.
    
    Combines focal loss concepts with asymmetric weighting to
    achieve very high recall (near 100%) while maintaining
    reasonable precision.
    
    This loss is designed for the clinical use case where missing
    an anemic patient (false negative) is much worse than
    incorrectly flagging a healthy patient (false positive).
    
    Args:
        pos_weight: Weight for positive class in BCE term (default: 10.0)
        gamma: Focusing parameter for positive samples (default: 2.0)
    
    Example:
        >>> loss_fn = RecallFocusedLoss(pos_weight=10.0, gamma=2.0)
        >>> logits = torch.randn(4, 1)
        >>> targets = torch.randint(0, 2, (4, 1)).float()
        >>> loss = loss_fn(logits, targets)
    """
    
    def __init__(self, pos_weight: float = 10.0, gamma: float = 2.0):
        super().__init__()
        self.pos_weight = pos_weight
        self.gamma = gamma
        # Register as buffer so it moves with the model to GPU
        self.register_buffer(
            'pos_weight_tensor',
            torch.tensor([pos_weight])
        )
    
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute recall-focused loss.
        
        Args:
            logits: Raw logits [batch_size, 1] or [batch_size]
            targets: Binary targets [batch_size, 1] or [batch_size]
        
        Returns:
            Scalar loss value
        """
        # Ensure correct shapes
        if logits.dim() == 1:
            logits = logits.unsqueeze(1)
        if targets.dim() == 1:
            targets = targets.unsqueeze(1)
        
        targets = targets.float()
        
        # Compute probabilities
        probs = torch.sigmoid(logits)
        
        # Compute p_t
        p_t = torch.where(targets == 1, probs, 1 - probs)
        
        # Asymmetric focal weight: higher for FN, lower for FP
        # For positives (target=1): (1 - p_t)^gamma when p_t is low (FN case)
        # For negatives (target=0): (1 - p_t)^0.5 when p_t is low (TN case)
        focal_weight = torch.where(
            targets == 1,
            (1 - p_t) ** self.gamma,      # Full focal for FN
            (1 - p_t) ** 0.5              # Reduced focal for FP
        )
        
        # Weighted BCE
        bce = F.binary_cross_entropy_with_logits(
            logits, targets,
            pos_weight=self.pos_weight_tensor,
            reduction='none'
        )
        
        # Combine
        loss = focal_weight * bce
        
        return loss.mean()
    
    def __repr__(self) -> str:
        return f"RecallFocusedLoss(pos_weight={self.pos_weight}, gamma={self.gamma})"


def get_loss_function(
    loss_type: str,
    pos_weight: float = 5.0,
    alpha: float = 0.25,
    gamma: float = 2.0
) -> nn.Module:
    """
    Factory function to create loss functions by name.
    
    Args:
        loss_type: One of 'weighted_bce', 'focal', 'recall_focused'
        pos_weight: Positive class weight for weighted_bce and recall_focused
        alpha: Alpha parameter for focal loss
        gamma: Gamma parameter for focal and recall_focused losses
    
    Returns:
        Loss function module
    
    Raises:
        ValueError: If loss_type is not recognized
    """
    loss_type = loss_type.lower()
    
    if loss_type == 'weighted_bce':
        return WeightedBCELoss(pos_weight=pos_weight)
    elif loss_type == 'focal':
        return FocalLoss(alpha=alpha, gamma=gamma)
    elif loss_type == 'recall_focused':
        return RecallFocusedLoss(pos_weight=pos_weight, gamma=gamma)
    else:
        raise ValueError(
            f"Unknown loss type: {loss_type}. "
            f"Choose from: weighted_bce, focal, recall_focused"
        )
