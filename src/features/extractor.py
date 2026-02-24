"""
Feature extraction using frozen pre-trained backbone.

Uses torchvision models (ResNet50) with frozen weights to extract
rich visual features from nail images. This "linear probe" approach
is ideal for small datasets (150 patients) where training from
scratch would cause overfitting.

Output: 2048-dim embeddings from ResNet50 (or 768-dim from ViT)
"""

from typing import List, Optional, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm


class FeatureExtractor:
    """
    Extract features from images using a frozen pre-trained backbone.
    
    Uses ResNet50 by default, which produces 2048-dim embeddings.
    The backbone weights are frozen (no gradient updates) to prevent
    overfitting on the small dataset.
    
    Args:
        model_name: Model architecture to use. Options: 'resnet50', 'resnet101', 'vit_b_16'.
        device: Device to run extraction on. 'cuda' for GPU, 'cpu' for CPU.
        pretrained: Whether to use ImageNet pretrained weights.
    
    Example:
        >>> extractor = FeatureExtractor(model_name='resnet50', device='cuda')
        >>> embedding = extractor.extract(image_tensor)  # [1, 2048]
        >>> print(f"Embedding dim: {extractor.get_embedding_dim()}")
    """
    
    SUPPORTED_MODELS = ['resnet50', 'resnet101', 'resnet34', 'vit_b_16']
    
    def __init__(
        self,
        model_name: str = 'resnet50',
        device: str = 'cuda',
        pretrained: bool = True
    ):
        """Initialize the feature extractor."""
        self.model_name = model_name
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = self._load_model(model_name, pretrained)
        self.model.to(self.device)
        self.model.eval()
        
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Get embedding dimension
        self._embedding_dim = self._get_embedding_dim()
    
    def _load_model(self, model_name: str, pretrained: bool) -> nn.Module:
        """Load the backbone model and remove classification head."""
        weights = 'DEFAULT' if pretrained else None
        
        if model_name == 'resnet50':
            model = models.resnet50(weights=weights)
            # Remove final FC layer, keep avgpool output
            model = nn.Sequential(*list(model.children())[:-1])
        elif model_name == 'resnet101':
            model = models.resnet101(weights=weights)
            model = nn.Sequential(*list(model.children())[:-1])
        elif model_name == 'resnet34':
            model = models.resnet34(weights=weights)
            model = nn.Sequential(*list(model.children())[:-1])
        elif model_name == 'vit_b_16':
            model = models.vit_b_16(weights=weights)
            # ViT has different structure - get encoder output
            model.heads = nn.Identity()
        else:
            raise ValueError(f"Unsupported model: {model_name}. Choose from {self.SUPPORTED_MODELS}")
        
        return model
    
    def _get_embedding_dim(self) -> int:
        """Determine embedding dimension from model."""
        if 'resnet' in self.model_name:
            # ResNet50/101: 2048, ResNet34: 512
            if self.model_name == 'resnet34':
                return 512
            return 2048
        elif 'vit' in self.model_name:
            return 768
        return 2048
    
    def get_embedding_dim(self) -> int:
        """Return the embedding dimension."""
        return self._embedding_dim
    
    @torch.no_grad()
    def extract(self, image: torch.Tensor) -> torch.Tensor:
        """
        Extract embedding from a single image.
        
        Args:
            image: Image tensor of shape [C, H, W] or [1, C, H, W].
                   Should be normalized with ImageNet stats.
        
        Returns:
            Embedding tensor of shape [1, embedding_dim].
        """
        # Ensure batch dimension
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        
        # Extract features
        features = self.model(image)
        
        # Flatten for ResNet (output is [B, C, 1, 1])
        if 'resnet' in self.model_name:
            features = features.flatten(1)
        
        return features.cpu()
    
    @torch.no_grad()
    def extract_batch(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract embeddings from a batch of images.
        
        Args:
            images: Image tensor of shape [B, C, H, W].
        
        Returns:
            Embedding tensor of shape [B, embedding_dim].
        """
        images = images.to(self.device)
        
        # Extract features
        features = self.model(images)
        
        # Flatten for ResNet
        if 'resnet' in self.model_name:
            features = features.flatten(1)
        
        return features.cpu()
    
    def __repr__(self) -> str:
        """String representation."""
        return (
            f"FeatureExtractor("
            f"model={self.model_name}, "
            f"embedding_dim={self._embedding_dim}, "
            f"device={self.device})"
        )


def extract_features(
    dataloader: DataLoader,
    extractor: FeatureExtractor,
    show_progress: bool = True
) -> tuple:
    """
    Extract features from all images in a dataloader.
    
    Args:
        dataloader: DataLoader yielding (image, label, patient_id) or similar.
        extractor: FeatureExtractor instance.
        show_progress: Whether to show progress bar.
    
    Returns:
        Tuple of (embeddings, labels, patient_ids) as numpy arrays.
    
    Example:
        >>> extractor = FeatureExtractor('resnet50', 'cuda')
        >>> embeddings, labels, patient_ids = extract_features(train_loader, extractor)
        >>> print(f"Extracted {len(embeddings)} embeddings of dim {embeddings.shape[1]}")
    """
    all_embeddings = []
    all_labels = []
    all_patient_ids = []
    
    iterator = tqdm(dataloader, desc="Extracting features") if show_progress else dataloader
    
    for batch in iterator:
        # Handle different batch formats
        if isinstance(batch, dict):
            images = batch['image']
            labels = batch['label']
            patient_ids = batch['patient_id']
        elif isinstance(batch, (list, tuple)):
            if len(batch) == 3:
                images, labels, patient_ids = batch
            else:
                images = batch[0]
                labels = batch[1] if len(batch) > 1 else None
                patient_ids = batch[2] if len(batch) > 2 else None
        else:
            images = batch
            labels = None
            patient_ids = None
        
        # Extract features
        embeddings = extractor.extract_batch(images)
        all_embeddings.append(embeddings.numpy())
        
        if labels is not None:
            all_labels.extend(labels if isinstance(labels, list) else labels.tolist())
        if patient_ids is not None:
            all_patient_ids.extend(patient_ids if isinstance(patient_ids, list) else patient_ids.tolist())
    
    import numpy as np
    
    embeddings = np.vstack(all_embeddings)
    labels = np.array(all_labels) if all_labels else None
    patient_ids = np.array(all_patient_ids) if all_patient_ids else None
    
    return embeddings, labels, patient_ids
