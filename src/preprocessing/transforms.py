"""
Transform pipelines for nail anemia detection.

CRITICAL: Anemia detection relies on subtle color differences (pallor).
All augmentations must be CONSERVATIVE to preserve the diagnostic signal.
Avoid aggressive color jitter, grayscale conversion, or random color operations.
"""

from typing import Callable, List, Optional

import torch
from PIL import Image
from torchvision import transforms

from src.config import IMAGE_SIZE


# ImageNet normalization statistics (standard for pre-trained models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(
    image_size: int = IMAGE_SIZE,
    use_color_jitter: bool = True,
    use_hflip: bool = True,
) -> transforms.Compose:
    """
    Get training transforms with CONSERVATIVE augmentations.
    
    IMPORTANT: Color jitter values are intentionally small (0.1) to preserve
    the pallor signal that indicates anemia. Aggressive color augmentation
    could flip labels by making pale nails look pink or vice versa.
    
    Args:
        image_size: Target image size. Defaults to IMAGE_SIZE from config.
        use_color_jitter: Whether to apply color jitter. Defaults to True.
        use_hflip: Whether to apply random horizontal flip. Defaults to True.
    
    Returns:
        Composed transform pipeline for training.
    
    Example:
        >>> transform = get_train_transforms()
        >>> image = Image.open('nail.jpg')
        >>> tensor = transform(image)  # Shape: [3, 224, 224]
    """
    transform_list = [
        transforms.Resize((image_size, image_size), antialias=True),
    ]
    
    if use_hflip:
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
    
    if use_color_jitter:
        # CONSERVATIVE values only! Brightness and contrast limited to 0.1
        # Do NOT use hue or saturation - these destroy pallor signal
        transform_list.append(
            transforms.ColorJitter(brightness=0.1, contrast=0.1)
        )
    
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    
    return transforms.Compose(transform_list)


def get_val_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """
    Get validation/test transforms (no augmentation).
    
    Args:
        image_size: Target image size. Defaults to IMAGE_SIZE from config.
    
    Returns:
        Composed transform pipeline for validation/testing.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_test_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """
    Get test transforms (same as validation).
    
    Args:
        image_size: Target image size. Defaults to IMAGE_SIZE from config.
    
    Returns:
        Composed transform pipeline for testing.
    """
    return get_val_transforms(image_size)


def get_tta_transforms(image_size: int = IMAGE_SIZE) -> List[transforms.Compose]:
    """
    Get list of transforms for test-time augmentation (TTA).
    
    TTA applies multiple augmentations at test time and averages predictions
    for more robust inference. Used to improve reliability on borderline cases.
    
    Returns 5 transforms:
    1. Original (no augmentation)
    2. Horizontal flip
    3. Slight brightness up
    4. Slight brightness down
    5. Horizontal flip + slight contrast
    
    Args:
        image_size: Target image size. Defaults to IMAGE_SIZE from config.
    
    Returns:
        List of 5 transform pipelines for TTA.
    """
    base = [
        transforms.Resize((image_size, image_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    
    return [
        # 1. Original
        transforms.Compose(base),
        
        # 2. Horizontal flip
        transforms.Compose([
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.RandomHorizontalFlip(p=1.0),  # Always flip
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]),
        
        # 3. Slight brightness up
        transforms.Compose([
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ColorJitter(brightness=(1.05, 1.05)),  # Fixed +5% brightness
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]),
        
        # 4. Slight brightness down
        transforms.Compose([
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ColorJitter(brightness=(0.95, 0.95)),  # Fixed -5% brightness
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]),
        
        # 5. Flip + slight contrast
        transforms.Compose([
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ColorJitter(contrast=(1.05, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]),
    ]
