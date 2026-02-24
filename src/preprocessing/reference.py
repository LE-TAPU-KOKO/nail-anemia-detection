"""
Reference image computation for color harmonization.

Creates a "median normal nail" reference from the dataset for color
standardization. This self-referenced approach ensures harmonization
uses the actual lighting/device conditions from the collected data.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image


def create_reference_image(
    normal_images: List[np.ndarray],
    sample_size: int = 30,
    target_size: Tuple[int, int] = (224, 224)
) -> np.ndarray:
    """
    Create reference image from median of normal nail images.
    
    The reference image represents the "standard" nail color for the dataset,
    computed from confirmed non-anemic patients. Used as the target for
    color harmonization across different capture devices.
    
    Why median?
    - Robust to outliers (unusual lighting, artifacts)
    - Preserves representative color characteristics
    
    Why LAB color space?
    - Perceptually uniform
    - Separates lightness (L) from color (A, B)
    - Critical for pallor detection
    
    Args:
        normal_images: List of RGB images from confirmed non-anemic patients.
            Can be different sizes - will be resized to target_size.
        sample_size: Maximum number of images to use. If more provided,
            randomly samples this many. Default 30.
        target_size: Size to resize images before computing median.
            Default (224, 224).
    
    Returns:
        Reference image in RGB format (target_size).
    
    Example:
        >>> normal_imgs = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) 
        ...                for p in normal_paths]
        >>> reference = create_reference_image(normal_imgs)
        >>> harmonizer = NailColorHarmonizer(reference)
    """
    if not normal_images:
        raise ValueError("normal_images list cannot be empty")
    
    # Sample if too many images
    if len(normal_images) > sample_size:
        indices = np.random.choice(len(normal_images), sample_size, replace=False)
        images = [normal_images[i] for i in indices]
    else:
        images = normal_images
    
    # Resize all images and convert to LAB
    lab_images = []
    for img in images:
        if img is None or img.size == 0:
            continue
        
        # Resize
        resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
        
        # Convert to LAB
        lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
        lab_images.append(lab)
    
    if not lab_images:
        raise ValueError("No valid images after preprocessing")
    
    # Stack and compute median
    lab_stack = np.stack(lab_images, axis=0)
    median_lab = np.median(lab_stack, axis=0).astype(np.uint8)
    
    # Convert back to RGB
    reference = cv2.cvtColor(median_lab, cv2.COLOR_LAB2RGB)
    
    return reference


def compute_dataset_stats(
    image_paths: List[Union[str, Path]],
    sample_size: int = 100,
    target_size: Tuple[int, int] = (224, 224)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-channel mean and std for dataset normalization.
    
    Alternative to ImageNet normalization when dataset-specific stats
    are desired. Computes statistics in RGB space.
    
    Args:
        image_paths: List of paths to images.
        sample_size: Maximum number of images to sample. Default 100.
        target_size: Size to resize images before computing stats.
    
    Returns:
        Tuple of (mean, std) where each is [R, G, B] numpy array.
    
    Example:
        >>> paths = list(Path('data/raw').glob('*.jpg'))
        >>> mean, std = compute_dataset_stats(paths)
        >>> # Use in transforms.Normalize(mean=mean.tolist(), std=std.tolist())
    """
    # Sample paths
    if len(image_paths) > sample_size:
        indices = np.random.choice(len(image_paths), sample_size, replace=False)
        paths = [image_paths[i] for i in indices]
    else:
        paths = image_paths
    
    # Collect pixel values
    pixels = []
    for path in paths:
        try:
            img = Image.open(path).convert('RGB')
            img = img.resize(target_size, Image.Resampling.LANCZOS)
            arr = np.array(img, dtype=np.float32) / 255.0
            pixels.append(arr)
        except Exception:
            continue
    
    if not pixels:
        # Fallback to ImageNet stats
        return np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    
    # Stack and compute stats
    stack = np.stack(pixels, axis=0)  # [N, H, W, 3]
    
    mean = stack.mean(axis=(0, 1, 2))
    std = stack.std(axis=(0, 1, 2))
    
    return mean, std


def save_reference_image(
    reference: np.ndarray,
    path: Union[str, Path]
) -> None:
    """
    Save reference image to disk.
    
    Saves as PNG to preserve quality. Can be loaded later for reuse.
    
    Args:
        reference: Reference image in RGB format.
        path: Path to save image (should end with .png).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert RGB to BGR for OpenCV
    bgr = cv2.cvtColor(reference, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def load_reference_image(path: Union[str, Path]) -> np.ndarray:
    """
    Load reference image from disk.
    
    Args:
        path: Path to reference image.
    
    Returns:
        Reference image in RGB format.
    
    Raises:
        FileNotFoundError: If image doesn't exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Reference image not found: {path}")
    
    # OpenCV loads as BGR, convert to RGB
    bgr = cv2.imread(str(path))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def create_reference_from_paths(
    image_paths: List[Union[str, Path]],
    sample_size: int = 30,
    target_size: Tuple[int, int] = (224, 224)
) -> np.ndarray:
    """
    Convenience function to create reference from image paths.
    
    Args:
        image_paths: Paths to normal nail images.
        sample_size: Max images to sample.
        target_size: Resize target.
    
    Returns:
        Reference image in RGB format.
    """
    images = []
    for path in image_paths[:sample_size * 2]:  # Load extra in case of failures
        try:
            img = Image.open(path).convert('RGB')
            images.append(np.array(img))
        except Exception:
            continue
    
    return create_reference_image(images, sample_size, target_size)
