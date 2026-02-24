"""
Color harmonization for nail images in LAB color space.

LAB color space is perceptually uniform, making it ideal for color-based
medical image analysis. The L channel represents lightness (critical for
pallor detection), while A and B represent color information.

Purpose: Normalize color across different capture devices (2-5 expected)
while preserving the diagnostic pallor signal in nail images.
"""

from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np


class NailColorHarmonizer:
    """
    Harmonize nail images to a reference color distribution.
    
    Uses LAB color space histogram matching to normalize images from
    different capture devices while preserving diagnostic color signal.
    
    Args:
        reference_image: Reference image in RGB format (numpy array).
            Should be a representative "normal" nail from the dataset.
    
    Example:
        >>> reference = cv2.cvtColor(cv2.imread('normal_nail.jpg'), cv2.COLOR_BGR2RGB)
        >>> harmonizer = NailColorHarmonizer(reference)
        >>> source = cv2.cvtColor(cv2.imread('new_nail.jpg'), cv2.COLOR_BGR2RGB)
        >>> harmonized = harmonizer.harmonize(source)
    """
    
    def __init__(self, reference_image: np.ndarray):
        """Initialize harmonizer with reference image."""
        if reference_image is None or reference_image.size == 0:
            raise ValueError("Reference image cannot be empty")
        
        # Convert reference to LAB color space
        self.reference_lab = cv2.cvtColor(reference_image, cv2.COLOR_RGB2LAB)
        
        # Store reference dimensions for validation
        self.ref_shape = reference_image.shape
    
    def harmonize(self, source_image: np.ndarray) -> np.ndarray:
        """
        Harmonize source image to match reference color distribution.
        
        Matches the L (lightness) channel histogram to the reference,
        which normalizes lighting conditions while preserving color information.
        
        Args:
            source_image: Source image in RGB format (H, W, 3).
        
        Returns:
            Harmonized image in RGB format (H, W, 3).
        """
        if source_image is None or source_image.size == 0:
            raise ValueError("Source image cannot be empty")
        
        # Convert to LAB
        source_lab = cv2.cvtColor(source_image, cv2.COLOR_RGB2LAB)
        
        # Match L channel histogram (lightness - critical for pallor)
        source_lab[:, :, 0] = histogram_match_channel(
            source_lab[:, :, 0],
            self.reference_lab[:, :, 0]
        )
        
        # Convert back to RGB
        result = cv2.cvtColor(source_lab, cv2.COLOR_LAB2RGB)
        
        return result
    
    def harmonize_batch(self, images: list) -> list:
        """
        Harmonize a batch of images.
        
        Args:
            images: List of RGB images (numpy arrays).
        
        Returns:
            List of harmonized RGB images.
        """
        return [self.harmonize(img) for img in images]


def histogram_match_channel(
    source: np.ndarray,
    reference: np.ndarray
) -> np.ndarray:
    """
    Match histogram of source channel to reference channel.
    
    Uses cumulative distribution function (CDF) matching to transform
    the source channel to have the same distribution as the reference.
    
    Args:
        source: Source channel (2D array, e.g., L channel from LAB).
        reference: Reference channel to match to.
    
    Returns:
        Matched channel with same distribution as reference.
    """
    # Calculate histograms
    src_hist, _ = np.histogram(source.flatten(), 256, [0, 256])
    ref_hist, _ = np.histogram(reference.flatten(), 256, [0, 256])
    
    # Calculate CDFs
    src_cdf = src_hist.cumsum()
    src_cdf = src_cdf / src_cdf[-1]  # Normalize to [0, 1]
    
    ref_cdf = ref_hist.cumsum()
    ref_cdf = ref_cdf / ref_cdf[-1]  # Normalize to [0, 1]
    
    # Create lookup table: for each source value, find target value
    # where CDFs match
    lookup_table = np.zeros(256, dtype=np.uint8)
    
    src_idx = 0
    for ref_idx in range(256):
        while src_idx < 256 and src_cdf[src_idx] < ref_cdf[ref_idx]:
            src_idx += 1
        lookup_table[src_idx - 1 if src_idx > 0 else 0] = ref_idx
    
    # Fill remaining values
    for i in range(1, 256):
        if lookup_table[i] == 0:
            lookup_table[i] = lookup_table[i - 1]
    
    # Apply lookup table
    return lookup_table[source]


def histogram_match_lab(
    source: np.ndarray,
    reference: np.ndarray,
    match_l: bool = True,
    match_a: bool = False,
    match_b: bool = False
) -> np.ndarray:
    """
    Match LAB color space histograms between images.
    
    By default, only matches L (lightness) channel to preserve color
    information while normalizing lighting conditions.
    
    Args:
        source: Source image in RGB format (H, W, 3).
        reference: Reference image in RGB format (H, W, 3).
        match_l: Whether to match L channel. Default True.
        match_a: Whether to match A channel. Default False.
        match_b: Whether to match B channel. Default False.
    
    Returns:
        Matched image in RGB format.
    """
    # Convert to LAB
    source_lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB)
    ref_lab = cv2.cvtColor(reference, cv2.COLOR_RGB2LAB)
    
    # Match specified channels
    if match_l:
        source_lab[:, :, 0] = histogram_match_channel(
            source_lab[:, :, 0], ref_lab[:, :, 0]
        )
    if match_a:
        source_lab[:, :, 1] = histogram_match_channel(
            source_lab[:, :, 1], ref_lab[:, :, 1]
        )
    if match_b:
        source_lab[:, :, 2] = histogram_match_channel(
            source_lab[:, :, 2], ref_lab[:, :, 2]
        )
    
    # Convert back to RGB
    return cv2.cvtColor(source_lab, cv2.COLOR_LAB2RGB)


def reinhard_normalize(
    source: np.ndarray,
    mean: tuple,
    std: tuple
) -> np.ndarray:
    """
    Apply Reinhard color normalization.
    
    Transforms source image to have specified mean and standard deviation
    in LAB color space. Alternative to histogram matching.
    
    Args:
        source: Source image in RGB format (H, W, 3).
        mean: Target mean (L, A, B) for LAB color space.
        std: Target std (L, A, B) for LAB color space.
    
    Returns:
        Normalized image in RGB format.
    """
    # Convert to LAB
    lab = cv2.cvtColor(source, cv2.COLOR_RGB2LAB).astype(np.float32)
    
    # Compute source statistics
    src_mean = np.array([lab[:, :, i].mean() for i in range(3)])
    src_std = np.array([lab[:, :, i].std() for i in range(3)])
    
    # Normalize
    target_mean = np.array(mean)
    target_std = np.array(std)
    
    for i in range(3):
        if src_std[i] > 0:
            lab[:, :, i] = (lab[:, :, i] - src_mean[i]) / src_std[i]
            lab[:, :, i] = lab[:, :, i] * target_std[i] + target_mean[i]
    
    # Clip and convert
    lab = np.clip(lab, 0, 255).astype(np.uint8)
    
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
