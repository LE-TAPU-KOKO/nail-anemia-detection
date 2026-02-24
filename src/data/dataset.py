"""Nail image dataset with patient ID tracking for medical ML."""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class NailDataset(Dataset):
    """
    Nail image dataset with patient ID tracking for medical ML.
    
    This dataset tracks patient IDs alongside images and labels to enable
    patient-level data splitting, which is critical for preventing data leakage
    in medical ML applications.
    
    Args:
        metadata_df: DataFrame with columns [image_path, patient_id, label].
            image_path can be relative or absolute.
            patient_id is the unique patient identifier.
            label should be 0 (normal) or 1 (anemic).
        transform: Optional torchvision transforms to apply to images.
        image_dir: Base directory for images. Prepended to image_path if provided.
    
    Raises:
        ValueError: If metadata_df is missing required columns.
        FileNotFoundError: If an image file is not found during __getitem__.
    
    Example:
        >>> df = pd.DataFrame({
        ...     'image_path': ['img1.jpg', 'img2.jpg'],
        ...     'patient_id': ['P001', 'P001'],
        ...     'label': [0, 1]
        ... })
        >>> dataset = NailDataset(df, transform=transforms.ToTensor())
        >>> sample = dataset[0]
        >>> print(sample.keys())  # dict_keys(['image', 'label', 'patient_id'])
    """
    
    REQUIRED_COLUMNS = {'image_path', 'patient_id', 'label'}
    
    def __init__(
        self,
        metadata_df: pd.DataFrame,
        transform: Optional[Callable] = None,
        image_dir: Optional[Union[str, Path]] = None
    ):
        """Initialize the dataset with metadata and optional transforms."""
        # Validate DataFrame has required columns
        missing_cols = self.REQUIRED_COLUMNS - set(metadata_df.columns)
        if missing_cols:
            raise ValueError(
                f"metadata_df missing required columns: {missing_cols}. "
                f"Required: {self.REQUIRED_COLUMNS}, Got: {set(metadata_df.columns)}"
            )
        
        self.df = metadata_df.reset_index(drop=True)
        self.transform = transform
        self.image_dir = Path(image_dir) if image_dir else None
        
        # Build patient_to_indices mapping for efficient lookup
        self.patient_to_indices: Dict[str, np.ndarray] = {}
        for patient_id in self.df['patient_id'].unique():
            indices = self.df[self.df['patient_id'] == patient_id].index.values
            self.patient_to_indices[patient_id] = indices
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str, int]]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx: Index of the sample to retrieve.
        
        Returns:
            Dictionary with keys:
                - 'image': The image tensor (after transforms if provided)
                - 'label': The label (0 or 1)
                - 'patient_id': The patient identifier string
        
        Raises:
            FileNotFoundError: If the image file cannot be found.
        """
        row = self.df.iloc[idx]
        
        # Construct full image path
        image_path = row['image_path']
        if self.image_dir:
            image_path = self.image_dir / image_path
        else:
            image_path = Path(image_path)
        
        # Load image
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = Image.open(image_path).convert('RGB')
        
        # Apply transforms if provided
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'label': int(row['label']),
            'patient_id': str(row['patient_id'])
        }
    
    def get_patient_ids(self) -> np.ndarray:
        """
        Return unique patient IDs in this dataset split.
        
        Returns:
            Array of unique patient ID strings.
        """
        return self.df['patient_id'].unique()
    
    def get_class_distribution(self) -> Dict[int, int]:
        """
        Return class distribution counts.
        
        Returns:
            Dictionary mapping label (0/1) to count.
        """
        return self.df['label'].value_counts().to_dict()
    
    def get_indices_for_patient(self, patient_id: str) -> np.ndarray:
        """
        Get all indices for a specific patient.
        
        Args:
            patient_id: The patient identifier.
        
        Returns:
            Array of indices for this patient's images.
        """
        return self.patient_to_indices.get(patient_id, np.array([]))
    
    def get_patient_count(self) -> int:
        """Return the number of unique patients in this dataset."""
        return len(self.patient_to_indices)
    
    def __repr__(self) -> str:
        """Return string representation of the dataset."""
        class_dist = self.get_class_distribution()
        return (
            f"NailDataset("
            f"samples={len(self)}, "
            f"patients={self.get_patient_count()}, "
            f"class_dist={class_dist})"
        )
