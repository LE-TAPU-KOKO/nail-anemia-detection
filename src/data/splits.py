"""Patient-level data splitting functions for medical ML."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch.utils.data import DataLoader
from torchvision import transforms

from src.config import BATCH_SIZE, IMAGE_SIZE, N_SPLITS, RANDOM_SEED, TEST_SIZE
from src.data.dataset import NailDataset


def create_patient_level_splits(
    metadata: Union[pd.DataFrame, str, Path],
    n_splits: int = N_SPLITS,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED
) -> Dict:
    """
    Create patient-level train/val/test splits with zero data leakage.
    
    This function ensures that all images from the same patient stay together
    in one split, preventing the data leakage that would occur if images from
    the same patient appeared in both training and validation sets.
    
    Args:
        metadata: DataFrame or path to CSV with columns [image_path, patient_id, label].
        n_splits: Number of cross-validation folds. Defaults to N_SPLITS from config.
        test_size: Fraction of patients for hold-out test set. Defaults to TEST_SIZE.
        random_state: Random seed for reproducibility. Defaults to RANDOM_SEED.
    
    Returns:
        Dictionary containing:
            - 'test_idx': numpy array of test set indices
            - 'test_patients': number of unique patients in test set
            - 'test_pos_rate': positive class rate in test set
            - 'folds': list of fold dictionaries with train/val indices and stats
            - 'total_patients': total unique patients
            - 'total_images': total images in dataset
    
    Example:
        >>> splits = create_patient_level_splits('data/metadata.csv')
        >>> print(f"Test set: {splits['test_patients']} patients")
        >>> for fold in splits['folds']:
        ...     print(f"Fold {fold['fold']}: {fold['train_patients']} train patients")
    """
    # Load metadata if path provided
    if isinstance(metadata, (str, Path)):
        df = pd.read_csv(metadata)
    else:
        df = metadata.copy()
    
    # Extract arrays
    X = df.index.values  # Indices into DataFrame
    y = df['label'].values  # Labels
    groups = df['patient_id'].values  # Patient IDs for grouping
    
    # Step 1: Create hold-out test set (patient-level)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(gss.split(X, y, groups))
    
    # Get test set stats
    test_patients = set(groups[test_idx])
    test_pos_rate = float(np.mean(y[test_idx]))
    
    # Step 2: Create CV folds within train+val set (patient-level, stratified)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    folds: List[Dict] = []
    for fold_idx, (train_idx_local, val_idx_local) in enumerate(
        sgkf.split(X[train_val_idx], y[train_val_idx], groups[train_val_idx])
    ):
        # Map back to original indices
        train_idx = train_val_idx[train_idx_local]
        val_idx = train_val_idx[val_idx_local]
        
        # Verify no patient overlap
        train_patients = set(groups[train_idx])
        val_patients = set(groups[val_idx])
        
        assert len(train_patients & val_patients) == 0, \
            f"Fold {fold_idx}: train/val patient overlap detected!"
        assert len(train_patients & test_patients) == 0, \
            f"Fold {fold_idx}: train/test patient overlap detected!"
        assert len(val_patients & test_patients) == 0, \
            f"Fold {fold_idx}: val/test patient overlap detected!"
        
        # Calculate stats
        train_pos_rate = float(np.mean(y[train_idx]))
        val_pos_rate = float(np.mean(y[val_idx]))
        
        folds.append({
            'fold': fold_idx,
            'train_idx': train_idx,
            'val_idx': val_idx,
            'train_patients': len(train_patients),
            'val_patients': len(val_patients),
            'train_pos_rate': train_pos_rate,
            'val_pos_rate': val_pos_rate,
        })
    
    return {
        'test_idx': test_idx,
        'test_patients': len(test_patients),
        'test_pos_rate': test_pos_rate,
        'folds': folds,
        'total_patients': len(np.unique(groups)),
        'total_images': len(df),
    }


def get_fold_dataloaders(
    df: pd.DataFrame,
    splits: Dict,
    fold_idx: int,
    batch_size: int = BATCH_SIZE,
    image_dir: Optional[Union[str, Path]] = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders for a specific cross-validation fold.
    
    Args:
        df: Full metadata DataFrame.
        splits: Splits dictionary from create_patient_level_splits().
        fold_idx: Index of the fold to use (0 to n_splits-1).
        batch_size: Batch size for DataLoaders. Defaults to BATCH_SIZE from config.
        image_dir: Base directory for images. Prepended to image_path if provided.
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    
    Example:
        >>> df = pd.read_csv('data/metadata.csv')
        >>> splits = create_patient_level_splits(df)
        >>> train_loader, val_loader, test_loader = get_fold_dataloaders(df, splits, 0)
    """
    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    
    # Get fold indices
    fold = splits['folds'][fold_idx]
    
    # Create datasets
    train_dataset = NailDataset(
        df.iloc[fold['train_idx']].reset_index(drop=True),
        transform=transform,
        image_dir=image_dir
    )
    val_dataset = NailDataset(
        df.iloc[fold['val_idx']].reset_index(drop=True),
        transform=transform,
        image_dir=image_dir
    )
    test_dataset = NailDataset(
        df.iloc[splits['test_idx']].reset_index(drop=True),
        transform=transform,
        image_dir=image_dir
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Windows compatibility
        pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    
    return train_loader, val_loader, test_loader
