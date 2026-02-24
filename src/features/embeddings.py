"""
Embedding storage and loading utilities.

Enables one-time feature extraction (expensive) followed by fast
loading during training (cheap). Critical for efficient cross-validation
on the small 150-patient dataset.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset


class EmbeddingDataset(Dataset):
    """
    PyTorch Dataset for pre-computed embeddings.
    
    Enables fast training on extracted features without re-computing
    backbone embeddings each epoch.
    
    Args:
        embeddings: Numpy array of embeddings [N, D].
        labels: Numpy array of labels [N].
        patient_ids: Optional array of patient IDs [N].
    
    Example:
        >>> embeddings, labels, patient_ids = load_embeddings('data/embeddings.npz')
        >>> dataset = EmbeddingDataset(embeddings, labels, patient_ids)
        >>> loader = DataLoader(dataset, batch_size=32, shuffle=True)
    """
    
    def __init__(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        patient_ids: Optional[np.ndarray] = None
    ):
        """Initialize the dataset."""
        self.embeddings = torch.from_numpy(embeddings).float()
        self.labels = torch.from_numpy(labels).long() if labels is not None else None
        self.patient_ids = patient_ids
        
        if len(embeddings) != len(labels):
            raise ValueError(
                f"Embeddings ({len(embeddings)}) and labels ({len(labels)}) must have same length"
            )
    
    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.embeddings)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get a single sample."""
        result = {'embedding': self.embeddings[idx]}
        
        if self.labels is not None:
            result['label'] = self.labels[idx]
        
        if self.patient_ids is not None:
            result['patient_id'] = self.patient_ids[idx]
        
        return result
    
    def get_patient_ids(self) -> np.ndarray:
        """Return unique patient IDs."""
        if self.patient_ids is None:
            return np.arange(len(self))
        return np.unique(self.patient_ids)
    
    def get_class_distribution(self) -> Dict[int, int]:
        """Return class distribution."""
        if self.labels is None:
            return {}
        labels_np = self.labels.numpy()
        unique, counts = np.unique(labels_np, return_counts=True)
        return dict(zip(unique.tolist(), counts.tolist()))


def save_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    path: Union[str, Path],
    metadata: Optional[Dict] = None
) -> None:
    """
    Save embeddings to numpy compressed file.
    
    Saves embeddings, labels, and patient IDs in a single .npz file
    for efficient storage and fast loading.
    
    Args:
        embeddings: Numpy array of embeddings [N, D].
        labels: Numpy array of labels [N].
        patient_ids: Numpy array of patient IDs [N].
        path: Path to save file (should end with .npz).
        metadata: Optional dictionary of metadata to save.
    
    Example:
        >>> save_embeddings(embeddings, labels, patient_ids, 'data/embeddings.npz')
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    save_dict = {
        'embeddings': embeddings,
        'labels': labels,
        'patient_ids': patient_ids,
    }
    
    if metadata:
        for key, value in metadata.items():
            if isinstance(value, (str, int, float)):
                save_dict[f'meta_{key}'] = np.array([value])
            elif isinstance(value, (list, np.ndarray)):
                save_dict[f'meta_{key}'] = np.array(value)
    
    np.savez_compressed(path, **save_dict)
    print(f"Saved {len(embeddings)} embeddings to {path}")


def load_embeddings(path: Union[str, Path]) -> Dict:
    """
    Load embeddings from numpy compressed file.
    
    Args:
        path: Path to .npz file.
    
    Returns:
        Dictionary with keys:
            - 'embeddings': Numpy array [N, D]
            - 'labels': Numpy array [N]
            - 'patient_ids': Numpy array [N]
            - Any metadata with 'meta_' prefix
    
    Example:
        >>> data = load_embeddings('data/embeddings.npz')
        >>> embeddings = data['embeddings']
        >>> labels = data['labels']
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {path}")
    
    data = np.load(path, allow_pickle=True)
    
    result = {
        'embeddings': data['embeddings'],
        'labels': data['labels'],
        'patient_ids': data['patient_ids'],
    }
    
    # Load metadata
    for key in data.files:
        if key.startswith('meta_'):
            meta_key = key[5:]  # Remove 'meta_' prefix
            value = data[key]
            if len(value) == 1:
                result[meta_key] = value[0]
            else:
                result[meta_key] = value
    
    print(f"Loaded {len(result['embeddings'])} embeddings from {path}")
    return result


def precompute_all_embeddings(
    metadata_df,
    extractor,
    output_path: Union[str, Path],
    image_dir: Optional[Union[str, Path]] = None,
    transform=None,
    batch_size: int = 32
) -> Path:
    """
    Pre-compute embeddings for all images in metadata.
    
    This is an expensive one-time operation. After pre-computation,
    training is fast because embeddings are loaded from disk.
    
    Args:
        metadata_df: DataFrame with image_path, patient_id, label columns.
        extractor: FeatureExtractor instance.
        output_path: Where to save embeddings (.npz).
        image_dir: Base directory for images.
        transform: Transforms to apply before extraction.
        batch_size: Batch size for extraction.
    
    Returns:
        Path to saved embeddings file.
    
    Example:
        >>> from src.features import FeatureExtractor, precompute_all_embeddings
        >>> from src.preprocessing import get_val_transforms
        >>> extractor = FeatureExtractor('resnet50', 'cuda')
        >>> path = precompute_all_embeddings(df, extractor, 'data/embeddings.npz')
    """
    from torch.utils.data import DataLoader
    from src.data import NailDataset
    
    if transform is None:
        from src.preprocessing import get_val_transforms
        transform = get_val_transforms()
    
    # Create dataset and loader
    dataset = NailDataset(metadata_df, transform=transform, image_dir=image_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # Extract features
    from src.features.extractor import extract_features
    embeddings, labels, patient_ids = extract_features(loader, extractor, show_progress=True)
    
    # Save
    metadata = {
        'model_name': extractor.model_name,
        'embedding_dim': extractor.get_embedding_dim(),
        'total_samples': len(embeddings),
        'total_patients': len(np.unique(patient_ids)),
    }
    
    save_embeddings(embeddings, labels, patient_ids, output_path, metadata)
    
    return Path(output_path)


def load_precomputed_embeddings(
    path: Union[str, Path]
) -> EmbeddingDataset:
    """
    Load pre-computed embeddings as a Dataset.
    
    Convenience function that loads embeddings and wraps them
    in an EmbeddingDataset for training.
    
    Args:
        path: Path to .npz file.
    
    Returns:
        EmbeddingDataset ready for DataLoader.
    
    Example:
        >>> dataset = load_precomputed_embeddings('data/embeddings.npz')
        >>> loader = DataLoader(dataset, batch_size=32, shuffle=True)
    """
    data = load_embeddings(path)
    return EmbeddingDataset(
        data['embeddings'],
        data['labels'],
        data['patient_ids']
    )
