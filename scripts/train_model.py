#!/usr/bin/env python
"""
Train a linear probe classifier on pre-computed embeddings.

This script trains a single linear probe model on pre-computed embeddings
from a frozen backbone (e.g., ResNet50). It uses patient-level splitting
to prevent data leakage.

Usage:
    python scripts/train_model.py --embeddings data/embeddings.npz --output-dir checkpoints/exp1
    
    # With custom hyperparameters:
    python scripts/train_model.py \\
        --embeddings data/embeddings.npz \\
        --output-dir checkpoints/exp1 \\
        --loss focal \\
        --pos-weight 10.0 \\
        --learning-rate 1e-3 \\
        --epochs 100 \\
        --batch-size 64 \\
        --patience 15

Arguments:
    --embeddings: Path to pre-computed embeddings .npz file
    --output-dir: Directory to save checkpoints and logs
    --loss: Loss function ('weighted_bce', 'focal', 'recall_focused')
    --pos-weight: Positive class weight for weighted BCE (default: 5.0)
    --hidden-dim: Hidden layer dimension (default: 512, 0 for pure linear)
    --dropout: Dropout rate (default: 0.3)
    --learning-rate: Learning rate (default: 1e-3)
    --weight-decay: L2 regularization (default: 1e-4)
    --epochs: Max epochs (default: 50)
    --batch-size: Batch size (default: 32)
    --patience: Early stopping patience (default: 10)
    --device: 'cuda' or 'cpu' (default: auto-detect)
    --seed: Random seed (default: 42)
    --val-split: Validation split fraction (default: 0.2)
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import RANDOM_SEED
from src.features import load_embeddings, EmbeddingDataset
from src.training import LinearClassifier, Trainer
from src.training.losses import get_loss_function
from src.utils.seed import set_seed


def create_patient_level_split(
    embeddings: np.ndarray,
    labels: np.ndarray,
    patient_ids: np.ndarray,
    val_split: float = 0.2,
    random_state: int = 42
):
    """
    Create patient-level train/val split.
    
    Ensures no patient appears in both train and validation sets.
    
    Args:
        embeddings: Numpy array of embeddings [N, D]
        labels: Numpy array of labels [N]
        patient_ids: Numpy array of patient IDs [N]
        val_split: Fraction of patients for validation
        random_state: Random seed for reproducibility
    
    Returns:
        train_dataset, val_dataset (EmbeddingDataset instances)
    """
    # Get unique patients
    unique_patients = np.unique(patient_ids)
    
    # Create GroupShuffleSplit at patient level
    gss = GroupShuffleSplit(n_splits=1, test_size=val_split, random_state=random_state)
    
    # Split based on unique patient IDs
    # We need to map patient_ids to indices
    patient_to_indices = {}
    for idx, pid in enumerate(patient_ids):
        if pid not in patient_to_indices:
            patient_to_indices[pid] = []
        patient_to_indices[pid].append(idx)
    
    # Create arrays for GroupShuffleSplit
    X_patients = unique_patients
    y_patients = np.array([
        labels[patient_to_indices[pid][0]]  # Use first image's label (all same per patient)
        for pid in unique_patients
    ])
    
    # Split patients
    train_patient_idx, val_patient_idx = next(gss.split(X_patients, y_patients, unique_patients))
    
    train_patients = set(unique_patients[train_patient_idx])
    val_patients = set(unique_patients[val_patient_idx])
    
    # Get indices
    train_idx = [i for i, pid in enumerate(patient_ids) if pid in train_patients]
    val_idx = [i for i, pid in enumerate(patient_ids) if pid in val_patients]
    
    print(f"Train patients: {len(train_patients)}, Val patients: {len(val_patients)}")
    print(f"Train samples: {len(train_idx)}, Val samples: {len(val_idx)}")
    
    # Create datasets
    train_dataset = EmbeddingDataset(
        embeddings[train_idx],
        labels[train_idx],
        patient_ids[train_idx]
    )
    val_dataset = EmbeddingDataset(
        embeddings[val_idx],
        labels[val_idx],
        patient_ids[val_idx]
    )
    
    return train_dataset, val_dataset


def main():
    parser = argparse.ArgumentParser(
        description='Train a linear probe classifier on pre-computed embeddings.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic training
  python scripts/train_model.py --embeddings data/embeddings.npz --output-dir checkpoints/exp1

  # With custom hyperparameters for high recall
  python scripts/train_model.py \\
      --embeddings data/embeddings.npz \\
      --output-dir checkpoints/high_recall \\
      --loss recall_focused \\
      --pos-weight 10.0 \\
      --epochs 100 \\
      --patience 15

  # Pure linear probe (no hidden layer)
  python scripts/train_model.py \\
      --embeddings data/embeddings.npz \\
      --output-dir checkpoints/linear \\
      --hidden-dim 0
        """
    )
    
    # Required arguments
    parser.add_argument(
        '--embeddings', type=str, required=True,
        help='Path to pre-computed embeddings .npz file'
    )
    parser.add_argument(
        '--output-dir', type=str, default='checkpoints/exp',
        help='Directory to save checkpoints and logs (default: checkpoints/exp)'
    )
    
    # Model arguments
    parser.add_argument(
        '--hidden-dim', type=int, default=512,
        help='Hidden layer dimension (default: 512, 0 for pure linear probe)'
    )
    parser.add_argument(
        '--dropout', type=float, default=0.3,
        help='Dropout rate (default: 0.3)'
    )
    parser.add_argument(
        '--input-dim', type=int, default=2048,
        help='Input embedding dimension (default: 2048 for ResNet50)'
    )
    
    # Loss arguments
    parser.add_argument(
        '--loss', type=str, default='weighted_bce',
        choices=['weighted_bce', 'focal', 'recall_focused'],
        help='Loss function (default: weighted_bce)'
    )
    parser.add_argument(
        '--pos-weight', type=float, default=5.0,
        help='Positive class weight (default: 5.0)'
    )
    parser.add_argument(
        '--focal-alpha', type=float, default=0.25,
        help='Focal loss alpha parameter (default: 0.25)'
    )
    parser.add_argument(
        '--focal-gamma', type=float, default=2.0,
        help='Focal loss gamma parameter (default: 2.0)'
    )
    
    # Training arguments
    parser.add_argument(
        '--learning-rate', type=float, default=1e-3,
        help='Learning rate (default: 1e-3)'
    )
    parser.add_argument(
        '--weight-decay', type=float, default=1e-4,
        help='L2 regularization (default: 1e-4)'
    )
    parser.add_argument(
        '--epochs', type=int, default=50,
        help='Maximum number of epochs (default: 50)'
    )
    parser.add_argument(
        '--batch-size', type=int, default=32,
        help='Batch size (default: 32)'
    )
    parser.add_argument(
        '--patience', type=int, default=10,
        help='Early stopping patience (default: 10)'
    )
    
    # Data arguments
    parser.add_argument(
        '--val-split', type=float, default=0.2,
        help='Validation split fraction (default: 0.2)'
    )
    
    # System arguments
    parser.add_argument(
        '--device', type=str, default='auto',
        help='Device to use: cuda, cpu, or auto (default: auto)'
    )
    parser.add_argument(
        '--seed', type=int, default=RANDOM_SEED,
        help=f'Random seed (default: {RANDOM_SEED})'
    )
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    print(f"Using device: {device}")
    
    # Load embeddings
    print(f"\nLoading embeddings from {args.embeddings}...")
    data = load_embeddings(args.embeddings)
    embeddings = data['embeddings']
    labels = data['labels']
    patient_ids = data['patient_ids']
    
    print(f"Loaded {len(embeddings)} embeddings from {len(np.unique(patient_ids))} patients")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Class distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    
    # Create patient-level split
    print(f"\nCreating patient-level train/val split ({1-args.val_split:.0%}/{args.val_split:.0%})...")
    train_dataset, val_dataset = create_patient_level_split(
        embeddings, labels, patient_ids,
        val_split=args.val_split,
        random_state=args.seed
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False
    )
    
    # Create model
    use_hidden = args.hidden_dim > 0
    hidden_dim = args.hidden_dim if use_hidden else args.input_dim
    
    model = LinearClassifier(
        input_dim=args.input_dim,
        hidden_dim=hidden_dim,
        dropout=args.dropout,
        use_hidden=use_hidden
    )
    print(f"\nModel: {model}")
    
    # Create loss function
    loss_fn = get_loss_function(
        args.loss,
        pos_weight=args.pos_weight,
        alpha=args.focal_alpha,
        gamma=args.focal_gamma
    )
    print(f"Loss function: {loss_fn}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        loss_fn=loss_fn,
        device=device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.patience,
        checkpoint_dir=args.output_dir,
        seed=args.seed
    )
    
    # Train
    print(f"\nStarting training for up to {args.epochs} epochs...")
    print("=" * 60)
    
    result = trainer.fit(
        train_loader, val_loader,
        num_epochs=args.epochs,
        verbose=True
    )
    
    print("=" * 60)
    
    # Print summary
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Best epoch: {result['best_epoch']}")
    print(f"Best validation metrics:")
    for k, v in result['best_metrics'].items():
        print(f"  {k}: {v:.4f}")
    print(f"Checkpoint: {result['checkpoint_path']}")
    
    # Save training config and results
    config_path = Path(args.output_dir) / 'training_config.json'
    with open(config_path, 'w') as f:
        json.dump({
            'args': vars(args),
            'best_epoch': result['best_epoch'],
            'best_metrics': result['best_metrics'],
            'checkpoint_path': result['checkpoint_path'],
            'total_epochs_trained': len(result['history'])
        }, f, indent=2)
    print(f"Training config saved to: {config_path}")


if __name__ == '__main__':
    main()
