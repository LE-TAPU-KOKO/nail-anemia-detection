"""
Cross-validation with patient-level splits.

Provides 5-fold cross-validation using StratifiedGroupKFold to ensure
no patient appears in both train and validation sets.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from src.features import EmbeddingDataset
from src.training import LinearClassifier, Trainer
from src.training.losses import get_loss_function
from src.utils.seed import set_seed


@dataclass
class FoldResult:
    """Results from a single CV fold."""
    fold: int
    train_patients: int
    val_patients: int
    best_epoch: int
    train_metrics: Dict[str, float]
    val_metrics: Dict[str, float]
    checkpoint_path: str
    val_probs: Optional[np.ndarray] = None
    val_labels: Optional[np.ndarray] = None
    val_patient_ids: Optional[np.ndarray] = None


@dataclass
class CVResult:
    """Aggregated cross-validation results."""
    fold_results: List[FoldResult]
    mean_metrics: Dict[str, float]
    std_metrics: Dict[str, float]
    all_val_probs: np.ndarray
    all_val_labels: np.ndarray
    all_val_patient_ids: np.ndarray
    
    def get_summary(self) -> str:
        """Return formatted summary of CV results."""
        lines = [
            "=" * 60,
            "CROSS-VALIDATION RESULTS",
            "=" * 60,
            f"Folds: {len(self.fold_results)}",
            "-" * 60,
            "Validation Metrics (mean +/- std):",
        ]
        
        for metric in ['accuracy', 'recall', 'precision', 'f2', 'auc']:
            mean = self.mean_metrics.get(metric, 0.0)
            std = self.std_metrics.get(metric, 0.0)
            lines.append(f"  {metric.capitalize():12s}: {mean:.4f} +/- {std:.4f}")
        
        lines.append("-" * 60)
        lines.append("Per-Fold Results:")
        
        for fr in self.fold_results:
            lines.append(
                f"  Fold {fr.fold}: "
                f"recall={fr.val_metrics['recall']:.4f}, "
                f"acc={fr.val_metrics['accuracy']:.4f}"
            )
        
        lines.append("=" * 60)
        
        return "\n".join(lines)


class CrossValidator:
    """
    Patient-level N-fold cross-validation for anemia detection.
    
    Uses StratifiedGroupKFold to ensure:
    - No patient appears in both train and validation
    - Class balance maintained across folds
    
    Args:
        n_splits: Number of CV folds (default: 5)
        model_config: Dict with model hyperparameters
        trainer_config: Dict with trainer hyperparameters
        output_dir: Directory to save fold checkpoints
        device: 'cuda' or 'cpu'
        seed: Random seed for reproducibility
    
    Example:
        >>> cv = CrossValidator(n_splits=5, device='cuda')
        >>> result = cv.run(embeddings, labels, patient_ids, num_epochs=50)
        >>> print(result.get_summary())
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        model_config: Optional[Dict[str, Any]] = None,
        trainer_config: Optional[Dict[str, Any]] = None,
        output_dir: str = 'checkpoints/cv',
        device: str = 'cpu',
        seed: int = 42
    ):
        self.n_splits = n_splits
        self.model_config = model_config or {}
        self.trainer_config = trainer_config or {}
        self.output_dir = Path(output_dir)
        self.device = device
        self.seed = seed
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Default configs
        self.default_model_config = {
            'input_dim': 2048,
            'hidden_dim': 512,
            'dropout': 0.3,
            'use_hidden': True
        }
        self.default_trainer_config = {
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'early_stopping_patience': 10,
            'loss_type': 'weighted_bce',
            'pos_weight': 5.0
        }
        
        # Merge with user configs
        self.model_config = {**self.default_model_config, **self.model_config}
        self.trainer_config = {**self.default_trainer_config, **self.trainer_config}
    
    def run(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        patient_ids: np.ndarray,
        num_epochs: int = 50,
        verbose: bool = True
    ) -> CVResult:
        """
        Run full cross-validation.
        
        For each fold:
        1. Split data using StratifiedGroupKFold
        2. Create EmbeddingDataset for train/val
        3. Train model using Trainer
        4. Collect predictions on validation set
        5. Save fold checkpoint
        
        Args:
            embeddings: Numpy array of embeddings [N, D]
            labels: Numpy array of labels [N]
            patient_ids: Numpy array of patient IDs [N]
            num_epochs: Max epochs per fold
            verbose: Print progress
        
        Returns:
            CVResult with fold results and aggregated predictions
        """
        set_seed(self.seed)
        
        sgkf = StratifiedGroupKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.seed
        )
        
        fold_results: List[FoldResult] = []
        all_val_probs = []
        all_val_labels = []
        all_val_patient_ids = []
        
        if verbose:
            print(f"Running {self.n_splits}-fold cross-validation...")
            print(f"Total patients: {len(np.unique(patient_ids))}")
            print(f"Total samples: {len(embeddings)}")
            print()
        
        for fold_idx, (train_idx, val_idx) in enumerate(
            sgkf.split(embeddings, labels, patient_ids)
        ):
            if verbose:
                print(f"{'='*60}")
                print(f"Fold {fold_idx + 1}/{self.n_splits}")
                print(f"{'='*60}")
            
            # Get fold data
            train_embeddings = embeddings[train_idx]
            train_labels = labels[train_idx]
            train_patient_ids = patient_ids[train_idx]
            
            val_embeddings = embeddings[val_idx]
            val_labels = labels[val_idx]
            val_patient_ids = patient_ids[val_idx]
            
            # Verify no patient overlap
            train_patients = set(train_patient_ids)
            val_patients = set(val_patient_ids)
            overlap = train_patients & val_patients
            assert len(overlap) == 0, f"Fold {fold_idx}: patient overlap detected!"
            
            if verbose:
                print(f"Train patients: {len(train_patients)}, Val patients: {len(val_patients)}")
                print(f"Train samples: {len(train_idx)}, Val samples: {len(val_idx)}")
            
            # Create datasets
            train_dataset = EmbeddingDataset(
                train_embeddings, train_labels, train_patient_ids
            )
            val_dataset = EmbeddingDataset(
                val_embeddings, val_labels, val_patient_ids
            )
            
            # Create dataloaders
            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
            
            # Create model
            model = LinearClassifier(
                input_dim=self.model_config['input_dim'],
                hidden_dim=self.model_config['hidden_dim'],
                dropout=self.model_config['dropout'],
                use_hidden=self.model_config['use_hidden']
            )
            
            # Create loss function
            loss_fn = get_loss_function(
                self.trainer_config['loss_type'],
                pos_weight=self.trainer_config['pos_weight']
            )
            
            # Create trainer
            fold_output_dir = self.output_dir / f'fold_{fold_idx}'
            trainer = Trainer(
                model=model,
                loss_fn=loss_fn,
                device=self.device,
                learning_rate=self.trainer_config['learning_rate'],
                weight_decay=self.trainer_config['weight_decay'],
                early_stopping_patience=self.trainer_config['early_stopping_patience'],
                checkpoint_dir=str(fold_output_dir),
                seed=self.seed + fold_idx  # Different seed per fold
            )
            
            # Train
            if verbose:
                print()
            
            result = trainer.fit(
                train_loader, val_loader,
                num_epochs=num_epochs,
                verbose=verbose
            )
            
            # Get validation predictions
            predictions = trainer.predict(val_loader)
            val_probs = predictions['probs'].numpy().flatten()
            
            # Store results
            fold_result = FoldResult(
                fold=fold_idx,
                train_patients=len(train_patients),
                val_patients=len(val_patients),
                best_epoch=result['best_epoch'],
                train_metrics=result['history'][-1]['train'],
                val_metrics=result['best_metrics'],
                checkpoint_path=result['checkpoint_path'],
                val_probs=val_probs,
                val_labels=val_labels,
                val_patient_ids=val_patient_ids
            )
            fold_results.append(fold_result)
            
            # Aggregate
            all_val_probs.append(val_probs)
            all_val_labels.append(val_labels)
            all_val_patient_ids.append(val_patient_ids)
            
            if verbose:
                print()
        
        # Aggregate results
        all_val_probs = np.concatenate(all_val_probs)
        all_val_labels = np.concatenate(all_val_labels)
        all_val_patient_ids = np.concatenate(all_val_patient_ids)
        
        # Compute mean/std metrics
        metric_names = ['accuracy', 'recall', 'precision', 'f2', 'auc', 'loss']
        mean_metrics = {}
        std_metrics = {}
        
        for metric in metric_names:
            values = [fr.val_metrics.get(metric, 0.0) for fr in fold_results]
            mean_metrics[metric] = float(np.mean(values))
            std_metrics[metric] = float(np.std(values))
        
        cv_result = CVResult(
            fold_results=fold_results,
            mean_metrics=mean_metrics,
            std_metrics=std_metrics,
            all_val_probs=all_val_probs,
            all_val_labels=all_val_labels,
            all_val_patient_ids=all_val_patient_ids
        )
        
        return cv_result


def run_cross_validation(
    embeddings_path: str,
    output_dir: str = 'checkpoints/cv',
    n_splits: int = 5,
    num_epochs: int = 50,
    loss_type: str = 'weighted_bce',
    pos_weight: float = 5.0,
    device: str = 'cpu',
    seed: int = 42
) -> CVResult:
    """
    Convenience function to run full CV pipeline.
    
    Loads embeddings, runs CV, returns results.
    
    Args:
        embeddings_path: Path to .npz embeddings file
        output_dir: Directory for checkpoints
        n_splits: Number of CV folds
        num_epochs: Max epochs per fold
        loss_type: Loss function type
        pos_weight: Positive class weight
        device: 'cuda' or 'cpu'
        seed: Random seed
    
    Returns:
        CVResult with fold results and aggregated predictions
    """
    from src.features import load_embeddings
    
    # Load embeddings
    data = load_embeddings(embeddings_path)
    embeddings = data['embeddings']
    labels = data['labels']
    patient_ids = data['patient_ids']
    
    # Create cross-validator
    cv = CrossValidator(
        n_splits=n_splits,
        trainer_config={
            'loss_type': loss_type,
            'pos_weight': pos_weight
        },
        output_dir=output_dir,
        device=device,
        seed=seed
    )
    
    # Run CV
    return cv.run(embeddings, labels, patient_ids, num_epochs=num_epochs)
