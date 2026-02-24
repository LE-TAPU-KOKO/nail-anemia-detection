"""
Ensemble training and prediction aggregation.

Provides utilities for training multiple models with different seeds
and aggregating their predictions for more robust estimates.
"""

from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training import LinearClassifier, Trainer
from src.training.losses import get_loss_function
from src.utils.seed import set_seed


class EnsembleModel(nn.Module):
    """
    Ensemble of trained LinearClassifier models.
    
    Aggregates predictions via:
    - Mean: Average probabilities (default, recommended)
    - Voting: Majority vote
    
    Args:
        models: List of trained LinearClassifier instances
        aggregation: 'mean' or 'voting' (default: 'mean')
    
    Example:
        >>> models = [LinearClassifier() for _ in range(5)]
        >>> ensemble = EnsembleModel(models, aggregation='mean')
        >>> probs = ensemble.predict_proba(embeddings)
    """
    
    def __init__(self, models: List[nn.Module], aggregation: str = 'mean'):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.aggregation = aggregation
        
        if aggregation not in ['mean', 'voting']:
            raise ValueError(f"Unknown aggregation: {aggregation}. Use 'mean' or 'voting'.")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return aggregated logits from all models.
        
        Args:
            x: Input embeddings [batch_size, input_dim]
        
        Returns:
            Aggregated logits [batch_size, 1]
        """
        # Get logits from all models
        all_logits = torch.stack([model(x) for model in self.models], dim=0)
        
        if self.aggregation == 'mean':
            # Average logits
            return all_logits.mean(dim=0)
        else:  # voting
            # Convert to votes and count
            probs = torch.sigmoid(all_logits)
            votes = (probs >= 0.5).float()
            # Majority vote (if tied, predict positive for safety)
            vote_sum = votes.sum(dim=0)
            majority = (vote_sum >= len(self.models) / 2).float()
            # Return logits that would produce this probability
            # Use a large positive/negative value for hard decision
            return torch.where(majority == 1, torch.tensor(10.0), torch.tensor(-10.0))
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return aggregated probabilities.
        
        Args:
            x: Input embeddings [batch_size, input_dim]
        
        Returns:
            Probabilities [batch_size, 1] in range [0, 1]
        """
        logits = self.forward(x)
        return torch.sigmoid(logits)
    
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Return binary predictions.
        
        Args:
            x: Input embeddings [batch_size, input_dim]
            threshold: Classification threshold
        
        Returns:
            Binary predictions [batch_size, 1]
        """
        probs = self.predict_proba(x)
        return (probs >= threshold).float()
    
    def __repr__(self) -> str:
        return f"EnsembleModel(n_models={len(self.models)}, aggregation='{self.aggregation}')"


class EnsembleTrainer:
    """
    Train multiple models for ensemble prediction.
    
    Strategy: Train N models with different random seeds,
    aggregate predictions for more robust estimates.
    
    Args:
        n_models: Number of models in ensemble (default: 5)
        base_seed: Starting seed (models use seed, seed+1, seed+2, ...)
        model_config: Dict with model hyperparameters
        trainer_config: Dict with trainer hyperparameters
        device: 'cuda' or 'cpu'
    
    Example:
        >>> trainer = EnsembleTrainer(n_models=5, base_seed=42)
        >>> ensemble = trainer.fit(train_loader, val_loader, num_epochs=50)
        >>> probs = ensemble.predict_proba(test_embeddings)
    """
    
    def __init__(
        self,
        n_models: int = 5,
        base_seed: int = 42,
        model_config: Optional[Dict] = None,
        trainer_config: Optional[Dict] = None,
        device: str = 'cpu'
    ):
        self.n_models = n_models
        self.base_seed = base_seed
        self.model_config = model_config or {}
        self.trainer_config = trainer_config or {}
        self.device = device
        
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
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 50,
        checkpoint_dir: Optional[str] = None,
        verbose: bool = True
    ) -> EnsembleModel:
        """
        Train all ensemble members.
        
        For each model:
        1. Set seed to base_seed + model_idx
        2. Create fresh model and trainer
        3. Train to convergence
        4. Save checkpoint
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            num_epochs: Max epochs per model
            checkpoint_dir: Directory to save checkpoints (optional)
            verbose: Print progress
        
        Returns:
            EnsembleModel containing all trained models
        """
        models = []
        
        if checkpoint_dir:
            checkpoint_dir = Path(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        if verbose:
            print(f"Training ensemble of {self.n_models} models...")
        
        for model_idx in range(self.n_models):
            # Set seed for this model
            seed = self.base_seed + model_idx
            set_seed(seed)
            
            if verbose:
                print(f"\n{'='*60}")
                print(f"Model {model_idx + 1}/{self.n_models} (seed={seed})")
                print(f"{'='*60}")
            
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
            
            # Create checkpoint dir for this model
            model_checkpoint_dir = None
            if checkpoint_dir:
                model_checkpoint_dir = str(checkpoint_dir / f'model_{model_idx}')
            
            # Create trainer
            trainer = Trainer(
                model=model,
                loss_fn=loss_fn,
                device=self.device,
                learning_rate=self.trainer_config['learning_rate'],
                weight_decay=self.trainer_config['weight_decay'],
                early_stopping_patience=self.trainer_config['early_stopping_patience'],
                checkpoint_dir=model_checkpoint_dir or 'checkpoints/temp',
                seed=seed
            )
            
            # Train
            result = trainer.fit(
                train_loader, val_loader,
                num_epochs=num_epochs,
                verbose=verbose
            )
            
            # Load best model
            trainer.load_checkpoint(result['checkpoint_path'])
            
            # Add to ensemble
            models.append(model)
        
        # Create ensemble
        ensemble = EnsembleModel(models, aggregation='mean')
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Ensemble training complete!")
            print(f"  Models: {len(models)}")
            print(f"  Aggregation: mean")
            print(f"{'='*60}")
        
        return ensemble
    
    def load_ensemble(self, checkpoint_dir: str) -> EnsembleModel:
        """
        Load ensemble from saved checkpoints.
        
        Args:
            checkpoint_dir: Directory containing model checkpoints
        
        Returns:
            EnsembleModel with loaded models
        """
        checkpoint_dir = Path(checkpoint_dir)
        
        models = []
        for model_idx in range(self.n_models):
            checkpoint_path = checkpoint_dir / f'model_{model_idx}' / 'best_model.pt'
            
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
            
            # Create model
            model = LinearClassifier(
                input_dim=self.model_config['input_dim'],
                hidden_dim=self.model_config['hidden_dim'],
                dropout=self.model_config['dropout'],
                use_hidden=self.model_config['use_hidden']
            )
            
            # Load weights
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            model.eval()
            
            models.append(model)
        
        return EnsembleModel(models, aggregation='mean')
    
    def __repr__(self) -> str:
        return (
            f"EnsembleTrainer("
            f"n_models={self.n_models}, "
            f"base_seed={self.base_seed}, "
            f"device='{self.device}')"
        )
