"""
Training loop for linear probe classifier.

Provides the Trainer class for training with:
- Adam optimizer with weight decay
- Early stopping on validation recall
- Best model checkpointing
- Per-epoch metric logging
- Reproducibility via seed setting
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.training.metrics import compute_metrics, EarlyStopping
from src.utils.seed import set_seed


class Trainer:
    """
    Training loop for linear probe classifier.
    
    Features:
    - Adam optimizer with weight decay
    - Early stopping on validation recall
    - Best model checkpointing
    - Per-epoch metric logging
    - Reproducibility via seed setting
    
    Args:
        model: LinearClassifier instance
        loss_fn: Loss function (WeightedBCELoss, FocalLoss, etc.)
        device: 'cuda' or 'cpu'
        learning_rate: Initial learning rate
        weight_decay: L2 regularization
        early_stopping_patience: Epochs to wait before stopping
        checkpoint_dir: Directory to save best model
        seed: Random seed for reproducibility (optional)
    
    Example:
        >>> model = LinearClassifier(input_dim=2048)
        >>> loss_fn = WeightedBCELoss(pos_weight=5.0)
        >>> trainer = Trainer(model, loss_fn, device='cuda')
        >>> result = trainer.fit(train_loader, val_loader, num_epochs=50)
        >>> print(f"Best recall: {result['best_metrics']['recall']:.4f}")
    """
    
    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        device: str = 'cpu',
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        early_stopping_patience: int = 10,
        checkpoint_dir: str = 'checkpoints/',
        seed: Optional[int] = None
    ):
        self.model = model.to(device)
        self.loss_fn = loss_fn.to(device)
        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.checkpoint_dir = Path(checkpoint_dir)
        self.seed = seed
        
        # Create optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Create early stopping
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            mode='max',
            metric='recall'
        )
        
        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: DataLoader for training data
        
        Returns:
            Dictionary of average metrics for the epoch
        """
        self.model.train()
        
        all_logits = []
        all_labels = []
        total_loss = 0.0
        num_batches = 0
        
        for batch in train_loader:
            # Handle both dict and tuple batch formats
            if isinstance(batch, dict):
                embeddings = batch['embedding'].to(self.device)
                labels = batch['label'].to(self.device)
            else:
                embeddings, labels = batch
                embeddings = embeddings.to(self.device)
                labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(embeddings)
            
            # Compute loss
            loss = self.loss_fn(logits.squeeze(-1), labels.float())
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Accumulate
            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.detach().cpu())
            total_loss += loss.item()
            num_batches += 1
        
        # Compute metrics
        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        
        metrics = compute_metrics(all_logits, all_labels)
        metrics['loss'] = total_loss / num_batches
        
        return metrics
    
    def evaluate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate on validation set.
        
        Args:
            val_loader: DataLoader for validation data
        
        Returns:
            Dictionary of metrics on validation set
        """
        self.model.eval()
        
        all_logits = []
        all_labels = []
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                # Handle both dict and tuple batch formats
                if isinstance(batch, dict):
                    embeddings = batch['embedding'].to(self.device)
                    labels = batch['label'].to(self.device)
                else:
                    embeddings, labels = batch
                    embeddings = embeddings.to(self.device)
                    labels = labels.to(self.device)
                
                # Forward pass
                logits = self.model(embeddings)
                
                # Compute loss
                loss = self.loss_fn(logits.squeeze(-1), labels.float())
                
                # Accumulate
                all_logits.append(logits.cpu())
                all_labels.append(labels.cpu())
                total_loss += loss.item()
                num_batches += 1
        
        # Compute metrics
        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        
        metrics = compute_metrics(all_logits, all_labels)
        metrics['loss'] = total_loss / num_batches
        
        return metrics
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 50,
        verbose: bool = True
    ) -> Dict:
        """
        Full training loop.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            num_epochs: Maximum number of epochs
            verbose: Whether to print progress
        
        Returns:
            Dictionary containing:
                - 'best_metrics': Best validation metrics achieved
                - 'history': List of epoch metrics dicts
                - 'best_epoch': Epoch number of best model
                - 'checkpoint_path': Path to best model checkpoint
        """
        # Set seed for reproducibility
        if self.seed is not None:
            set_seed(self.seed)
        
        # Reset early stopping
        self.early_stopping.reset()
        
        history: List[Dict] = []
        best_val_metrics = None
        best_epoch = 0
        best_model_state = None
        
        for epoch in range(1, num_epochs + 1):
            # Train
            train_metrics = self.train_epoch(train_loader)
            
            # Evaluate
            val_metrics = self.evaluate(val_loader)
            
            # Record history
            epoch_record = {
                'epoch': epoch,
                'train': train_metrics.copy(),
                'val': val_metrics.copy()
            }
            history.append(epoch_record)
            
            # Log
            if verbose:
                print(
                    f"Epoch {epoch:3d}: "
                    f"train_loss={train_metrics['loss']:.4f} "
                    f"val_loss={val_metrics['loss']:.4f} "
                    f"val_recall={val_metrics['recall']:.4f} "
                    f"val_acc={val_metrics['accuracy']:.4f}"
                )
            
            # Track best model (by recall, then by accuracy as tiebreaker)
            if (best_val_metrics is None or
                val_metrics['recall'] > best_val_metrics['recall'] or
                (val_metrics['recall'] == best_val_metrics['recall'] and
                 val_metrics['accuracy'] > best_val_metrics['accuracy'])):
                best_val_metrics = val_metrics.copy()
                best_epoch = epoch
                best_model_state = {
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'epoch': epoch,
                    'metrics': val_metrics
                }
            
            # Early stopping check
            if self.early_stopping(val_metrics):
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch}")
                break
        
        # Save best model checkpoint
        checkpoint_path = self.checkpoint_dir / 'best_model.pt'
        torch.save(best_model_state, checkpoint_path)
        
        if verbose:
            print(f"Best model saved to {checkpoint_path}")
            print(f"Best epoch: {best_epoch}")
            print(f"Best validation metrics:")
            for k, v in best_val_metrics.items():
                print(f"  {k}: {v:.4f}")
        
        return {
            'best_metrics': best_val_metrics,
            'history': history,
            'best_epoch': best_epoch,
            'checkpoint_path': str(checkpoint_path)
        }
    
    def load_checkpoint(self, path: Union[str, Path]) -> None:
        """
        Load model from checkpoint.
        
        Args:
            path: Path to checkpoint file
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"Loaded checkpoint from {path}")
        print(f"  Epoch: {checkpoint['epoch']}")
        print(f"  Metrics: {checkpoint['metrics']}")
    
    def predict(self, data_loader: DataLoader) -> Dict[str, torch.Tensor]:
        """
        Generate predictions on a dataset.
        
        Args:
            data_loader: DataLoader for data to predict on
        
        Returns:
            Dictionary with 'logits', 'probs', 'preds', and optionally 'labels'
        """
        self.model.eval()
        
        all_logits = []
        all_labels = []
        has_labels = False
        
        with torch.no_grad():
            for batch in data_loader:
                # Handle both dict and tuple batch formats
                if isinstance(batch, dict):
                    embeddings = batch['embedding'].to(self.device)
                    if 'label' in batch:
                        all_labels.append(batch['label'])
                        has_labels = True
                else:
                    embeddings = batch[0].to(self.device)
                    if len(batch) > 1:
                        all_labels.append(batch[1])
                        has_labels = True
                
                logits = self.model(embeddings)
                all_logits.append(logits.cpu())
        
        all_logits = torch.cat(all_logits, dim=0)
        probs = torch.sigmoid(all_logits)
        preds = (probs >= 0.5).float()
        
        result = {
            'logits': all_logits,
            'probs': probs,
            'preds': preds
        }
        
        if has_labels:
            result['labels'] = torch.cat(all_labels, dim=0)
        
        return result
    
    def __repr__(self) -> str:
        return (
            f"Trainer("
            f"model={type(self.model).__name__}, "
            f"loss_fn={type(self.loss_fn).__name__}, "
            f"device='{self.device}', "
            f"lr={self.learning_rate})"
        )
