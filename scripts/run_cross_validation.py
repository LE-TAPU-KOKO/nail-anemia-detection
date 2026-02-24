#!/usr/bin/env python
"""
Run 5-fold cross-validation with ensemble training and threshold optimization.

This script runs cross-validation with patient-level splits, trains an ensemble
of models per fold, aggregates predictions, and optimizes the decision threshold
for target recall (default: 100%).

Usage:
    python scripts/run_cross_validation.py --embeddings data/embeddings.npz --output-dir results/cv1
    
    # With custom settings:
    python scripts/run_cross_validation.py \\
        --embeddings data/embeddings.npz \\
        --output-dir results/cv1 \\
        --n-folds 5 \\
        --n-models 5 \\
        --loss recall_focused \\
        --pos-weight 10.0 \\
        --target-recall 1.0 \\
        --epochs 100

Arguments:
    --embeddings: Path to pre-computed embeddings .npz file
    --output-dir: Directory for checkpoints and results
    --n-folds: Number of CV folds (default: 5)
    --n-models: Ensemble size per fold (default: 1, set >1 for ensemble)
    --loss: Loss function ('weighted_bce', 'focal', 'recall_focused')
    --pos-weight: Positive class weight (default: 5.0)
    --target-recall: Target recall for threshold tuning (default: 1.0)
    --hidden-dim: Hidden layer dimension (default: 512)
    --learning-rate: Learning rate (default: 1e-3)
    --epochs: Max epochs per fold (default: 50)
    --batch-size: Batch size (default: 32)
    --patience: Early stopping patience (default: 10)
    --device: 'cuda' or 'cpu' (default: auto-detect)
    --seed: Random seed (default: 42)

Outputs:
    - {output_dir}/fold_{i}_best.pt: Best model for each fold
    - {output_dir}/cv_results.json: Full CV results
    - {output_dir}/threshold.json: Optimized threshold
    - {output_dir}/cv_summary.txt: Human-readable summary
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import RANDOM_SEED
from src.evaluation import find_threshold_for_recall, ThresholdOptimizer
from src.evaluation.cross_validation import CrossValidator, run_cross_validation
from src.features import load_embeddings
from src.utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(
        description='Run cross-validation with threshold optimization.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic 5-fold CV
  python scripts/run_cross_validation.py --embeddings data/embeddings.npz --output-dir results/cv1

  # With ensemble (5 models per fold) and recall-focused loss
  python scripts/run_cross_validation.py \\
      --embeddings data/embeddings.npz \\
      --output-dir results/cv_high_recall \\
      --n-models 5 \\
      --loss recall_focused \\
      --pos-weight 10.0 \\
      --target-recall 1.0
        """
    )
    
    # Required arguments
    parser.add_argument(
        '--embeddings', type=str, required=True,
        help='Path to pre-computed embeddings .npz file'
    )
    parser.add_argument(
        '--output-dir', type=str, default='results/cv',
        help='Directory for checkpoints and results (default: results/cv)'
    )
    
    # CV arguments
    parser.add_argument(
        '--n-folds', type=int, default=5,
        help='Number of CV folds (default: 5)'
    )
    parser.add_argument(
        '--n-models', type=int, default=1,
        help='Ensemble size per fold (default: 1, no ensemble)'
    )
    
    # Model arguments
    parser.add_argument(
        '--hidden-dim', type=int, default=512,
        help='Hidden layer dimension (default: 512, 0 for pure linear)'
    )
    parser.add_argument(
        '--dropout', type=float, default=0.3,
        help='Dropout rate (default: 0.3)'
    )
    parser.add_argument(
        '--input-dim', type=int, default=2048,
        help='Input embedding dimension (default: 2048)'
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
    
    # Threshold optimization
    parser.add_argument(
        '--target-recall', type=float, default=1.0,
        help='Target recall for threshold tuning (default: 1.0 = 100%%)'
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
        help='Maximum epochs per fold (default: 50)'
    )
    parser.add_argument(
        '--batch-size', type=int, default=32,
        help='Batch size (default: 32)'
    )
    parser.add_argument(
        '--patience', type=int, default=10,
        help='Early stopping patience (default: 10)'
    )
    
    # System arguments
    parser.add_argument(
        '--device', type=str, default='auto',
        help='Device: cuda, cpu, or auto (default: auto)'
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
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load embeddings
    print(f"Loading embeddings from {args.embeddings}...")
    data = load_embeddings(args.embeddings)
    embeddings = data['embeddings']
    labels = data['labels']
    patient_ids = data['patient_ids']
    
    print(f"Loaded {len(embeddings)} embeddings from {len(np.unique(patient_ids))} patients")
    print(f"Class distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    print()
    
    # Run cross-validation
    print(f"Running {args.n_folds}-fold cross-validation...")
    print(f"Device: {device}")
    print()
    
    cv = CrossValidator(
        n_splits=args.n_folds,
        model_config={
            'input_dim': args.input_dim,
            'hidden_dim': args.hidden_dim,
            'dropout': args.dropout,
            'use_hidden': args.hidden_dim > 0
        },
        trainer_config={
            'learning_rate': args.learning_rate,
            'weight_decay': args.weight_decay,
            'early_stopping_patience': args.patience,
            'loss_type': args.loss,
            'pos_weight': args.pos_weight
        },
        output_dir=str(output_dir),
        device=device,
        seed=args.seed
    )
    
    result = cv.run(embeddings, labels, patient_ids, num_epochs=args.epochs, verbose=True)
    
    # Optimize threshold
    print()
    print("=" * 60)
    print("OPTIMIZING THRESHOLD")
    print("=" * 60)
    
    threshold, threshold_info = find_threshold_for_recall(
        result.all_val_probs,
        result.all_val_labels,
        target_recall=args.target_recall
    )
    
    print(f"Target recall: {args.target_recall:.1%}")
    print(f"Optimized threshold: {threshold:.4f}")
    print()
    print("Metrics at optimized threshold:")
    for k, v in threshold_info.items():
        if k != 'threshold':
            print(f"  {k}: {v:.4f}")
    
    # Print summary
    print()
    print("=" * 60)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 60)
    print(f"Folds: {args.n_folds}")
    print(f"Ensemble size: {args.n_models} per fold")
    print("-" * 60)
    print("Validation Metrics (mean +/- std):")
    print(f"  Accuracy:  {result.mean_metrics['accuracy']:.4f} +/- {result.std_metrics['accuracy']:.4f}")
    print(f"  Recall:    {result.mean_metrics['recall']:.4f} +/- {result.std_metrics['recall']:.4f}")
    print(f"  Precision: {result.mean_metrics['precision']:.4f} +/- {result.std_metrics['precision']:.4f}")
    print(f"  F2-Score:  {result.mean_metrics['f2']:.4f} +/- {result.std_metrics['f2']:.4f}")
    print(f"  AUC:       {result.mean_metrics['auc']:.4f} +/- {result.std_metrics['auc']:.4f}")
    print("-" * 60)
    print(f"Optimized Threshold: {threshold:.4f}")
    print("At optimized threshold:")
    print(f"  Recall:     {threshold_info['recall']:.4f}")
    print(f"  Specificity: {threshold_info['specificity']:.4f}")
    print(f"  Accuracy:   {threshold_info['accuracy']:.4f}")
    print("=" * 60)
    
    # Save results
    results_dict = {
        'args': vars(args),
        'n_folds': args.n_folds,
        'n_models': args.n_models,
        'mean_metrics': result.mean_metrics,
        'std_metrics': result.std_metrics,
        'fold_results': [
            {
                'fold': fr.fold,
                'best_epoch': fr.best_epoch,
                'val_metrics': fr.val_metrics
            }
            for fr in result.fold_results
        ],
        'optimized_threshold': threshold,
        'threshold_metrics': threshold_info
    }
    
    results_path = output_dir / 'cv_results.json'
    with open(results_path, 'w') as f:
        json.dump(results_dict, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
    print(f"Results saved to: {results_path}")
    
    # Save threshold
    threshold_path = output_dir / 'threshold.json'
    with open(threshold_path, 'w') as f:
        json.dump({
            'threshold': threshold,
            'target_recall': args.target_recall,
            'metrics': threshold_info
        }, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
    print(f"Threshold saved to: {threshold_path}")
    
    # Save summary
    summary_lines = [
        "=" * 60,
        "CROSS-VALIDATION SUMMARY",
        "=" * 60,
        f"Embeddings: {args.embeddings}",
        f"Folds: {args.n_folds}",
        f"Ensemble: {args.n_models} models per fold",
        f"Loss: {args.loss} (pos_weight={args.pos_weight})",
        "",
        "Per-Fold Results:",
    ]
    
    for fr in result.fold_results:
        summary_lines.append(
            f"  Fold {fr.fold}: "
            f"recall={fr.val_metrics['recall']:.4f}, "
            f"acc={fr.val_metrics['accuracy']:.4f}"
        )
    
    summary_lines.extend([
        "",
        "Mean Metrics:",
        f"  Accuracy:  {result.mean_metrics['accuracy']:.4f} +/- {result.std_metrics['accuracy']:.4f}",
        f"  Recall:    {result.mean_metrics['recall']:.4f} +/- {result.std_metrics['recall']:.4f}",
        f"  Precision: {result.mean_metrics['precision']:.4f} +/- {result.std_metrics['precision']:.4f}",
        f"  F2-Score:  {result.mean_metrics['f2']:.4f} +/- {result.std_metrics['f2']:.4f}",
        f"  AUC:       {result.mean_metrics['auc']:.4f} +/- {result.std_metrics['auc']:.4f}",
        "",
        "Optimized Threshold:",
        f"  Threshold: {threshold:.4f}",
        f"  Recall:    {threshold_info['recall']:.4f}",
        f"  Specificity: {threshold_info['specificity']:.4f}",
        "=" * 60,
    ])
    
    summary_path = output_dir / 'cv_summary.txt'
    with open(summary_path, 'w') as f:
        f.write('\n'.join(summary_lines))
    print(f"Summary saved to: {summary_path}")


if __name__ == '__main__':
    main()
