#!/usr/bin/env python3
"""
Feature extraction script for nail anemia detection.

Extracts embeddings from all images in the dataset using a frozen
pre-trained backbone (ResNet50 by default).

Usage:
    python scripts/extract_features.py --metadata data/metadata.csv --output data/embeddings.npz
    python scripts/extract_features.py --metadata data/metadata.csv --output data/embeddings.npz --device cuda
    python scripts/extract_features.py --metadata data/metadata.csv --output data/embeddings.npz --model resnet101
"""

import argparse
import time
from pathlib import Path

import pandas as pd

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features import FeatureExtractor, precompute_all_embeddings
from src.preprocessing import get_val_transforms


def main():
    parser = argparse.ArgumentParser(
        description='Extract features from nail images using frozen backbone'
    )
    parser.add_argument(
        '--metadata',
        type=str,
        required=True,
        help='Path to metadata CSV with image_path, patient_id, label columns'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Path to output embeddings file (.npz)'
    )
    parser.add_argument(
        '--image-dir',
        type=str,
        default=None,
        help='Base directory for images (prepended to image_path)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='resnet50',
        choices=['resnet50', 'resnet101', 'resnet34'],
        help='Model architecture to use (default: resnet50)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to run extraction on (default: cuda)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for extraction (default: 32)'
    )
    
    args = parser.parse_args()
    
    # Print configuration
    print("=" * 60)
    print("FEATURE EXTRACTION")
    print("=" * 60)
    print(f"Metadata: {args.metadata}")
    print(f"Output: {args.output}")
    print(f"Model: {args.model}")
    print(f"Device: {args.device}")
    print(f"Batch size: {args.batch_size}")
    print()
    
    # Check if metadata exists
    metadata_path = Path(args.metadata)
    if not metadata_path.exists():
        print(f"[ERROR] Metadata file not found: {metadata_path}")
        return 1
    
    # Load metadata
    print("Loading metadata...")
    df = pd.read_csv(metadata_path)
    print(f"  - {len(df)} images")
    print(f"  - {df['patient_id'].nunique()} patients")
    print(f"  - Class distribution: {df['label'].value_counts().to_dict()}")
    print()
    
    # Create extractor
    print("Initializing feature extractor...")
    extractor = FeatureExtractor(model_name=args.model, device=args.device)
    print(f"  - Embedding dimension: {extractor.get_embedding_dim()}")
    print()
    
    # Extract features
    print("Extracting features...")
    start_time = time.time()
    
    output_path = precompute_all_embeddings(
        metadata_df=df,
        extractor=extractor,
        output_path=args.output,
        image_dir=args.image_dir,
        transform=get_val_transforms(),
        batch_size=args.batch_size
    )
    
    elapsed = time.time() - start_time
    print()
    
    # Print summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Embeddings saved to: {output_path}")
    print(f"Extraction time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Throughput: {len(df)/elapsed:.1f} images/sec")
    print()
    
    return 0


if __name__ == '__main__':
    exit(main())
