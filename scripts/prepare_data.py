#!/usr/bin/env python
"""
Prepare dataset from Fingernails folder.

Creates:
1. data/manifest.csv - Image paths, patient IDs, labels
2. data/splits/train.csv, val.csv, test.csv - StratifiedGroupKFold splits

Usage:
    python scripts/prepare_data.py
"""

import os
import re
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold


def extract_patient_id(filename: str) -> str:
    """Extract patient ID from filename."""
    # Remove file extension
    name = Path(filename).stem
    
    # Remove augmentation suffix like "(2)", "(10)", etc.
    name = re.sub(r'\s*\(\d+\)$', '', name)
    
    # Remove variant suffixes like "FV", "RA"
    name = re.sub(r'(FV|RA)$', '', name)
    
    return name


def get_label(filename: str) -> int:
    """Get label from filename (1=anemic, 0=non-anemic)."""
    filename = filename.lower()
    
    # Anemic patterns
    if 'anemic-fn' in filename or 'anemic-fin' in filename:
        return 1
    # Non-anemic patterns
    elif 'non-anemic' in filename or filename.startswith('non-'):
        return 0
    # Typo variant
    elif 'anmeic' in filename:
        return 1
    else:
        # Default to checking prefix
        return 1 if 'anemic' in filename else 0


def main():
    # Paths
    data_dir = Path('Fingernails')
    output_dir = Path('data')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect all images
    images = []
    for ext in ['*.png', '*.jpg', '*.jpeg']:
        images.extend(data_dir.glob(ext))
    
    print(f"Found {len(images)} images")
    
    # Build manifest
    records = []
    for img_path in images:
        filename = img_path.name
        patient_id = extract_patient_id(filename)
        label = get_label(filename)
        
        # Relative path for portability
        rel_path = str(img_path)
        
        records.append({
            'image_path': rel_path,
            'patient_id': patient_id,
            'label': label,
            'filename': filename
        })
    
    df = pd.DataFrame(records)
    
    # Print summary
    print(f"\n=== DATASET SUMMARY ===")
    print(f"Total images: {len(df)}")
    print(f"Unique patients: {df['patient_id'].nunique()}")
    print(f"\nClass distribution:")
    print(df['label'].value_counts().rename({0: 'Non-anemic', 1: 'Anemic'}))
    
    # Create splits using StratifiedGroupKFold
    # 70% train, 15% val, 15% test
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    X = df.index.values
    y = df['label'].values
    groups = df['patient_id'].values
    
    # Get splits
    splits = list(sgkf.split(X, y, groups))
    
    # Use first split for train, second for val, third for test
    # Actually, let's do 70/15/15 split
    
    # First, split into train+val and test (85/15)
    train_val_idx, test_idx = splits[0]
    
    # Then split train+val into train and val
    df_train_val = df.iloc[train_val_idx].copy()
    
    # StratifiedGroupKFold on the remaining
    sgkf2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    X_tv = df_train_val.index.values
    y_tv = df_train_val['label'].values
    groups_tv = df_train_val['patient_id'].values
    
    train_val_splits = list(sgkf2.split(X_tv, y_tv, groups_tv))
    
    # Use ~82% of train_val for training, ~18% for val (results in ~70/15/15 overall)
    train_idx_rel, val_idx_rel = train_val_splits[0]
    
    # Map back to original indices
    train_idx = df_train_val.iloc[train_idx_rel].index.values
    val_idx = df_train_val.iloc[val_idx_rel].index.values
    
    # Create split dataframes
    df_train = df.iloc[train_idx].copy()
    df_val = df.iloc[val_idx].copy()
    df_test = df.iloc[test_idx].copy()
    
    # Add split column
    df['split'] = 'train'
    df.loc[val_idx, 'split'] = 'val'
    df.loc[test_idx, 'split'] = 'test'
    
    print(f"\n=== SPLIT SUMMARY ===")
    print(f"Train: {len(df_train)} images, {df_train['patient_id'].nunique()} patients")
    print(f"  - Anemic: {(df_train['label']==1).sum()}, Non-anemic: {(df_train['label']==0).sum()}")
    print(f"Val: {len(df_val)} images, {df_val['patient_id'].nunique()} patients")
    print(f"  - Anemic: {(df_val['label']==1).sum()}, Non-anemic: {(df_val['label']==0).sum()}")
    print(f"Test: {len(df_test)} images, {df_test['patient_id'].nunique()} patients")
    print(f"  - Anemic: {(df_test['label']==1).sum()}, Non-anemic: {(df_test['label']==0).sum()}")
    
    # Verify no patient leakage
    train_patients = set(df_train['patient_id'])
    val_patients = set(df_val['patient_id'])
    test_patients = set(df_test['patient_id'])
    
    train_val_leak = train_patients & val_patients
    train_test_leak = train_patients & test_patients
    val_test_leak = val_patients & test_patients
    
    print(f"\n=== LEAKAGE CHECK ===")
    print(f"Train-Val overlap: {len(train_val_leak)} patients")
    print(f"Train-Test overlap: {len(train_test_leak)} patients")
    print(f"Val-Test overlap: {len(val_test_leak)} patients")
    
    if train_val_leak or train_test_leak or val_test_leak:
        print("WARNING: Patient leakage detected!")
    else:
        print("[OK] No patient leakage - splits are clean!")
    
    # Save files
    splits_dir = output_dir / 'splits'
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    # Save full manifest
    df.to_csv(output_dir / 'manifest.csv', index=False)
    print(f"\nSaved: {output_dir / 'manifest.csv'}")
    
    # Save split files
    df_train[['image_path', 'patient_id', 'label']].to_csv(splits_dir / 'train.csv', index=False)
    df_val[['image_path', 'patient_id', 'label']].to_csv(splits_dir / 'val.csv', index=False)
    df_test[['image_path', 'patient_id', 'label']].to_csv(splits_dir / 'test.csv', index=False)
    
    print(f"Saved: {splits_dir / 'train.csv'}")
    print(f"Saved: {splits_dir / 'val.csv'}")
    print(f"Saved: {splits_dir / 'test.csv'}")
    
    print("\n[OK] Data preparation complete!")


if __name__ == '__main__':
    main()
