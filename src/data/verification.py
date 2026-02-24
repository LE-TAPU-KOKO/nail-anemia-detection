"""Verification utilities for patient-level data splits."""

from typing import Dict, Set

import numpy as np
import pandas as pd


def verify_no_patient_overlap(
    train_patient_ids: np.ndarray,
    val_patient_ids: np.ndarray,
    test_patient_ids: np.ndarray
) -> bool:
    """
    Verify that there is zero patient overlap between train/val/test splits.
    
    This is a critical check for medical ML - patient overlap would cause
    data leakage and invalidate model evaluation.
    
    Args:
        train_patient_ids: Array of patient IDs in training set.
        val_patient_ids: Array of patient IDs in validation set.
        test_patient_ids: Array of patient IDs in test set.
    
    Returns:
        True if verification passes.
    
    Raises:
        ValueError: If any patient overlap is detected between splits.
    
    Example:
        >>> train_ids = np.array(['P001', 'P002', 'P003'])
        >>> val_ids = np.array(['P004', 'P005'])
        >>> test_ids = np.array(['P006'])
        >>> verify_no_patient_overlap(train_ids, val_ids, test_ids)
        ✓ Verified: 3 train patients, 2 val patients, 1 test patients, zero overlap
        True
    """
    train_set: Set = set(train_patient_ids)
    val_set: Set = set(val_patient_ids)
    test_set: Set = set(test_patient_ids)
    
    # Check all pairs
    train_val_overlap = train_set & val_set
    train_test_overlap = train_set & test_set
    val_test_overlap = val_set & test_set
    
    errors = []
    if train_val_overlap:
        errors.append(f"Train/Val overlap: {train_val_overlap}")
    if train_test_overlap:
        errors.append(f"Train/Test overlap: {train_test_overlap}")
    if val_test_overlap:
        errors.append(f"Val/Test overlap: {val_test_overlap}")
    
    if errors:
        raise ValueError(
            f"Data leakage detected! Patient overlap found:\n" +
            "\n".join(errors)
        )
    
    print(f"[OK] Verified: {len(train_set)} train patients, "
          f"{len(val_set)} val patients, {len(test_set)} test patients, "
          f"zero overlap")
    return True


def verify_class_balance(
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    tolerance: float = 0.1
) -> bool:
    """
    Verify that class distribution is balanced across train/val/test splits.
    
    Args:
        y_train: Labels for training set.
        y_val: Labels for validation set.
        y_test: Labels for test set.
        tolerance: Maximum allowed difference in positive class rate. Defaults to 0.1.
    
    Returns:
        True if class distribution is balanced within tolerance.
    
    Example:
        >>> y_train = np.array([0, 0, 1, 1, 0, 1])
        >>> y_val = np.array([0, 1, 0, 1])
        >>> y_test = np.array([1, 0])
        >>> verify_class_balance(y_train, y_val, y_test)
        Train: 3 positive / 6 total (50.00%)
        Val:   2 positive / 4 total (50.00%)
        Test:  1 positive / 2 total (50.00%)
        ✓ Class distribution balanced across splits
        True
    """
    train_pos_rate = np.mean(y_train) if len(y_train) > 0 else 0.0
    val_pos_rate = np.mean(y_val) if len(y_val) > 0 else 0.0
    test_pos_rate = np.mean(y_test) if len(y_test) > 0 else 0.0
    
    print(f"Train: {np.sum(y_train)} positive / {len(y_train)} total ({train_pos_rate:.2%})")
    print(f"Val:   {np.sum(y_val)} positive / {len(y_val)} total ({val_pos_rate:.2%})")
    print(f"Test:  {np.sum(y_test)} positive / {len(y_test)} total ({test_pos_rate:.2%})")
    
    rates = [train_pos_rate, val_pos_rate, test_pos_rate]
    max_diff = max(rates) - min(rates)
    
    if max_diff > tolerance:
        print(f"[WARN] Class distribution varies by {max_diff:.2%} "
              f"(tolerance: {tolerance:.2%})")
        return False
    
    print(f"[OK] Class distribution balanced across splits (max diff: {max_diff:.2%})")
    return True


def verify_splits(df: pd.DataFrame, splits: Dict) -> bool:
    """
    Comprehensively verify split integrity.
    
    This function runs all verification checks on the splits:
    1. Zero patient overlap between all split pairs
    2. Class balance across splits
    3. All patients are included exactly once
    
    Args:
        df: Full metadata DataFrame with patient_id and label columns.
        splits: Splits dictionary from create_patient_level_splits().
    
    Returns:
        True if all verifications pass.
    
    Raises:
        ValueError: If any verification fails.
    
    Example:
        >>> df = pd.read_csv('data/metadata.csv')
        >>> splits = create_patient_level_splits(df)
        >>> verify_splits(df, splits)
    """
    groups = df['patient_id'].values
    labels = df['label'].values
    
    print("=" * 60)
    print("SPLIT VERIFICATION")
    print("=" * 60)
    
    # 1. Verify test set isolation against all folds
    test_patients = set(groups[splits['test_idx']])
    
    all_passed = True
    for fold in splits['folds']:
        train_patients = set(groups[fold['train_idx']])
        val_patients = set(groups[fold['val_idx']])
        
        try:
            verify_no_patient_overlap(
                np.array(list(train_patients)),
                np.array(list(val_patients)),
                np.array(list(test_patients))
            )
        except ValueError as e:
            print(f"[FAIL] Fold {fold['fold']}: {e}")
            all_passed = False
    
    # 2. Verify all patients are included
    all_split_patients = test_patients.copy()
    for fold in splits['folds']:
        all_split_patients.update(groups[fold['train_idx']])
        all_split_patients.update(groups[fold['val_idx']])
    
    total_patients = len(np.unique(groups))
    if len(all_split_patients) != total_patients:
        print(f"[FAIL] Not all patients included: {len(all_split_patients)}/{total_patients}")
        all_passed = False
    else:
        print(f"[OK] All {total_patients} patients included in splits")
    
    # 3. Verify class balance
    test_labels = labels[splits['test_idx']]
    
    for fold in splits['folds']:
        train_labels = labels[fold['train_idx']]
        val_labels = labels[fold['val_idx']]
        
        print(f"\nFold {fold['fold']}:")
        balanced = verify_class_balance(train_labels, val_labels, test_labels)
        if not balanced:
            all_passed = False
    
    # 4. Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total patients: {splits['total_patients']}")
    print(f"Total images: {splits['total_images']}")
    print(f"Test set: {splits['test_patients']} patients "
          f"({splits['test_pos_rate']:.2%} positive)")
    print(f"Number of CV folds: {len(splits['folds'])}")
    
    if all_passed:
        print("\n[OK] All split verifications passed!")
    else:
        print("\n[FAIL] Some verifications failed - review output above")
    
    return all_passed
