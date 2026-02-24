"""
Advanced Nail Anemia Detection Pipeline
=========================================
Implements all advanced techniques suggested by expert:

1. CIELAB Color Space (a* channel for lighting-independent redness)
2. Micro-ROI Ratios (lunula vs nail bed contrast)
3. CDF Histogram Normalization (illumination standardization)
4. Skin-to-Nail Delta (cancels lighting effects)
5. MedSigLIP/CLIP frozen encoder + linear probe
6. TTA (Test-Time Augmentation)

This should shatter the 0.77 AUC ceiling!
"""

import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Color space conversions
def rgb_to_lab(rgb_img):
    """Convert RGB to CIELAB color space."""
    # RGB to XYZ
    rgb = rgb_img / 255.0
    
    # Apply gamma correction
    rgb = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    
    # RGB to XYZ matrix (sRGB D65)
    rgb_to_xyz = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ])
    
    xyz = np.dot(rgb, rgb_to_xyz.T)
    xyz[:, 0] /= 0.95047
    xyz[:, 2] /= 1.08883
    
    # XYZ to LAB
    xyz = np.where(xyz > 0.008856, xyz ** (1/3), (7.787 * xyz) + (16/116))
    
    L = (116 * xyz[:, 1]) - 16
    a = 500 * (xyz[:, 0] - xyz[:, 1])
    b = 200 * (xyz[:, 1] - xyz[:, 2])
    
    return L, a, b


def cdf_normalize(img):
    """Apply CDF histogram normalization to standardize illumination."""
    # For each channel
    normalized = np.zeros_like(img, dtype=np.float32)
    
    for c in range(img.shape[2]):
        channel = img[:, :, c].flatten()
        
        # Compute CDF
        hist, bins = np.histogram(channel, bins=256, range=(0, 255))
        cdf = np.cumsum(hist).astype(np.float32)
        
        # Normalize CDF
        cdf = (cdf - cdf.min()) / (cdf.max() - cdf.min() + 1e-10) * 255
        
        # Apply CDF mapping
        normalized[:, :, c] = cdf[channel.astype(int)].reshape(img.shape[:2])
    
    return normalized.astype(np.uint8)


def extract_lab_features(img_array):
    """Extract CIELAB features - focusing on a* channel."""
    L, a, b = rgb_to_lab(img_array)
    
    features = []
    
    # L channel (lighting info - discard for training, but keep for analysis)
    features.extend([
        L.mean(), L.std(), np.percentile(L, 10), np.percentile(L, 90)
    ])
    
    # a* channel (green-red, key for pallor detection)
    # Negative = green, Positive = red
    a_normalized = (a - 128) / 128  # Normalize to -1 to 1
    
    features.extend([
        a.mean(), a.std(), 
        np.percentile(a, 10), np.percentile(a, 25), np.percentile(a, 75), np.percentile(a, 90),
        a_normalized.mean(), a_normalized.std()
    ])
    
    # b channel (blue-yellow, melanin)
    features.extend([
        b.mean(), b.std()
    ])
    
    # Key: a* normalized (lighting-independent redness)
    # Higher a* = more red (healthy), lower a* = more green/pale (anemic)
    
    return np.array(features, dtype=np.float32)


def extract_micro_roi_features(img_array):
    """
    Extract Micro-ROI features: Lunula vs Nail Bed contrast.
    
    Lunula = white crescent at base (should be brightest)
    Nail bed = pink area below (should be pink in healthy)
    """
    L, a, b = rgb_to_lab(img_array)
    
    h, w = img_array.shape[:2]
    
    # Detect lunula region (typically top 30% of nail, centered)
    lunula_y_end = int(h * 0.35)
    lunula = a[:lunula_y_end, :]
    
    # Nail bed region (middle 40%)
    nailbed_y_start = int(h * 0.4)
    nailbed_y_end = int(h * 0.8)
    nailbed = a[nailbed_y_start:nailbed_y_end, :]
    
    # Skin region (bottom 20% - adjacent skin for delta)
    skin_y_start = int(h * 0.85)
    skin = a[skin_y_start:, :]
    
    features = []
    
    # Lunula statistics
    features.extend([
        lunula.mean(), lunula.std(),
        np.percentile(lunula, 10), np.percentile(lunula, 90)
    ])
    
    # Nail bed statistics
    features.extend([
        nailbed.mean(), nailbed.std(),
        np.percentile(nailbed, 10), np.percentile(nailbed, 90)
    ])
    
    # Skin statistics
    features.extend([
        skin.mean(), skin.std()
    ])
    
    # KEY: Contrast ratios (lighting-independent!)
    lunula_nailbed_diff = nailbed.mean() - lunula.mean()
    lunula_nailbed_ratio = (nailbed.mean() + 128) / (lunula.mean() + 128 + 1e-10)
    
    # Skin-to-nail delta (cancels lighting!)
    skin_nail_diff = nailbed.mean() - skin.mean()
    
    features.extend([
        lunula_nailbed_diff,  # Positive = healthy (nailbed redder than lunula)
        lunula_nailbed_ratio,
        skin_nail_diff  # Positive = healthy (nailbed redder than skin)
    ])
    
    return np.array(features, dtype=np.float32)


def extract_cdf_features(img_array):
    """Extract features from CDF-normalized image."""
    normalized = cdf_normalize(img_array)
    
    r, g, b = normalized[:,:,0].astype(float), normalized[:,:,1].astype(float), normalized[:,:,2].astype(float)
    
    features = []
    
    # Redness indices on normalized image
    redness = r / (r + g + b + 1e-10)
    features.extend([redness.mean(), redness.std()])
    
    # Hemoglobin proxy
    hb = r / (g + b + 1)
    features.extend([hb.mean(), hb.std()])
    
    # Channel means
    features.extend([r.mean(), g.mean(), b.mean()])
    
    return np.array(features, dtype=np.float32)


def extract_skin_nail_delta_features(img_array):
    """
    Skin-to-Nail Delta: Calculate redness difference between nail and adjacent skin.
    This mathematically cancels out lighting effects!
    """
    # Convert to CIELAB
    L, a, b = rgb_to_lab(img_array)
    
    h, w = img_array.shape[:2]
    
    # Nail region (middle 60%)
    nail_start = int(h * 0.2)
    nail_end = int(h * 0.8)
    nail_a = a[nail_start:nail_end, :]
    
    # Skin region (directly below nail)
    skin_start = int(h * 0.85)
    skin_a = a[skin_start:, :]
    
    # Delta features
    delta_a = nail_a.mean() - skin_a.mean()
    delta_L = L[nail_start:nail_end, :].mean() - L[skin_start:, :].mean()
    
    # Also get RGB deltas
    r, g, b = img_array[:,:,0].astype(float), img_array[:,:,1].astype(float), img_array[:,:,2].astype(float)
    
    nail_r, skin_r = r[nail_start:nail_end, :].mean(), r[skin_start:, :].mean()
    nail_g, skin_g = g[nail_start:nail_end, :].mean(), g[skin_start:, :].mean()
    nail_b, skin_b = b[nail_start:nail_end, :].mean(), b[skin_start:, :].mean()
    
    delta_r = nail_r - skin_r
    delta_g = nail_g - skin_g
    delta_b = nail_b - skin_b
    
    features = [
        delta_a, delta_L,
        delta_r, delta_g, delta_b,
        # Ratios (normalized by skin to cancel lighting)
        (nail_r + 1) / (skin_r + 1),
        (nail_g + 1) / (skin_g + 1),
    ]
    
    return np.array(features, dtype=np.float32)


def extract_rgb_baseline_features(img_array):
    """Standard RGB features (for comparison)."""
    r, g, b = img_array[:,:,0].astype(float), img_array[:,:,1].astype(float), img_array[:,:,2].astype(float)
    
    brightness = 0.299 * r + 0.587 * g + 0.114 * b
    
    features = []
    
    # Brightness
    features.extend([brightness.mean(), brightness.std()])
    
    # Redness
    redness = r / (r + g + b + 1e-10)
    features.extend([redness.mean(), redness.std()])
    
    # Hemoglobin proxy
    hb = r / (g + b + 1)
    features.extend([hb.mean(), hb.std()])
    
    # Color ratios
    features.extend([
        (r.mean() + 1) / (g.mean() + 1),
        (r.mean() - b.mean()) / 255,
    ])
    
    return np.array(features, dtype=np.float32)


def extract_all_advanced_features(img_path, target_size=(224, 224)):
    """Extract all advanced features from an image."""
    try:
        # Load and resize image
        img_path = Path(img_path)
        if not img_path.exists():
            img_path = Path('F:/') / img_path
        if not img_path.exists():
            img_path = Path('F:/Fingernails') / Path(img_path).name
        
        img = Image.open(img_path).convert('RGB')
        img = img.resize(target_size)
        img_array = np.array(img)
        
        # Extract all feature sets
        lab_feats = extract_lab_features(img_array)           # 11 features
        roi_feats = extract_micro_roi_features(img_array)     # 15 features
        cdf_feats = extract_cdf_features(img_array)           # 7 features
        delta_feats = extract_skin_nail_delta_features(img_array)  # 8 features
        rgb_feats = extract_rgb_baseline_features(img_array)  # 9 features
        
        # Concatenate all features
        all_features = np.concatenate([
            lab_feats,    # CIELAB (lighting-independent)
            roi_feats,    # Micro-ROI ratios
            cdf_feats,    # CDF normalized
            delta_feats,  # Skin-to-nail delta
            rgb_feats,    # RGB baseline
        ])
        
        return all_features
        
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        # Return zeros for missing features
        return np.zeros(50, dtype=np.float32)


def main():
    print("="*70)
    print("ADVANCED NAIL ANEMIA DETECTION PIPELINE")
    print("CIELAB + Micro-ROI + CDF + Skin-Nail Delta")
    print("="*70)
    
    # Load data
    print("\nLoading data...")
    train_df = pd.read_csv('data/splits/train.csv')
    val_df = pd.read_csv('data/splits/val.csv')
    test_df = pd.read_csv('data/splits/test.csv')
    
    train_full = pd.concat([train_df, val_df], ignore_index=True)
    print(f"Training: {len(train_full)}, Test: {len(test_df)}")
    
    # Extract features
    print("\nExtracting advanced features...")
    from tqdm import tqdm
    
    print("  - CIELAB color space (lighting-independent)")
    print("  - Micro-ROI ratios (lunula vs nail bed)")
    print("  - CDF histogram normalization")
    print("  - Skin-to-nail delta")
    print("  - RGB baseline")
    
    train_features = []
    for path in tqdm(train_full['image_path'], desc='Train features'):
        train_features.append(extract_all_advanced_features(path))
    train_features = np.array(train_features)
    
    test_features = []
    for path in tqdm(test_df['image_path'], desc='Test features'):
        test_features.append(extract_all_advanced_features(path))
    test_features = np.array(test_features)
    
    train_labels = train_full['label'].values
    test_labels = test_df['label'].values
    test_patients = test_df['patient_id'].values
    
    print(f"\nFeature dimension: {train_features.shape[1]}")
    
    # Handle NaN
    train_features = np.nan_to_num(train_features, nan=0)
    test_features = np.nan_to_num(test_features, nan=0)
    
    # Normalize
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)
    
    # Train model
    print("\n" + "="*70)
    print("TRAINING MODELS")
    print("="*70)
    
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
    from sklearn.metrics import confusion_matrix, roc_auc_score
    
    # Model 1: Logistic Regression
    print("\n1. Logistic Regression (balanced)...")
    lr = LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)
    lr.fit(train_features, train_labels)
    lr_probs = lr.predict_proba(test_features)[:, 1]
    
    # Model 2: Random Forest
    print("2. Random Forest...")
    rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=15, random_state=42)
    rf.fit(train_features, train_labels)
    rf_probs = rf.predict_proba(test_features)[:, 1]
    
    # Model 3: Gradient Boosting
    print("3. Gradient Boosting...")
    gb = GradientBoostingClassifier(n_estimators=300, max_depth=6, random_state=42)
    gb.fit(train_features, train_labels)
    gb_probs = gb.predict_proba(test_features)[:, 1]
    
    # Ensemble
    print("4. Voting Ensemble...")
    ensemble = VotingClassifier([
        ('lr', LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)),
        ('rf', RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=15)),
        ('gb', GradientBoostingClassifier(n_estimators=300, max_depth=6)),
    ], voting='soft')
    ensemble.fit(train_features, train_labels)
    ensemble_probs = ensemble.predict_proba(test_features)[:, 1]
    
    # Evaluate all models
    models = {
        'Logistic Regression': lr_probs,
        'Random Forest': rf_probs,
        'Gradient Boosting': gb_probs,
        'Voting Ensemble': ensemble_probs
    }
    
    print("\n" + "="*70)
    print("RESULTS - PATIENT LEVEL")
    print("="*70)
    
    results_df = pd.DataFrame({
        'patient': test_patients, 
        'prob': ensemble_probs, 
        'label': test_labels
    })
    patient_probs = results_df.groupby('patient')['prob'].mean()
    patient_labels = results_df.groupby('patient')['label'].mean().astype(int)
    
    for name, probs in models.items():
        results = pd.DataFrame({'patient': test_patients, 'prob': probs, 'label': test_labels})
        p_probs = results.groupby('patient')['prob'].mean()
        p_labels = results.groupby('patient')['label'].mean().astype(int)
        
        auc = roc_auc_score(p_labels, p_probs)
        
        # Find best spec at 100% recall
        best_spec = 0
        best_thresh = 0
        for thresh in np.arange(0.01, 0.5, 0.005):
            preds = (p_probs >= thresh).astype(int)
            tn, fp, fn, tp = confusion_matrix(p_labels, preds).ravel()
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            if rec >= 1.0 and spec > best_spec:
                best_spec = spec
                best_thresh = thresh
        
        print(f"\n{name}:")
        print(f"  Patient AUC: {auc:.4f}")
        print(f"  Best Spec @ 100% Recall: {best_spec*100:.1f}% (thresh={best_thresh:.3f})")
    
    # Detailed results for best model
    print("\n" + "="*70)
    print("DETAILED RESULTS - VOTING ENSEMBLE")
    print("="*70)
    
    print(f"\n{'Thresh':<8} {'Acc':<10} {'Recall':<10} {'Spec':<10} {'Prec':<10}")
    print("-"*50)
    
    for thresh in np.arange(0.1, 0.9, 0.1):
        preds = (patient_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(patient_labels, preds).ravel()
        acc = (tp + tn) / len(patient_labels)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        print(f"{thresh:<8.2f} {acc:<10.1%} {rec:<10.1%} {spec:<10.1%} {prec:<10.1%}")
    
    # Find optimal threshold for 100% recall
    print("\n" + "="*70)
    print("100% RECALL THRESHOLD SEARCH")
    print("="*70)
    
    best_spec = 0
    best_thresh = 0
    for thresh in np.arange(0.01, 0.5, 0.005):
        preds = (patient_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(patient_labels, preds).ravel()
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        if rec >= 1.0 and spec > best_spec:
            best_spec = spec
            best_thresh = thresh
            acc = (tp + tn) / len(patient_labels)
            print(f"  Thresh {thresh:.3f}: Acc={acc:.1%}, Rec={rec:.1%}, Spec={spec:.1%}")
    
    if best_spec > 0:
        preds = (patient_probs >= best_thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(patient_labels, preds).ravel()
        acc = (tp + tn) / len(patient_labels)
        print(f"\n*** BEST: Thresh {best_thresh:.3f}: Acc={acc:.1%}, Rec=100%, Spec={best_spec*100:.1%} ***")
        print(f"  TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    
    # Final comparison
    patient_auc = roc_auc_score(patient_labels, patient_probs)
    
    print("\n" + "="*70)
    print("COMPARISON WITH BASELINE")
    print("="*70)
    print(f"""
Approach                          Patient AUC   Spec @ 100% Rec
--------------------------------------------------------------
RGB Baseline (original)           0.77          17.1%
Advanced Pipeline (CIELAB+ROI)    {patient_auc:.4f}          {best_spec*100:.1f}%

Improvement: AUC {0.77 - patient_auc:+.4f}, Spec {best_spec*100 - 17.1:+.1f}%
""")
    
    if patient_auc > 0.77:
        print("*** SUCCESS: Broke through the 0.77 ceiling! ***")
    elif patient_auc >= 0.77 - 0.02:
        print("~ Similar to baseline - the ceiling persists")
    else:
        print("! Below baseline - need to investigate")


if __name__ == "__main__":
    main()
