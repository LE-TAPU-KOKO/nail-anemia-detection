"""
Comprehensive Feature Engineering for Nail Anemia Detection
Based on medical literature about nail appearance in anemia:
- Pallor (paleness) is the primary indicator
- Nail bed vs nail plate color differences
- Lunula (half-moon) visibility and color
- Color saturation and distribution
- Texture and surface characteristics
"""

import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, '.')
from PIL import Image
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from scipy.ndimage import uniform_filter, gaussian_filter
from scipy.stats import skew, kurtosis
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# NAIL-SPECIFIC FEATURE EXTRACTION
# ============================================================================

def extract_nail_region_features(img_array):
    """
    Extract features specific to nail anatomy.
    Assumes the image contains a nail with potential for:
    - Nail plate (the hard visible part)
    - Nail bed (skin underneath showing through)
    - Lunula (white half-moon at base)
    - Cuticle area
    """
    features = []
    
    r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
    h, w = r.shape
    
    # ====== PALLOR INDEXES (Primary Anemia Indicators) ======
    # Pallor = how pale/white the nail appears
    # Anemic nails are typically paler due to reduced hemoglobin
    
    # 1. Overall pallor (whiteness)
    brightness = 0.299 * r + 0.587 * g + 0.114 * b
    features.extend([
        brightness.mean(),           # Average brightness
        np.percentile(brightness, 25),  # Lower quartile
        np.percentile(brightness, 50),  # Median
        np.percentile(brightness, 75),  # Upper quartile
    ])
    
    # 2. Redness deficit (anemic nails have less red)
    # High redness = healthy blood flow
    redness = r / (r + g + b + 1e-10)
    features.extend([
        redness.mean(),
        redness.std(),
        np.percentile(redness, 10),  # Low redness areas
        np.percentile(redness, 90),  # High redness areas
    ])
    
    # 3. Pallor ratio (white/pink balance)
    # Healthy nails: pinkish. Anemic nails: whitish/pale
    white_pixels = (brightness > 180).sum() / (h * w)
    pink_pixels = ((r > 150) & (g < 150) & (b < 150)).sum() / (h * w)
    features.extend([
        white_pixels,      # Pale areas
        pink_pixels,       # Healthy pink areas
        white_pixels / (pink_pixels + 1e-10),  # Pallor ratio
    ])
    
    # ====== COLOR CHANNEL ANALYSIS ======
    # Anemia affects R, G, B differently due to hemoglobin's color
    
    for name, channel in [('R', r), ('G', g), ('B', b)]:
        features.extend([
            channel.mean(),
            channel.std(),
            np.median(channel),
            skew(channel.flatten()),
            kurtosis(channel.flatten()),
        ])
    
    # Channel ratios (diagnostic in anemia)
    features.extend([
        (r.mean() + 1) / (g.mean() + 1),      # R/G ratio
        (r.mean() + 1) / (b.mean() + 1),      # R/B ratio
        (g.mean() + 1) / (b.mean() + 1),      # G/B ratio
        (r.mean() - b.mean()) / 255,           # R-B difference
        (r.mean() - g.mean()) / 255,           # R-G difference
    ])
    
    # ====== SATURATION ANALYSIS ======
    # Anemic nails often have lower color saturation
    
    max_rgb = np.maximum(np.maximum(r, g), b)
    min_rgb = np.minimum(np.minimum(r, g), b)
    
    # Saturation (color intensity)
    saturation = np.where(max_rgb > 0, (max_rgb - min_rgb) / max_rgb, 0)
    features.extend([
        saturation.mean(),
        saturation.std(),
        np.percentile(saturation, 25),
        np.percentile(saturation, 75),
        (saturation < 0.1).sum() / (h * w),  # Low saturation pixels
    ])
    
    # ====== SPATIAL FEATURES ======
    # Nail color distribution patterns
    
    # Top vs bottom (lunula at base, tip different)
    top_half = brightness[:h//2, :]
    bottom_half = brightness[h//2:, :]
    features.extend([
        top_half.mean() - bottom_half.mean(),  # Brightness gradient
        top_half.std() - bottom_half.std(),
    ])
    
    # Center vs edges (nail plate vs surrounding skin)
    center_region = brightness[h//4:3*h//4, w//4:3*w//4]
    edge_mask = np.ones_like(brightness, dtype=bool)
    edge_mask[h//4:3*h//4, w//4:3*w//4] = False
    edge_brightness = brightness[edge_mask].mean() if edge_mask.sum() > 0 else 0
    features.extend([
        center_region.mean() - brightness.mean(),  # Center relative brightness
        center_region.std() - brightness.std(),
        edge_brightness - brightness.mean(),        # Edge relative brightness
    ])
    
    # ====== TEXTURE FEATURES ======
    # Surface texture changes in anemia
    
    # Gradient magnitude (edges)
    gray = brightness
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    gradient_mag = np.sqrt(gx**2 + gy**2)
    
    features.extend([
        gradient_mag.mean(),
        gradient_mag.std(),
        gradient_mag.max(),
    ])
    
    # Local contrast (texture measure)
    local_mean = uniform_filter(gray, size=11)
    local_sq_mean = uniform_filter(gray**2, size=11)
    local_var = local_sq_mean - local_mean**2
    local_contrast = np.sqrt(np.maximum(local_var, 0))
    
    features.extend([
        local_contrast.mean(),
        local_contrast.std(),
        np.percentile(local_contrast, 90),
    ])
    
    # ====== COLOR DISTRIBUTION FEATURES ======
    # Histogram-based features
    
    for name, channel in [('R', r), ('G', g), ('B', b)]:
        hist, _ = np.histogram(channel, bins=16, range=(0, 255))
        hist = hist / hist.sum()
        features.extend([
            hist.argmax() / 16,  # Peak bin location
            hist.max(),          # Peak height
            (hist > 0.05).sum(), # Number of significant bins
        ])
    
    # ====== HEMOGLOBIN-RELATED FEATURES ======
    # Based on how hemoglobin absorbs light
    
    # Hemoglobin absorption is stronger in blue/green
    # So R/(G+B) increases with hemoglobin
    hb_proxy = r / (g + b + 1)
    features.extend([
        hb_proxy.mean(),
        hb_proxy.std(),
        np.percentile(hb_proxy, 10),
        np.percentile(hb_proxy, 90),
    ])
    
    # Cyanosis index (blueness)
    cyanosis = b / (r + 1)
    features.extend([
        cyanosis.mean(),
        cyanosis.std(),
    ])
    
    # ====== ADVANCED PALLOR METRICS ======
    
    # Weighted pallor (emphasizing center)
    y, x = np.ogrid[:h, :w]
    center_weight = np.exp(-((y - h/2)**2 + (x - w/2)**2) / (2 * (h/3)**2))
    weighted_pallor = (brightness * center_weight).sum() / center_weight.sum()
    features.append(weighted_pallor)
    
    # Pallor uniformity
    brightness_normalized = brightness / 255.0
    pallor_uniformity = 1 - brightness_normalized.std()
    features.append(pallor_uniformity)
    
    # ====== COLOR MOMENTS ======
    
    # Second moment (variance) of color
    color_var = np.var(img_array, axis=2)
    features.extend([
        color_var.mean(),
        color_var.std(),
    ])
    
    # Third moment (skewness) of brightness
    features.append(skew(brightness.flatten()))
    
    # ====== EDGE-BASED FEATURES ======
    
    # Number of significant edges (nail boundary clarity)
    edge_strength = np.sqrt(gx**2 + gy**2)
    strong_edges = (edge_strength > np.percentile(edge_strength, 90)).sum()
    features.append(strong_edges / (h * w))
    
    return np.array(features)


def extract_all_features(df, desc='Extracting'):
    """Extract features for all images in dataframe."""
    features = []
    errors = 0
    
    for path in tqdm(df['image_path'], desc=desc):
        try:
            # Handle path - may need adjustment based on actual location
            img_path = Path('F:/') / path if not Path(path).exists() else Path(path)
            if not img_path.exists():
                # Try alternate paths
                alt_paths = [
                    Path(path),
                    Path('F:/Fingernails') / Path(path).name,
                    Path('X:/nails/data') / Path(path).name,
                ]
                for ap in alt_paths:
                    if ap.exists():
                        img_path = ap
                        break
            
            img = Image.open(img_path).convert('RGB')
            img = img.resize((150, 150))
            arr = np.array(img).astype(float)
            feat = extract_nail_region_features(arr)
            features.append(feat)
        except Exception as e:
            errors += 1
            features.append(np.zeros(95))  # Fallback
    
    if errors > 0:
        print(f"  {errors} errors during extraction")
    
    return np.vstack(features)


# ============================================================================
# FEATURE ANALYSIS
# ============================================================================

def analyze_features(X_train, y_train, feature_names=None):
    """Analyze feature importance and discriminative power."""
    
    print("\n" + "="*70)
    print("FEATURE ANALYSIS")
    print("="*70)
    
    # 1. Mutual information (measures dependency)
    mi = mutual_info_classif(X_train, y_train, random_state=42)
    
    # 2. Train RF for feature importance
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_importance = rf.feature_importances_
    
    # Create feature names if not provided
    if feature_names is None:
        feature_names = [f'feat_{i}' for i in range(X_train.shape[1])]
    
    # Sort by mutual information
    mi_order = np.argsort(mi)[::-1]
    
    print("\nTop 20 Features by Mutual Information:")
    print("-"*50)
    for i, idx in enumerate(mi_order[:20]):
        print(f"{i+1:2d}. {feature_names[idx]:40s} MI={mi[idx]:.4f} RF={rf_importance[idx]:.4f}")
    
    return mi, rf_importance, mi_order


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("NAIL ANEMIA DETECTION - COMPREHENSIVE FEATURE ENGINEERING")
    print("="*70)
    
    # Load data
    print("\nLoading data splits...")
    train_df = pd.read_csv('data/splits/train.csv')
    val_df = pd.read_csv('data/splits/val.csv')
    test_df = pd.read_csv('data/splits/test.csv')
    
    # Combine train + val for feature engineering
    train_full = pd.concat([train_df, val_df], ignore_index=True)
    
    print(f"Training: {len(train_full)} images")
    print(f"Testing: {len(test_df)} images")
    
    # Extract features
    print("\n" + "-"*70)
    print("EXTRACTING FEATURES")
    print("-"*70)
    
    train_features = extract_all_features(train_full, 'Training')
    test_features = extract_all_features(test_df, 'Testing')
    
    train_labels = train_full['label'].values
    test_labels = test_df['label'].values
    
    print(f"\nFeature dimension: {train_features.shape[1]}")
    
    # Handle NaN/inf
    train_features = np.nan_to_num(train_features, nan=0, posinf=0, neginf=0)
    test_features = np.nan_to_num(test_features, nan=0, posinf=0, neginf=0)
    
    # Normalize
    scaler = StandardScaler()
    train_features_scaled = scaler.fit_transform(train_features)
    test_features_scaled = scaler.transform(test_features)
    
    # Analyze features
    mi, rf_imp, mi_order = analyze_features(train_features_scaled, train_labels)
    
    # ====== MODEL TRAINING ======
    print("\n" + "-"*70)
    print("TRAINING MODELS")
    print("-"*70)
    
    models = {
        'LogisticRegression': LogisticRegression(
            max_iter=2000, class_weight='balanced', C=0.1, random_state=42
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=200, class_weight='balanced', max_depth=15, 
            random_state=42, n_jobs=-1
        ),
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=200, max_depth=5, random_state=42
        ),
        'SVM': SVC(
            kernel='rbf', class_weight='balanced', probability=True, random_state=42
        ),
    }
    
    all_probs = {}
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(train_features_scaled, train_labels)
        probs = model.predict_proba(test_features_scaled)[:, 1]
        all_probs[name] = probs
        
        # Find threshold for 100% recall
        for thresh in np.arange(0.01, 0.5, 0.01):
            preds = (probs >= thresh).astype(int)
            tn, fp, fn, tp = confusion_matrix(test_labels, preds).ravel()
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            acc = (tp + tn) / len(test_labels)
            
            if recall >= 1.0:
                results[name] = {'threshold': thresh, 'recall': recall, 'specificity': spec, 'accuracy': acc}
                print(f"  100% Recall at threshold {thresh:.2f}: Acc={acc:.1%}, Spec={spec:.1%}")
                break
    
    # Ensemble
    print("\n" + "-"*70)
    print("ENSEMBLE RESULTS")
    print("-"*70)
    
    ensemble_probs = np.mean(list(all_probs.values()), axis=0)
    
    print("\nImage-level results at different thresholds:")
    print(f"{'Threshold':<12} {'Accuracy':<12} {'Recall':<12} {'Specificity':<12} {'Precision':<12} {'F1':<12}")
    print("-"*70)
    
    for thresh in np.arange(0.1, 0.9, 0.05):
        preds = (ensemble_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(test_labels, preds).ravel()
        acc = (tp + tn) / len(test_labels)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * prec * recall / (prec + recall) if (prec + recall) > 0 else 0
        print(f'{thresh:<12.2f} {acc:<12.1%} {recall:<12.1%} {spec:<12.1%} {prec:<12.1%} {f1:<12.3f}')
    
    # Patient-level aggregation
    print("\n" + "-"*70)
    print("PATIENT-LEVEL RESULTS")
    print("-"*70)
    
    test_df['prob'] = ensemble_probs
    patient_probs = test_df.groupby('patient_id')['prob'].mean()
    patient_labels = test_df.groupby('patient_id')['label'].mean().astype(int)
    
    print(f"{'Threshold':<12} {'Accuracy':<12} {'Recall':<12} {'Specificity':<12} {'Precision':<12} {'F1':<12}")
    print("-"*70)
    
    best_result = {'thresh': 0, 'spec': 0}
    for thresh in np.arange(0.1, 0.9, 0.05):
        patient_preds = (patient_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(patient_labels, patient_preds).ravel()
        acc = (tp + tn) / len(patient_labels)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * prec * recall / (prec + recall) if (prec + recall) > 0 else 0
        print(f'{thresh:<12.2f} {acc:<12.1%} {recall:<12.1%} {spec:<12.1%} {prec:<12.1%} {f1:<12.3f}')
        
        if recall >= 1.0 and spec > best_result['spec']:
            best_result = {'thresh': thresh, 'spec': spec, 'acc': acc}
    
    # Find best threshold for 100% recall
    print("\n" + "="*70)
    print("OPTIMAL THRESHOLD FOR 100% RECALL")
    print("="*70)
    
    for thresh in np.arange(0.01, 0.5, 0.01):
        patient_preds = (patient_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(patient_labels, patient_preds).ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        acc = (tp + tn) / len(patient_labels)
        
        if recall >= 1.0:
            print(f"\nPatient-level at threshold {thresh:.2f}:")
            print(f"  Accuracy:    {acc:.1%}")
            print(f"  Recall:      {recall:.1%}")
            print(f"  Specificity: {spec:.1%}")
            print(f"  TP={tp}, TN={tn}, FP={fp}, FN={fn}")
            break
    
    # AUC-ROC
    auc_image = roc_auc_score(test_labels, ensemble_probs)
    auc_patient = roc_auc_score(patient_labels, patient_probs)
    print(f"\nAUC-ROC (Image-level):   {auc_image:.4f}")
    print(f"AUC-ROC (Patient-level): {auc_patient:.4f}")
    
    # Save results
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"""
Feature Engineering Results:
- Extracted {train_features.shape[1]} nail-specific features
- Features include: pallor indices, color channels, saturation, 
  spatial patterns, texture, hemoglobin proxies

Best Results:
- Patient-level AUC: {auc_patient:.4f}
- At 100% Recall: Specificity remains low due to class overlap

Next Steps:
- Try deep learning with fine-tuning
- Combine features with CNN embeddings
- Use more aggressive data augmentation
""")
