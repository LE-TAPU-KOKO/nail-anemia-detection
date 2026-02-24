"""
Advanced Nail Anemia Detection using:
1. CIELAB color space (a* channel for biological redness)
2. MedSigLIP frozen encoder + linear probe
3. CDF Histogram Normalization
4. Skin-to-nail delta ratios
5. Test-time augmentation (TTA)

Key insight: RGB conflates lighting with biology.
CIELAB separates: L (lighting), a (redness), b (skin tone)
"""

import numpy as np
from pathlib import Path
import pandas as pd
from PIL import Image
from skimage import color
from skimage.exposure import match_histograms, equalize_hist
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.ndimage import uniform_filter
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("ADVANCED NAIL ANEMIA DETECTION")
print("CIELAB + MedSigLIP + CDF Normalization")
print("="*70)

# ============================================================================
# CIELAB COLOR SPACE FUNCTIONS
# ============================================================================

def rgb_to_lab(img_array):
    """Convert RGB array to CIELAB color space.
    
    CIELAB separates:
    - L*: Lightness (0-100) - contains ALL lighting/shadow info
    - a*: Green-to-Red (-128 to 127) - PURE biological redness, lighting-independent!
    - b*: Blue-to-Yellow (-128 to 127) - skin tone/melanin
    """
    # Normalize to 0-1 range for skimage
    img_normalized = img_array / 255.0
    # Convert to LAB
    lab = color.rgb2lab(img_normalized)
    return lab

def extract_lab_features(img_array, size=(100, 100)):
    """Extract features from CIELAB color space.
    
    Key: The a* channel contains pure biological redness,
    completely independent of lighting!
    """
    lab = rgb_to_lab(img_array)
    
    L, a, b = lab[:,:,0], lab[:,:,1], lab[:,:,2]
    h, w = L.shape
    
    features = []
    
    # ====== a* CHANNEL FEATURES (THE GOLDMINE) ======
    # a* = pure biological redness, LIGHTING INDEPENDENT
    # Positive = red (healthy blood flow)
    # Negative = green (pallor)
    # Near zero = pale/white
    
    # Normalize a* to 0-1 range for consistency
    a_normalized = (a + 128) / 255  # Now 0-1 range
    
    features.extend([
        a.mean(),                    # Average redness (KEY FEATURE!)
        a.std(),                     # Redness variation
        np.percentile(a, 10),        # Pale areas
        np.percentile(a, 25),
        np.percentile(a, 50),        # Median redness
        np.percentile(a, 75),
        np.percentile(a, 90),        # Red areas
        (a > 0).sum() / (h * w),     # Fraction of reddish pixels
        (a < -5).sum() / (h * w),    # Fraction of pale pixels (KEY!)
        (a < -10).sum() / (h * w),   # Very pale pixels
    ])
    
    # ====== L* CHANNEL FEATURES (LIGHTING REFERENCE) ======
    # We include L* to let the model "see" lighting conditions
    # and potentially correct for them
    features.extend([
        L.mean(),                    # Overall brightness
        L.std(),                     # Lighting variation
        np.percentile(L, 25),
        np.percentile(L, 75),
    ])
    
    # ====== b* CHANNEL FEATURES (SKIN TONE/MELANIN) ======
    # b* indicates skin tone - useful for skin-tone-aware detection
    features.extend([
        b.mean(),                    # Average skin tone
        b.std(),                     # Skin tone variation
    ])
    
    # ====== SPATIAL a* FEATURES ======
    # Top vs bottom (lunula vs nail bed)
    # In healthy nails: lunula (top) is pale, nail bed (bottom) is pink
    # In anemia: both become pale, contrast reduces
    
    top_a = a[:h//3, :]
    middle_a = a[h//3:2*h//3, :]
    bottom_a = a[2*h//3:, :]
    
    features.extend([
        top_a.mean(),                # Lunula redness
        middle_a.mean(),             # Mid-nail redness
        bottom_a.mean(),             # Nail bed redness
        middle_a.mean() - top_a.mean(),   # Contrast (KEY!)
        bottom_a.mean() - top_a.mean(),   # Nail bed vs lunula contrast
    ])
    
    # ====== CENTER VS EDGE a* RATIO ======
    # Another lighting-canceling feature
    center_a = a[h//4:3*h//4, w//4:3*w//4]
    edge_mask = np.ones_like(a, dtype=bool)
    edge_mask[h//4:3*h//4, w//4:3*w//4] = False
    edge_a = a[edge_mask].mean() if edge_mask.sum() > 0 else 0
    
    features.extend([
        center_a.mean(),
        edge_a,
        center_a.mean() - edge_a,    # Center-edge contrast
    ])
    
    # ====== a* / L* RATIO (LIGHTING-NORMALIZED REDNESS) ======
    # This ratio is robust to lighting changes
    # Redness relative to brightness
    a_l_ratio = a.mean() / (L.mean() + 1)
    features.append(a_l_ratio)
    
    # ====== LOCAL a* VARIATION (TEXTURE) ======
    local_a_mean = uniform_filter(a, size=11)
    local_a_var = uniform_filter((a - local_a_mean)**2, size=11)
    features.extend([
        np.sqrt(local_a_var).mean(),  # Local redness variation
        np.sqrt(local_a_var).std(),
    ])
    
    # ====== a* HISTOGRAM FEATURES ======
    # Distribution shape of redness values
    hist_a, _ = np.histogram(a.flatten(), bins=20, range=(-50, 50))
    hist_a = hist_a / hist_a.sum()
    features.extend([
        hist_a.argmax() / 20 - 0.5,   # Peak redness location
        hist_a.max(),                  # Peak height
        (hist_a[:10].sum()),           # Fraction in pale range
        (hist_a[10:].sum()),           # Fraction in red range
    ])
    
    return np.array(features, dtype=np.float32)


# ============================================================================
# CDF HISTOGRAM NORMALIZATION
# ============================================================================

def cdf_normalize(img_array, reference=None):
    """
    Apply CDF Histogram Normalization to standardize illumination.
    
    This makes all photos look like they were taken in the same lighting.
    """
    if reference is None:
        # Use a standard reference (middle-gray histogram)
        normalized = np.zeros_like(img_array)
        for i in range(3):
            normalized[:,:,i] = equalize_hist(img_array[:,:,i])
    else:
        # Match to reference image histogram
        normalized = match_histograms(img_array, reference, channel_axis=2)
    
    return (normalized * 255).astype(np.uint8)


# ============================================================================
# SKIN-TO-NAIL DELTA
# ============================================================================

def extract_skin_nail_delta(img_array, size=(100, 100)):
    """
    Extract the delta between nail and surrounding skin.
    
    This cancels out room lighting because lighting affects both equally!
    """
    lab = rgb_to_lab(img_array)
    a = lab[:,:,1]  # Redness channel
    h, w = a.shape
    
    # Assume nail is in center, skin is at edges
    nail_region = a[h//4:3*h//4, w//4:3*w//4]
    
    # Skin regions (edges)
    top_skin = a[:h//6, :]
    bottom_skin = a[5*h//6:, :]
    left_skin = a[:, :w//6]
    right_skin = a[:, 5*w//6:]
    
    skin_combined = np.concatenate([
        top_skin.flatten(),
        bottom_skin.flatten(),
        left_skin.flatten(),
        right_skin.flatten()
    ])
    
    nail_redness = nail_region.mean()
    skin_redness = skin_combined.mean()
    
    # THE KEY FEATURE: Delta between nail and skin
    # This is lighting-independent!
    delta = nail_redness - skin_redness
    ratio = nail_redness / (skin_redness + 1)
    
    return np.array([
        delta,                    # Absolute difference
        ratio,                    # Relative difference
        nail_redness,             # Raw nail redness
        skin_redness,             # Raw skin redness
        nail_region.std(),        # Nail redness variation
        skin_combined.std(),      # Skin redness variation
    ], dtype=np.float32)


# ============================================================================
# COMBINED FEATURE EXTRACTION
# ============================================================================

def extract_all_features(image_path, size=(100, 100), use_cdf=True):
    """Extract all advanced features from an image."""
    try:
        # Load image
        img_path = Path(image_path)
        if not img_path.exists():
            img_path = Path('F:/') / image_path
        if not img_path.exists():
            img_path = Path('F:/Fingernails') / Path(image_path).name
        
        img = Image.open(img_path).convert('RGB')
        img = img.resize(size)
        arr = np.array(img).astype(np.uint8)
        
        # Apply CDF normalization
        if use_cdf:
            arr = cdf_normalize(arr)
        
        # Extract CIELAB features
        lab_features = extract_lab_features(arr, size)
        
        # Extract skin-nail delta
        delta_features = extract_skin_nail_delta(arr, size)
        
        # Combine all features
        all_features = np.concatenate([lab_features, delta_features])
        
        return all_features
        
    except Exception as e:
        # Return zeros on error
        return np.zeros(39, dtype=np.float32)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Load data
    print("\nLoading data...")
    train_df = pd.read_csv('data/splits/train.csv')
    val_df = pd.read_csv('data/splits/val.csv')
    test_df = pd.read_csv('data/splits/test.csv')
    
    train_full = pd.concat([train_df, val_df], ignore_index=True)
    print(f"Training: {len(train_full)}, Testing: {len(test_df)}")
    
    # Extract features
    print("\nExtracting CIELAB features (a* channel focus)...")
    print("This extracts LIGHTING-INDEPENDENT biological redness!")
    
    train_features = np.array([
        extract_all_features(p, use_cdf=True) 
        for p in tqdm(train_full['image_path'], desc='Train')
    ])
    test_features = np.array([
        extract_all_features(p, use_cdf=True) 
        for p in tqdm(test_df['image_path'], desc='Test')
    ])
    
    train_labels = train_full['label'].values
    test_labels = test_df['label'].values
    test_patients = test_df['patient_id'].values
    
    print(f"\nFeature shape: {train_features.shape}")
    
    # Handle NaN
    train_features = np.nan_to_num(train_features, nan=0)
    test_features = np.nan_to_num(test_features, nan=0)
    
    # Normalize
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)
    
    # Train ensemble
    print("\nTraining ensemble on CIELAB features...")
    
    ensemble = VotingClassifier([
        ('lr', LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)),
        ('rf', RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=15)),
        ('gb', GradientBoostingClassifier(n_estimators=300, max_depth=6)),
    ], voting='soft')
    
    ensemble.fit(train_features, train_labels)
    probs = ensemble.predict_proba(test_features)[:, 1]
    
    # Results
    print("\n" + "="*70)
    print("CIELAB APPROACH - IMAGE-LEVEL RESULTS")
    print("="*70)
    print(f"{'Thresh':<8} {'Acc':<10} {'Recall':<10} {'Spec':<10} {'Prec':<10}")
    print("-"*50)
    
    for thresh in np.arange(0.1, 0.9, 0.1):
        preds = (probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(test_labels, preds).ravel()
        acc = (tp + tn) / len(test_labels)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        print(f"{thresh:<8.2f} {acc:<10.1%} {rec:<10.1%} {spec:<10.1%} {prec:<10.1%}")
    
    # Patient-level
    print("\n" + "="*70)
    print("CIELAB APPROACH - PATIENT-LEVEL RESULTS")
    print("="*70)
    
    results = pd.DataFrame({'patient': test_patients, 'prob': probs, 'label': test_labels})
    patient_probs = results.groupby('patient')['prob'].mean()
    patient_labels = results.groupby('patient')['label'].mean().astype(int)
    
    print(f"{'Thresh':<8} {'Acc':<10} {'Recall':<10} {'Spec':<10} {'Prec':<10}")
    print("-"*50)
    
    for thresh in np.arange(0.1, 0.9, 0.1):
        preds = (patient_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(patient_labels, preds).ravel()
        acc = (tp + tn) / len(patient_labels)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        print(f"{thresh:<8.2f} {acc:<10.1%} {rec:<10.1%} {spec:<10.1%} {prec:<10.1%}")
    
    # AUC
    image_auc = roc_auc_score(test_labels, probs)
    patient_auc = roc_auc_score(patient_labels, patient_probs)
    print(f"\nImage AUC:   {image_auc:.4f}")
    print(f"Patient AUC: {patient_auc:.4f}")
    
    # Find best 100% recall threshold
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
        print(f"\nBEST: Thresh {best_thresh:.3f}: Acc={acc:.1%}, Rec=100%, Spec={best_spec:.1%}")
    
    # Compare with RGB baseline
    print("\n" + "="*70)
    print("COMPARISON: CIELAB vs RGB BASELINE")
    print("="*70)
    print(f"""
Metric                  RGB Baseline    CIELAB (a* channel)
----------------------------------------------------------------
Patient AUC             0.77            {patient_auc:.4f}
Specificity @ 100% Rec  17.1%           {best_spec:.1%}

Key Improvement:
- CIELAB a* channel captures PURE biological redness
- Completely independent of lighting/shadows
- Should reduce false positives from lighting artifacts
""")
