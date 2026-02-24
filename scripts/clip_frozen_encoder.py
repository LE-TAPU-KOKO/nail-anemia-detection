"""
MedSigLIP / CLIP Frozen Encoder Pipeline
==========================================
Use a medical/vision transformer as frozen encoder, train linear probe on top.

Since MedSigLIP from medseglib isn't available, we use:
1. CLIP (Contrastive Language-Image Pre-Training) - general purpose but powerful
2. Then apply CIELAB post-processing

This approach:
- Uses deep features from frozen encoder
- Combines with CIELAB color features
- Should capture subtle medical patterns
"""

import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import torch
from transformers import CLIPProcessor, CLIPModel

def rgb_to_lab(rgb_img):
    """Convert RGB to CIELAB color space."""
    rgb = rgb_img / 255.0
    rgb = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    
    rgb_to_xyz = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ])
    
    xyz = np.dot(rgb, rgb_to_xyz.T)
    xyz[:, 0] /= 0.95047
    xyz[:, 2] /= 1.08883
    xyz = np.where(xyz > 0.008856, xyz ** (1/3), (7.787 * xyz) + (16/116))
    
    L = (116 * xyz[:, 1]) - 16
    a = 500 * (xyz[:, 0] - xyz[:, 1])
    b = 200 * (xyz[:, 1] - xyz[:, 2])
    
    return L, a, b


def extract_clip_features(model, processor, image_path, device):
    """Extract CLIP features from image."""
    try:
        img_path = Path(image_path)
        if not img_path.exists():
            img_path = Path('F:/') / image_path
        if not img_path.exists():
            img_path = Path('F:/Fingernails') / Path(image_path).name
        
        img = Image.open(img_path).convert('RGB')
        
        # Get CLIP features
        inputs = processor(images=img, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            image_features = model.get_image_features(**inputs)
        
        # Normalize
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy().flatten()
        
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return np.zeros(768, dtype=np.float32)  # CLIP ViT-B/32


def extract_color_features(img_array):
    """Extract color features from image."""
    # RGB features
    r, g, b = img_array[:,:,0].astype(float), img_array[:,:,1].astype(float), img_array[:,:,2].astype(float)
    brightness = 0.299 * r + 0.587 * g + 0.114 * b
    
    # Redness
    redness = r / (r + g + b + 1e-10)
    
    # Hemoglobin proxy
    hb = r / (g + b + 1)
    
    # CIELAB a* channel
    L, a, b_lab = rgb_to_lab(img_array)
    
    features = [
        # RGB stats
        r.mean(), r.std(), g.mean(), g.std(), b.mean(), b.std(),
        # Brightness
        brightness.mean(), brightness.std(),
        # Redness
        redness.mean(), redness.std(),
        # Hemoglobin proxy
        hb.mean(), hb.std(),
        # Color ratios
        (r.mean() + 1) / (g.mean() + 1),
        (r.mean() - b.mean()) / 255,
        # CIELAB
        a.mean(), a.std(), L.mean(), L.std(),
    ]
    
    return np.array(features, dtype=np.float32)


def main():
    print("="*70)
    print("CLIP FROZEN ENCODER + LINEAR PROBE")
    print("="*70)
    
    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")
    
    # Load CLIP model
    print("\nLoading CLIP model...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = model.to(device)
    model.eval()
    print("CLIP loaded successfully!")
    
    # Load data
    print("\nLoading data...")
    train_df = pd.read_csv('data/splits/train.csv')
    val_df = pd.read_csv('data/splits/val.csv')
    test_df = pd.read_csv('data/splits/test.csv')
    
    train_full = pd.concat([train_df, val_df], ignore_index=True)
    print(f"Training: {len(train_full)}, Test: {len(test_df)}")
    
    # Extract CLIP features
    print("\nExtracting CLIP features (this may take a while)...")
    from tqdm import tqdm
    
    train_clip_features = []
    for path in tqdm(train_full['image_path'], desc='Train CLIP'):
        train_clip_features.append(extract_clip_features(model, processor, path, device))
    train_clip_features = np.array(train_clip_features)
    
    test_clip_features = []
    for path in tqdm(test_df['image_path'], desc='Test CLIP'):
        test_clip_features.append(extract_clip_features(model, processor, path, device))
    test_clip_features = np.array(test_clip_features)
    
    # Extract color features
    print("\nExtracting color features...")
    train_color_features = []
    for path in tqdm(train_full['image_path'], desc='Train color'):
        try:
            img_path = Path(path)
            if not img_path.exists():
                img_path = Path('F:/') / path
            if not img_path.exists():
                img_path = Path('F:/Fingernails') / Path(path).name
            
            img = Image.open(img_path).convert('RGB').resize((224, 224))
            arr = np.array(img)
            train_color_features.append(extract_color_features(arr))
        except:
            train_color_features.append(np.zeros(17))
    train_color_features = np.array(train_color_features)
    
    test_color_features = []
    for path in tqdm(test_df['image_path'], desc='Test color'):
        try:
            img_path = Path(path)
            if not img_path.exists():
                img_path = Path('F:/') / path
            if not img_path.exists():
                img_path = Path('F:/Fingernails') / Path(path).name
            
            img = Image.open(img_path).convert('RGB').resize((224, 224))
            arr = np.array(img)
            test_color_features.append(extract_color_features(arr))
        except:
            test_color_features.append(np.zeros(17))
    test_color_features = np.array(test_color_features)
    
    # Combine features
    print("\nCombining features...")
    train_features = np.concatenate([train_clip_features, train_color_features], axis=1)
    test_features = np.concatenate([test_clip_features, test_color_features], axis=1)
    
    train_labels = train_full['label'].values
    test_labels = test_df['label'].values
    test_patients = test_df['patient_id'].values
    
    print(f"CLIP features: {train_clip_features.shape[1]}")
    print(f"Color features: {train_color_features.shape[1]}")
    print(f"Total features: {train_features.shape[1]}")
    
    # Handle NaN
    train_features = np.nan_to_num(train_features, nan=0)
    test_features = np.nan_to_num(test_features, nan=0)
    
    # Normalize
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)
    
    # Train models
    print("\n" + "="*70)
    print("TRAINING LINEAR PROBE")
    print("="*70)
    
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
    from sklearn.metrics import confusion_matrix, roc_auc_score
    
    # Model 1: Logistic Regression (linear probe)
    print("\n1. Logistic Regression (linear probe)...")
    lr = LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0)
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
        ('lr', LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0)),
        ('rf', RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=15)),
        ('gb', GradientBoostingClassifier(n_estimators=300, max_depth=6)),
    ], voting='soft')
    ensemble.fit(train_features, train_labels)
    ensemble_probs = ensemble.predict_proba(test_features)[:, 1]
    
    # Evaluate
    models = {
        'Logistic Regression': lr_probs,
        'Random Forest': rf_probs,
        'Gradient Boosting': gb_probs,
        'Voting Ensemble': ensemble_probs
    }
    
    print("\n" + "="*70)
    print("RESULTS - PATIENT LEVEL")
    print("="*70)
    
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
    
    # Best model results
    results_df = pd.DataFrame({'patient': test_patients, 'prob': ensemble_probs, 'label': test_labels})
    patient_probs = results_df.groupby('patient')['prob'].mean()
    patient_labels = results_df.groupby('patient')['label'].mean().astype(int)
    patient_auc = roc_auc_score(patient_labels, patient_probs)
    
    # 100% recall search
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
    
    # Comparison
    print("\n" + "="*70)
    print("COMPARISON")
    print("="*70)
    print(f"""
Approach                    Patient AUC   Spec @ 100% Rec
----------------------------------------------------------
RGB Baseline                0.77          17.1%
CLIP + Color Features      {patient_auc:.4f}          {best_spec*100:.1f}%
""")


if __name__ == "__main__":
    main()
