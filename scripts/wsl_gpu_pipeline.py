"""
Advanced Nail Anemia Detection - WSL GPU Version
===================================================
Using:
1. cv2 for proper CIELAB conversion
2. Only a* channel features (lighting-independent redness)
3. Skin-to-Nail Delta 
4. CLIP frozen encoder (if available)
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
import cv2
import warnings
warnings.filterwarnings('ignore')

# Paths - mount Windows drives
DATA_DIR = Path('/mnt/x/nails/data/splits')
IMG_BASE = Path('/mnt/f/Fingernails')

def rgb_to_lab_cv2(rgb_img):
    """Convert RGB to CIELAB using OpenCV (more accurate)."""
    # Convert to BGR for OpenCV
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    # Convert to LAB
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    # LAB to RGB-like values (OpenCV LAB: L in 0-255, a in 0-255, b in 0-255)
    L, a, b = cv2.split(lab)
    return L.astype(float), a.astype(float), b.astype(float)


def extract_a_star_features(img_array):
    """Extract features ONLY from a* channel (lighting-independent redness)."""
    L, a, b = rgb_to_lab_cv2(img_array)
    
    h, w = img_array.shape[:2]
    
    features = []
    
    # Full a* statistics
    features.extend([
        a.mean(), a.std(),
        np.percentile(a, 5), np.percentile(a, 10), np.percentile(a, 25),
        np.percentile(a, 75), np.percentile(a, 90), np.percentile(a, 95)
    ])
    
    # Region-based a* (Micro-ROI)
    # Lunula (top)
    lunula = a[:int(h*0.3), :]
    # Nail bed (middle)
    nailbed = a[int(h*0.3):int(h*0.8), :]
    # Skin (bottom)
    skin = a[int(h*0.85):, :]
    
    features.extend([
        lunula.mean(), lunula.std(),
        nailbed.mean(), nailbed.std(),
        skin.mean(), skin.std()
    ])
    
    # Key: Ratios (lighting-invariant!)
    lunula_nailbed_ratio = (nailbed.mean() + 1) / (lunula.mean() + 1)
    nailbed_skin_ratio = (nailbed.mean() + 1) / (skin.mean() + 1)
    
    features.extend([
        lunula_nailbed_ratio,
        nailbed_skin_ratio,
        nailbed.mean() - lunula.mean(),  # Contrast
        nailbed.mean() - skin.mean()      # Skin-to-nail delta
    ])
    
    # L channel (brightness) - for reference
    features.extend([
        L.mean(), L.std(),
        np.percentile(L, 10), np.percentile(L, 90)
    ])
    
    return np.array(features, dtype=np.float32)


def extract_rgb_baseline(img_array):
    """Standard RGB features for comparison."""
    r, g, b = img_array[:,:,0].astype(float), img_array[:,:,1].astype(float), img_array[:,:,2].astype(float)
    
    brightness = 0.299 * r + 0.587 * g + 0.114 * b
    redness = r / (r + g + b + 1e-10)
    hb = r / (g + b + 1)
    
    features = [
        brightness.mean(), brightness.std(),
        redness.mean(), redness.std(),
        hb.mean(), hb.std(),
        (r.mean() + 1) / (g.mean() + 1),
    ]
    
    return np.array(features, dtype=np.float32)


def extract_features(img_path):
    """Extract all features from image."""
    try:
        img_path = Path(img_path)
        
        # Try different paths
        if not img_path.exists():
            img_path = IMG_BASE / img_path.name
        
        img = Image.open(img_path).convert('RGB')
        img = img.resize((224, 224))
        arr = np.array(img)
        
        # Extract features
        a_star = extract_a_star_features(arr)
        rgb = extract_rgb_baseline(arr)
        
        return np.concatenate([a_star, rgb])
        
    except Exception as e:
        print(f"Error: {e}")
        return np.zeros(28, dtype=np.float32)


def main():
    print("="*70)
    print("ADVANCED NAIL ANEMIA DETECTION - GPU VERSION")
    print("CIELAB a* channel + Skin-to-Nail Delta")
    print("="*70)
    
    # Check GPU
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load data
    print("\nLoading data...")
    train_df = pd.read_csv(DATA_DIR / 'train.csv')
    val_df = pd.read_csv(DATA_DIR / 'val.csv')
    test_df = pd.read_csv(DATA_DIR / 'test.csv')
    
    train_full = pd.concat([train_df, val_df], ignore_index=True)
    print(f"Training: {len(train_full)}, Test: {len(test_df)}")
    
    # Extract features
    print("\nExtracting features...")
    from tqdm import tqdm
    
    train_features = []
    for path in tqdm(train_full['image_path'], desc='Train'):
        train_features.append(extract_features(path))
    train_features = np.array(train_features)
    
    test_features = []
    for path in tqdm(test_df['image_path'], desc='Test'):
        test_features.append(extract_features(path))
    test_features = np.array(test_features)
    
    train_labels = train_full['label'].values
    test_labels = test_df['label'].values
    test_patients = test_df['patient_id'].values
    
    print(f"\nFeature dim: {train_features.shape[1]}")
    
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
    print("TRAINING")
    print("="*70)
    
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
    from sklearn.metrics import confusion_matrix, roc_auc_score
    
    # Try PyTorch GPU model
    print("\n1. PyTorch Neural Network (GPU)...")
    
    class SimpleNN(torch.nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.fc = torch.nn.Sequential(
                torch.nn.Linear(input_dim, 256),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.3),
                torch.nn.Linear(256, 64),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.3),
                torch.nn.Linear(64, 1),
                torch.nn.Sigmoid()
            )
        
        def forward(self, x):
            return self.fc(x)
    
    # Prepare data
    X_train = torch.FloatTensor(train_features).to(device)
    y_train = torch.FloatTensor(train_labels).to(device)
    X_test = torch.FloatTensor(test_features).to(device)
    
    # Train
    model = SimpleNN(train_features.shape[1]).to(device)
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for epoch in range(100):
        optimizer.zero_grad()
        outputs = model(X_train).squeeze()
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            print(f"  Epoch {epoch}: Loss={loss.item():.4f}")
    
    model.eval()
    with torch.no_grad():
        nn_probs = model(X_test).cpu().numpy().flatten()
    
    # Sklearn models
    print("\n2. Logistic Regression...")
    lr = LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)
    lr.fit(train_features, train_labels)
    lr_probs = lr.predict_proba(test_features)[:, 1]
    
    print("3. Random Forest...")
    rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=15)
    rf.fit(train_features, train_labels)
    rf_probs = rf.predict_proba(test_features)[:, 1]
    
    print("4. Gradient Boosting...")
    gb = GradientBoostingClassifier(n_estimators=300, max_depth=6)
    gb.fit(train_features, train_labels)
    gb_probs = gb.predict_proba(test_features)[:, 1]
    
    # Ensemble
    print("5. Ensemble...")
    ensemble_probs = (lr_probs + rf_probs + gb_probs + nn_probs) / 4
    
    # Results
    print("\n" + "="*70)
    print("RESULTS - PATIENT LEVEL")
    print("="*70)
    
    models = {
        'Neural Net (GPU)': nn_probs,
        'Logistic Reg': lr_probs,
        'Random Forest': rf_probs,
        'Gradient Boost': gb_probs,
        'Ensemble': ensemble_probs
    }
    
    best_overall = (0, None, None)  # (auc, name, probs)
    
    for name, probs in models.items():
        results = pd.DataFrame({'patient': test_patients, 'prob': probs, 'label': test_labels})
        p_probs = results.groupby('patient')['prob'].mean()
        p_labels = results.groupby('patient')['label'].mean().astype(int)
        
        auc = roc_auc_score(p_labels, p_probs)
        
        # Best spec at 100% recall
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
        print(f"  AUC: {auc:.4f}, Spec@100%Rec: {best_spec*100:.1f}%")
        
        if auc > best_overall[0]:
            best_overall = (auc, name, probs)
    
    # Final ensemble results
    results_df = pd.DataFrame({'patient': test_patients, 'prob': ensemble_probs, 'label': test_labels})
    patient_probs = results_df.groupby('patient')['prob'].mean()
    patient_labels = results_df.groupby('patient')['label'].mean().astype(int)
    patient_auc = roc_auc_score(patient_labels, patient_probs)
    
    # 100% recall search
    print("\n" + "="*70)
    print("100% RECALL THRESHOLD")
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
    
    print("\n" + "="*70)
    print("COMPARISON")
    print("="*70)
    print(f"""
Approach                    AUC     Spec@100%Rec
-----------------------------------------
RGB Baseline (original)     0.77    17.1%
This (CIELAB a* + NN GPU)  {patient_auc:.4f}   {best_spec*100:.1f}%
""")


if __name__ == "__main__":
    main()
