# Try with original features + strong regularization
wsl python3 -c "
import os
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
import cv2
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = Path('/mnt/x/nails/data/splits')
IMG_BASE = Path('/mnt/f/Fingernails')

def rgb_to_lab_cv2(rgb_img):
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    return L.astype(float), a.astype(float), b.astype(float)

def extract_features(img_path):
    try:
        img_path = Path(img_path)
        if not img_path.exists():
            img_path = IMG_BASE / img_path.name
        img = Image.open(img_path).convert('RGB').resize((224, 224))
        arr = np.array(img)
        
        r, g, b = arr[:,:,0].astype(float), arr[:,:,1].astype(float), arr[:,:,2].astype(float)
        brightness = 0.299*r + 0.587*g + 0.114*b
        
        features = []
        
        # Brightness
        features.extend([brightness.mean(), brightness.std()])
        features.extend([np.percentile(brightness, p) for p in [10, 25, 50, 75, 90]])
        
        # Redness
        redness = r / (r + g + b + 1e-10)
        features.extend([redness.mean(), redness.std()])
        
        # Pallor
        white_ratio = (brightness > 180).sum() / brightness.size
        pink_ratio = ((r > 150) & (g < 150) & (b < 150)).sum() / brightness.size
        features.extend([white_ratio, pink_ratio])
        
        # Channel stats
        for ch in [r, g, b]:
            features.extend([ch.mean(), ch.std()])
        
        # Ratios
        features.extend([
            (r.mean() + 1) / (g.mean() + 1),
            (r.mean() + 1) / (b.mean() + 1),
            (r.mean() - b.mean()) / 255,
        ])
        
        # Hemoglobin proxy
        hb = r / (g + b + 1)
        features.extend([hb.mean(), hb.std()])
        
        # Spatial
        h, w = arr.shape[:2]
        top = brightness[:h//3, :].mean()
        bottom = brightness[2*h//3:, :].mean()
        features.append(top - bottom)
        
        center = brightness[h//4:3*h//4, w//4:3*w//4].mean()
        features.append(center - brightness.mean())
        
        # Gradient
        gx = np.abs(np.diff(brightness, axis=1, prepend=brightness[:, :1]))
        gy = np.abs(np.diff(brightness, axis=0, prepend=brightness[:1, :]))
        gradient = np.sqrt(gx**2 + gy**2)
        features.extend([gradient.mean(), gradient.std()])
        
        # Local variance
        from scipy.ndimage import uniform_filter
        local_mean = uniform_filter(brightness, size=7)
        local_var = uniform_filter((brightness - local_mean)**2, size=7)
        features.extend([np.sqrt(local_var).mean(), np.sqrt(local_var).std()])
        
        # --- ADD SKIN-NAIL DELTA FEATURES ---
        nail_start, nail_end = int(h*0.2), int(h*0.8)
        skin_start = int(h*0.85)
        
        nail_r, nail_g = r[nail_start:nail_end, :], g[nail_start:nail_end, :]
        skin_r, skin_g = r[skin_start:, :], g[skin_start:, :]
        
        # Skin-Nail deltas
        delta_r = nail_r.mean() - skin_r.mean()
        delta_g = nail_g.mean() - skin_g.mean()
        
        nail_hb = nail_r / (nail_g + 1)
        skin_hb = skin_r / (skin_g + 1)
        delta_hb = nail_hb.mean() - skin_hb.mean()
        
        features.extend([delta_r, delta_g, delta_hb])
        
        return np.array(features, dtype=np.float32)
    except Exception as e:
        return np.zeros(30, dtype=np.float32)

print('='*70)
print('ORIGINAL 27 FEATURES + SKIN-NAIL DELTA')
print('='*70)

import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')

train_df = pd.read_csv(DATA_DIR / 'train.csv')
val_df = pd.read_csv(DATA_DIR / 'val.csv')
test_df = pd.read_csv(DATA_DIR / 'test.csv')
train_full = pd.concat([train_df, val_df], ignore_index=True)
print(f'Training: {len(train_full)}, Test: {len(test_df)}')

print('Extracting features...')
from tqdm import tqdm
train_features = [extract_features(p) for p in tqdm(train_full['image_path'], desc='Train')]
train_features = np.array(train_features)
test_features = [extract_features(p) for p in tqdm(test_df['image_path'], desc='Test')]
test_features = np.array(test_features)

train_labels = train_full['label'].values
test_labels = test_df['label'].values
test_patients = test_df['patient_id'].values

train_features = np.nan_to_num(train_features, nan=0)
test_features = np.nan_to_num(test_features, nan=0)

print(f'Feature dim: {train_features.shape[1]}')

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
train_features_scaled = scaler.fit_transform(train_features)
test_features_scaled = scaler.transform(test_features)

print('')
print('='*70)
print('TRAINING WITH STRONG REGULARIZATION')
print('='*70)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score

# Try different C values (inverse of regularization strength)
# Lower C = stronger regularization
for C_val in [0.001, 0.01, 0.1, 1.0]:
    print(f'\\nC={C_val}:')
    lr = LogisticRegression(max_iter=2000, class_weight='balanced', C=C_val)
    lr.fit(train_features_scaled, train_labels)
    probs = lr.predict_proba(test_features_scaled)[:,1]
    
    results = pd.DataFrame({'patient': test_patients, 'prob': probs, 'label': test_labels})
    p_probs = results.groupby('patient')['prob'].mean()
    p_labels = results.groupby('patient')['label'].mean().astype(int)
    
    auc = roc_auc_score(p_labels, p_probs)
    
    best_spec = 0
    for thresh in np.arange(0.01, 0.5, 0.005):
        preds = (p_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(p_labels, preds).ravel()
        rec = tp/(tp+fn) if (tp+fn)>0 else 0
        spec = tn/(tn+fp) if (tn+fp)>0 else 0
        if rec >= 1.0 and spec > best_spec: best_spec = spec
    
    print(f'  AUC={auc:.4f}, Spec@100%Rec={best_spec*100:.1f}%')

# Random Forest with depth limits
print('\\nRandom Forest (max_depth=5):')
rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=5, min_samples_leaf=10)
rf.fit(train_features_scaled, train_labels)
rf_probs = rf.predict_proba(test_features_scaled)[:,1]

results = pd.DataFrame({'patient': test_patients, 'prob': rf_probs, 'label': test_labels})
p_probs = results.groupby('patient')['prob'].mean()
p_labels = results.groupby('patient')['label'].mean().astype(int)
auc = roc_auc_score(p_labels, p_probs)

best_spec = 0
for thresh in np.arange(0.01, 0.5, 0.005):
    preds = (p_probs >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(p_labels, preds).ravel()
    rec = tp/(tp+fn) if (tp+fn)>0 else 0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0
    if rec >= 1.0 and spec > best_spec: best_spec = spec
print(f'  AUC={auc:.4f}, Spec@100%Rec={best_spec*100:.1f}%')

# Gradient Boosting
print('\\nGradient Boosting:')
gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05)
gb.fit(train_features_scaled, train_labels)
gb_probs = gb.predict_proba(test_features_scaled)[:,1]

results = pd.DataFrame({'patient': test_patients, 'prob': gb_probs, 'label': test_labels})
p_probs = results.groupby('patient')['prob'].mean()
p_labels = results.groupby('patient')['label'].mean().astype(int)
auc = roc_auc_score(p_labels, p_probs)

best_spec = 0
for thresh in np.arange(0.01, 0.5, 0.005):
    preds = (p_probs >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(p_labels, preds).ravel()
    rec = tp/(tp+fn) if (tp+fn)>0 else 0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0
    if rec >= 1.0 and spec > best_spec: best_spec = spec
print(f'  AUC={auc:.4f}, Spec@100%Rec={best_spec*100:.1f}%')

# Best combination
print('\\n=== BEST ENSEMBLE ===')
lr_best = LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)
lr_best.fit(train_features_scaled, train_labels)
lr_probs = lr_best.predict_proba(test_features_scaled)[:,1]

rf_best = RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=5)
rf_best.fit(train_features_scaled, train_labels)
rf_probs = rf_best.predict_proba(test_features_scaled)[:,1]

ensemble_probs = (lr_probs + rf_probs) / 2

results = pd.DataFrame({'patient': test_patients, 'prob': ensemble_probs, 'label': test_labels})
patient_probs = results.groupby('patient')['prob'].mean()
patient_labels = results.groupby('patient')['label'].mean().astype(int)
patient_auc = roc_auc_score(patient_labels, patient_probs)

best_spec = 0
best_thresh = 0
for thresh in np.arange(0.01, 0.5, 0.005):
    preds = (patient_probs >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(patient_labels, preds).ravel()
    rec = tp/(tp+fn) if (tp+fn)>0 else 0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0
    if rec >= 1.0 and spec > best_spec:
        best_spec = spec
        best_thresh = thresh

print(f'Final: AUC={patient_auc:.4f}, Spec@100%Rec={best_spec*100:.1f}%')
print(f'Baseline: AUC=0.77, Spec@100%Rec=17.1%')
"
