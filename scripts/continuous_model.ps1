# Continuous Severity Model - Train as regression instead of classification
# This might help because anemia is a continuum, not binary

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
        
        return np.array(features, dtype=np.float32)
    except Exception as e:
        return np.zeros(27, dtype=np.float32)

print('='*70)
print('CONTINUOUS SEVERITY MODEL - REGRESSION APPROACH')
print('Instead of binary classification, predict pseudo-severity score')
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
print('APPROACH 1: REGRESSION (Predict continuous score)')
print('='*70)

from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Regression model - predict label as continuous
ridge = Ridge(alpha=1.0)
ridge.fit(train_features_scaled, train_labels)
ridge_preds = ridge.predict(test_features_scaled)

# Binary classification from regression
from sklearn.metrics import confusion_matrix, roc_auc_score

results = pd.DataFrame({'patient': test_patients, 'prob': ridge_preds, 'label': test_labels})
p_probs = results.groupby('patient')['prob'].mean()
p_labels = results.groupby('patient')['label'].mean().astype(int)

auc = roc_auc_score(p_labels, p_probs)
print(f'Regression (Ridge): AUC={auc:.4f}')

best_spec = 0
for thresh in np.arange(0.01, 0.99, 0.01):
    preds = (p_probs >= thresh).astype(int)
    if len(np.unique(preds)) < 2: continue
    tn, fp, fn, tp = confusion_matrix(p_labels, preds).ravel()
    rec = tp/(tp+fn) if (tp+fn)>0 else 0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0
    if rec >= 1.0 and spec > best_spec: best_spec = spec
print(f'Spec@100%Rec: {best_spec*100:.1f}%')

print('')
print('='*70)
print('APPROACH 2: CALIBRATED PROBABILITIES')
print('='*70)

from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

# Calibrated classifier
lr = LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)
lr.fit(train_features_scaled, train_labels)

# Get probabilities
lr_probs = lr.predict_proba(test_features_scaled)[:,1]

# Try different calibrations
from sklearn.calibration import CalibratedClassifierCV
calibrated = CalibratedClassifierCV(lr, method='isotonic', cv=5)
calibrated.fit(train_features_scaled, train_labels)
cal_probs = calibrated.predict_proba(test_features_scaled)[:,1]

results = pd.DataFrame({'patient': test_patients, 'prob': cal_probs, 'label': test_labels})
p_probs = results.groupby('patient')['prob'].mean()
p_labels = results.groupby('patient')['label'].mean().astype(int)

auc = roc_auc_score(p_labels, p_probs)
print(f'Calibrated LR: AUC={auc:.4f}')

best_spec = 0
for thresh in np.arange(0.01, 0.99, 0.01):
    preds = (p_probs >= thresh).astype(int)
    if len(np.unique(preds)) < 2: continue
    tn, fp, fn, tp = confusion_matrix(p_labels, preds).ravel()
    rec = tp/(tp+fn) if (tp+fn)>0 else 0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0
    if rec >= 1.0 and spec > best_spec: best_spec = spec
print(f'Spec@100%Rec: {best_spec*100:.1f}%')

print('')
print('='*70)
print('APPROACH 3: PER-PATIENT AGGREGATION BEFORE TRAINING')
print('Train on aggregated patient features instead of image features')
print('='*70)

# Aggregate features per patient first
train_df_full = train_full.copy()
train_df_full['features'] = list(train_features_scaled)

patient_train = train_df_full.groupby('patient_id').agg({
    'label': 'first',
    'features': lambda x: np.mean(x.tolist(), axis=0)
})
patient_train_features = np.array(patient_train['features'].tolist())
patient_train_labels = patient_train['label'].values

print(f'Patient-level training: {len(patient_train_features)} patients')

# Train on patient-level
lr_patient = LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)
lr_patient.fit(patient_train_features, patient_train_labels)

# Predict on test images
lr_probs = lr.predict_proba(test_features_scaled)[:,1]

# Aggregate by patient for evaluation
results = pd.DataFrame({'patient': test_patients, 'prob': lr_probs, 'label': test_labels})
p_probs = results.groupby('patient')['prob'].mean()
p_labels = results.groupby('patient')['label'].mean().astype(int)

auc = roc_auc_score(p_labels, p_probs)
print(f'Patient-augmented LR: AUC={auc:.4f}')

best_spec = 0
for thresh in np.arange(0.01, 0.99, 0.01):
    preds = (p_probs >= thresh).astype(int)
    if len(np.unique(preds)) < 2: continue
    tn, fp, fn, tp = confusion_matrix(p_labels, preds).ravel()
    rec = tp/(tp+fn) if (tp+fn)>0 else 0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0
    if rec >= 1.0 and spec > best_spec: best_spec = spec
print(f'Spec@100%Rec: {best_spec*100:.1f}%')

print('')
print('='*70)
print('APPROACH 4: VOTING ENSEMBLE WITH OPTIMIZED THRESHOLDS')
print('='*70)

from sklearn.ensemble import VotingClassifier

# Ensemble
lr = LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)
rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=15)
gb = GradientBoostingClassifier(n_estimators=300, max_depth=6)

ensemble = VotingClassifier([
    ('lr', lr),
    ('rf', rf),
    ('gb', gb)
], voting='soft')

ensemble.fit(train_features_scaled, train_labels)
ensemble_probs = ensemble.predict_proba(test_features_scaled)[:,1]

results = pd.DataFrame({'patient': test_patients, 'prob': ensemble_probs, 'label': test_labels})
p_probs = results.groupby('patient')['prob'].mean()
p_labels = results.groupby('patient')['label'].mean().astype(int)

auc = roc_auc_score(p_labels, p_probs)
print(f'Voting Ensemble: AUC={auc:.4f}')

best_spec = 0
best_thresh = 0.5
for thresh in np.arange(0.01, 0.99, 0.01):
    preds = (p_probs >= thresh).astype(int)
    if len(np.unique(preds)) < 2: continue
    tn, fp, fn, tp = confusion_matrix(p_labels, preds).ravel()
    rec = tp/(tp+fn) if (tp+fn)>0 else 0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0
    if rec >= 1.0 and spec > best_spec: 
        best_spec = spec
        best_thresh = thresh
print(f'Spec@100%Rec: {best_spec*100:.1f}% (thresh={best_thresh:.2f})')

print('')
print('='*70)
print('FINAL COMPARISON')
print('='*70)
print(f'Baseline: AUC=0.77, Spec@100%Rec=17.1%')
print(f'Best this run: AUC={auc:.4f}, Spec@100%Rec={best_spec*100:.1f}%')
"
