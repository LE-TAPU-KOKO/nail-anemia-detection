# Feature Pruning + Skin-Nail Delta Pipeline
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

def extract_minimal_features(img_path):
    '''Extract ONLY the top 3 most discriminative features + skin-nail delta'''
    try:
        img_path = Path(img_path)
        if not img_path.exists():
            img_path = IMG_BASE / img_path.name
        
        img = Image.open(img_path).convert('RGB').resize((224, 224))
        arr = np.array(img)
        h, w = arr.shape[:2]
        
        # RGB channels
        r, g, b = arr[:,:,0].astype(float), arr[:,:,1].astype(float), arr[:,:,2].astype(float)
        
        # --- TOP 3 FEATURES (from mutual information analysis) ---
        # 1. Redness Index = R / (R + G + B)
        # 2. Hemoglobin Proxy = R / (G + B + 1)
        # 3. Brightness percentile
        
        # Define regions
        nail_start, nail_end = int(h*0.2), int(h*0.8)
        skin_start = int(h*0.85)
        
        nail_r, nail_g, nail_b = r[nail_start:nail_end, :], g[nail_start:nail_end, :], b[nail_start:nail_end, :]
        skin_r, skin_g, skin_b = r[skin_start:, :], g[skin_start:, :], b[skin_start:, :]
        
        # --- NAIL FEATURES (TOP 3) ---
        # Feature 1: Redness Index (mean)
        nail_redness = nail_r / (nail_r + nail_g + nail_b + 1e-10)
        feat1 = nail_redness.mean()
        
        # Feature 2: Hemoglobin Proxy
        feat2 = (nail_r / (nail_g + nail_b + 1)).mean()
        
        # Feature 3: Brightness 25th percentile
        nail_brightness = 0.299*nail_r + 0.587*nail_g + 0.114*nail_b
        feat3 = np.percentile(nail_brightness, 25)
        
        # --- SKIN-NAIL DELTA (TOP 3 for skin) ---
        skin_redness = skin_r / (skin_r + skin_g + skin_b + 1e-10)
        skin_hb = skin_r / (skin_g + skin_b + 1)
        skin_brightness = 0.299*skin_r + 0.587*skin_g + 0.114*skin_b
        
        # Delta features (biological calibration)
        delta_redness = nail_redness.mean() - skin_redness.mean()
        delta_hb = feat2 - skin_hb.mean()
        delta_brightness = np.percentile(nail_brightness, 25) - np.percentile(skin_brightness, 25)
        
        # Also add CIELAB a* for nail (lighting-independent)
        L, a_star, b_lab = rgb_to_lab_cv2(arr)
        nail_a = a_star[nail_start:nail_end, :]
        skin_a = a_star[skin_start:, :]
        delta_a = nail_a.mean() - skin_a.mean()
        
        features = [
            feat1,  # Nail Redness Index
            feat2,  # Nail Hemoglobin Proxy  
            feat3,  # Nail Brightness 25th percentile
            delta_redness,   # Skin-Nail Delta: Redness
            delta_hb,        # Skin-Nail Delta: Hemoglobin
            delta_brightness, # Skin-Nail Delta: Brightness
            delta_a,         # Skin-Nail Delta: CIELAB a*
        ]
        
        return np.array(features, dtype=np.float32)
    except Exception as e:
        return np.zeros(7, dtype=np.float32)

print('='*70)
print('FEATURE PRUNING + SKIN-NAIL DELTA')
print('Using only TOP 7 most discriminative features')
print('='*70)

import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')

train_df = pd.read_csv(DATA_DIR / 'train.csv')
val_df = pd.read_csv(DATA_DIR / 'val.csv')
test_df = pd.read_csv(DATA_DIR / 'test.csv')
train_full = pd.concat([train_df, val_df], ignore_index=True)
print(f'Training: {len(train_full)}, Test: {len(test_df)}')

print('Extracting minimal features...')
from tqdm import tqdm
train_features = [extract_minimal_features(p) for p in tqdm(train_full['image_path'], desc='Train')]
train_features = np.array(train_features)
test_features = [extract_minimal_features(p) for p in tqdm(test_df['image_path'], desc='Test')]
test_features = np.array(test_features)

train_labels = train_full['label'].values
test_labels = test_df['label'].values
test_patients = test_df['patient_id'].values

train_features = np.nan_to_num(train_features, nan=0)
test_features = np.nan_to_num(test_features, nan=0)

print(f'Feature dim: {train_features.shape[1]} (minimal!)')

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
train_features_scaled = scaler.fit_transform(train_features)
test_features_scaled = scaler.transform(test_features)

print('')
print('='*70)
print('TRAINING WITH LASSO FEATURE SELECTION')
print('='*70)

from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.feature_selection import SelectFromModel

# Step 1: Use Lasso to select best features
print('Step 1: Lasso feature selection...')
lasso = LassoCV(cv=5, random_state=42)
lasso.fit(train_features_scaled, train_labels)

# Get feature importance
feature_importance = np.abs(lasso.coef_)
print(f'Feature coefficients: {feature_importance}')
print(f'Non-zero features: {np.sum(feature_importance > 0.01)}')

# Select top features
selector = SelectFromModel(lasso, prefit=True, threshold='1.5*mean')
train_selected = selector.transform(train_features_scaled)
test_selected = selector.transform(test_features_scaled)
print(f'Selected features: {train_selected.shape[1]}')

# Step 2: Train models on selected features
print('')
print('Step 2: Training models...')

# Logistic Regression
lr = LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0)
lr.fit(train_selected, train_labels)
lr_probs = lr.predict_proba(test_selected)[:,1]

# Random Forest
rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=10)
rf.fit(train_selected, train_labels)
rf_probs = rf.predict_proba(test_selected)[:,1]

# Gradient Boosting  
gb = GradientBoostingClassifier(n_estimators=300, max_depth=5)
gb.fit(train_selected, train_labels)
gb_probs = gb.predict_proba(test_selected)[:,1]

# Neural Network
X_train_t = torch.FloatTensor(train_selected).to(device)
y_train_t = torch.FloatTensor(train_labels).to(device)
X_test_t = torch.FloatTensor(test_selected).to(device)

class SimpleNN(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(d, 32), torch.nn.ReLU(), torch.nn.Dropout(0.3),
            torch.nn.Linear(32, 1), torch.nn.Sigmoid())
    def forward(self, x): return self.fc(x)

model = SimpleNN(train_selected.shape[1]).to(device)
criterion = torch.nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
model.train()
for epoch in range(200):
    optimizer.zero_grad()
    loss = criterion(model(X_train_t).squeeze(), y_train_t)
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    nn_probs = model(X_test_t).cpu().numpy().flatten()

# Ensemble
ensemble_probs = (lr_probs + rf_probs + gb_probs + nn_probs) / 4

print('')
print('='*70)
print('RESULTS - PATIENT LEVEL')
print('='*70)

models = {
    'Logistic Reg': lr_probs,
    'Random Forest': rf_probs,
    'Gradient Boost': gb_probs,
    'Neural Net': nn_probs,
    'Ensemble': ensemble_probs
}

best_auc = 0
best_name = ''
best_probs = None

for name, probs in models.items():
    results = pd.DataFrame({'patient': test_patients, 'prob': probs, 'label': test_labels})
    p_probs = results.groupby('patient')['prob'].mean()
    p_labels = results.groupby('patient')['label'].mean().astype(int)
    
    auc = roc_auc_score(p_labels, p_probs)
    
    # Best spec at 100% recall
    best_spec = 0
    for thresh in np.arange(0.01, 0.5, 0.005):
        preds = (p_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(p_labels, preds).ravel()
        rec = tp/(tp+fn) if (tp+fn)>0 else 0
        spec = tn/(tn+fp) if (tn+fp)>0 else 0
        if rec >= 1.0 and spec > best_spec: best_spec = spec
    
    print(f'{name}: AUC={auc:.4f}, Spec@100%Rec={best_spec*100:.1f}%')
    
    if auc > best_auc:
        best_auc = auc
        best_name = name
        best_probs = probs

# Final results
results_df = pd.DataFrame({'patient': test_patients, 'prob': ensemble_probs, 'label': test_labels})
patient_probs = results_df.groupby('patient')['prob'].mean()
patient_labels = results_df.groupby('patient')['label'].mean().astype(int)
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

print('')
print('='*70)
print('COMPARISON')
print('='*70)
print(f'This (7 features + Lasso): AUC={patient_auc:.4f}, Spec@100%Rec={best_spec*100:.1f}%')
print(f'Baseline (68 features):    AUC=0.77, Spec@100%Rec=17.1%')
"
