# Run WSL GPU Pipeline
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
        L, a, b = rgb_to_lab_cv2(arr)
        h, w = arr.shape[:2]
        
        features = []
        # a* channel features (lighting-independent)
        features.extend([a.mean(), a.std(), np.percentile(a, 10), np.percentile(a, 90)])
        
        # Micro-ROI regions
        lunula = a[:int(h*0.3), :]
        nailbed = a[int(h*0.3):int(h*0.8), :]
        skin = a[int(h*0.85):, :]
        
        features.extend([lunula.mean(), nailbed.mean(), skin.mean()])
        
        # Ratios (lighting-invariant!)
        features.extend([(nailbed.mean()+1)/(lunula.mean()+1), (nailbed.mean()+1)/(skin.mean()+1)])
        
        # Deltas
        features.extend([nailbed.mean()-lunula.mean(), nailbed.mean()-skin.mean()])
        
        # RGB baseline
        r, g, b = arr[:,:,0].astype(float), arr[:,:,1].astype(float), arr[:,:,2].astype(float)
        brightness = 0.299*r + 0.587*g + 0.114*b
        redness = r/(r+g+b+1e-10)
        hb = r/(g+b+1)
        features.extend([brightness.mean(), brightness.std(), redness.mean(), redness.std(), hb.mean(), hb.std()])
        
        return np.array(features, dtype=np.float32)
    except Exception as e:
        return np.zeros(18, dtype=np.float32)

print('='*70)
print('ADVANCED NAIL ANEMIA - CIELAB A* + SKIN-TO-NAIL DELTA')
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

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
train_features = scaler.fit_transform(train_features)
test_features = scaler.transform(test_features)

print('Training models...')

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score

# Neural Network on GPU
X_train_t = torch.FloatTensor(train_features).to(device)
y_train_t = torch.FloatTensor(train_labels).to(device)
X_test_t = torch.FloatTensor(test_features).to(device)

class SimpleNN(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(d, 256), torch.nn.ReLU(), torch.nn.Dropout(0.3),
            torch.nn.Linear(256, 64), torch.nn.ReLU(), torch.nn.Dropout(0.3),
            torch.nn.Linear(64, 1), torch.nn.Sigmoid())
    def forward(self, x): return self.fc(x)

model = SimpleNN(train_features.shape[1]).to(device)
criterion = torch.nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
model.train()
for epoch in range(100):
    optimizer.zero_grad()
    loss = criterion(model(X_train_t).squeeze(), y_train_t)
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    nn_probs = model(X_test_t).cpu().numpy().flatten()

# Sklearn models
lr = LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)
lr.fit(train_features, train_labels)
lr_probs = lr.predict_proba(test_features)[:,1]

rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=15)
rf.fit(train_features, train_labels)
rf_probs = rf.predict_proba(test_features)[:,1]

gb = GradientBoostingClassifier(n_estimators=300, max_depth=6)
gb.fit(train_features, train_labels)
gb_probs = gb.predict_proba(test_features)[:,1]

ensemble_probs = (lr_probs + rf_probs + gb_probs + nn_probs) / 4

print('')
print('='*70)
print('RESULTS')
print('='*70)

models = {'Neural Net (GPU)': nn_probs, 'Logistic Reg': lr_probs, 'Random Forest': rf_probs, 'Gradient Boost': gb_probs, 'Ensemble': ensemble_probs}
for name, probs in models.items():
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
    print(f'{name}: AUC={auc:.4f}, Spec@100%Rec={best_spec*100:.1f}%')

results_df = pd.DataFrame({'patient': test_patients, 'prob': ensemble_probs, 'label': test_labels})
patient_probs = results_df.groupby('patient')['prob'].mean()
patient_labels = results_df.groupby('patient')['label'].mean().astype(int)
patient_auc = roc_auc_score(patient_labels, patient_probs)

best_spec = 0
for thresh in np.arange(0.01, 0.5, 0.005):
    preds = (patient_probs >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(patient_labels, preds).ravel()
    rec = tp/(tp+fn) if (tp+fn)>0 else 0
    spec = tn/(tn+fp) if (tn+fp)>0 else 0
    if rec >= 1.0 and spec > best_spec: best_spec = spec

print('')
print('='*70)
print('COMPARISON')
print('='*70)
print(f'FINAL: AUC={patient_auc:.4f}, Spec@100%Rec={best_spec*100:.1f}%')
print(f'Baseline: AUC=0.77, Spec@100%Rec=17.1%')
"
