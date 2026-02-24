# Try MedSigLIP/CLIP + PCA approach
wsl python3 -c "
import os
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
from tqdm import tqdm

DATA_DIR = Path('/mnt/x/nails/data/splits')
IMG_BASE = Path('/mnt/f/Fingernails')

print('='*70)
print('RESNET18 + PCA APPROACH')
print('='*70)

import torch
import torchvision.models as models
from torchvision import transforms

print('Loading ResNet18...')
resnet = models.resnet18(weights='IMAGENET1K_V1')
resnet = torch.nn.Sequential(*list(resnet.children())[:-1])
resnet.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load data
train_df = pd.read_csv(DATA_DIR / 'train.csv')
val_df = pd.read_csv(DATA_DIR / 'val.csv')
test_df = pd.read_csv(DATA_DIR / 'test.csv')
train_full = pd.concat([train_df, val_df], ignore_index=True)

print(f'Training: {len(train_full)}, Test: {len(test_df)}')

def extract_resnet_features(img_path):
    try:
        img_path = Path(img_path)
        if not img_path.exists():
            img_path = IMG_BASE / img_path.name
        img = Image.open(img_path).convert('RGB')
        img_t = transform(img).unsqueeze(0)
        with torch.no_grad():
            feat = resnet(img_t).squeeze()
        return feat.numpy()
    except:
        return np.zeros(512)

print('Extracting ResNet18 features (full dataset)...')
train_features = []
for path in tqdm(train_full['image_path'], desc='Train'):
    train_features.append(extract_resnet_features(path))
train_features = np.array(train_features)

test_features = []
for path in tqdm(test_df['image_path'], desc='Test'):
    test_features.append(extract_resnet_features(path))
test_features = np.array(test_features)

train_labels = train_full['label'].values
test_labels = test_df['label'].values
test_patients = test_df['patient_id'].values

print(f'Feature dim: {train_features.shape[1]}')

# Apply PCA
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score

# Normalize
scaler = StandardScaler()
train_features = scaler.fit_transform(train_features)
test_features = scaler.transform(test_features)

# PCA to reduce dimensions
n_components = min(15, train_features.shape[1], train_features.shape[0])
print(f'Applying PCA: {train_features.shape[1]} -> {n_components} components')

pca = PCA(n_components=n_components)
train_pca = pca.fit_transform(train_features)
test_pca = pca.transform(test_features)

print(f'Explained variance: {pca.explained_variance_ratio_.sum():.2%}')

# Train Logistic Regression
print('Training Logistic Regression...')
lr = LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0)
lr.fit(train_pca, train_labels)
lr_probs = lr.predict_proba(test_pca)[:,1]

# Random Forest
print('Training Random Forest...')
rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', max_depth=10)
rf.fit(train_pca, train_labels)
rf_probs = rf.predict_proba(test_pca)[:,1]

# Ensemble
ensemble_probs = (lr_probs + rf_probs) / 2

# Results
print('')
print('='*70)
print('RESULTS')
print('='*70)

models = {
    'Logistic Regression': lr_probs,
    'Random Forest': rf_probs,
    'Ensemble': ensemble_probs
}

for name, probs in models.items():
    results = pd.DataFrame({'patient': test_patients, 'prob': probs, 'label': test_labels})
    p_probs = results.groupby('patient')['prob'].mean()
    p_labels = results.groupby('patient')['label'].mean().astype(int)
    
    auc = roc_auc_score(p_labels, p_probs)
    
    # Best spec at 100% recall
    best_spec = 0
    for thresh in np.arange(0.01, 0.5, 0.005):
        preds = (p_probs >= thresh).astype(int)
        if len(np.unique(preds)) < 2:
            continue
        tn, fp, fn, tp = confusion_matrix(p_labels, preds).ravel()
        rec = tp/(tp+fn) if (tp+fn)>0 else 0
        spec = tn/(tn+fp) if (tn+fp)>0 else 0
        if rec >= 1.0 and spec > best_spec: best_spec = spec
    
    print(f'{name}: AUC={auc:.4f}, Spec@100%Rec={best_spec*100:.1f}%')

print('')
print(f'Baseline: AUC=0.77, Spec@100%Rec=17.1%')
"
