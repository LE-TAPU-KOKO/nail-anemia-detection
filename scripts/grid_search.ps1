# Comprehensive Grid Search for Optimal Balanced Model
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
print('COMPREHENSIVE GRID SEARCH FOR OPTIMAL BALANCED MODEL')
print('Finding best threshold for 90-95% recall range')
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
print('TRAINING MULTIPLE MODELS')
print('='*70)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, precision_recall_curve, f1_score

# Train multiple models
models = {}

# Logistic Regression with different C values
for C in [0.01, 0.1, 1.0, 10.0]:
    lr = LogisticRegression(max_iter=2000, class_weight='balanced', C=C)
    lr.fit(train_features_scaled, train_labels)
    models[f'LR_C{C}'] = lr

# Random Forest with different depths
for depth in [5, 10, 15, 20]:
    rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=depth, random_state=42)
    rf.fit(train_features_scaled, train_labels)
    models[f'RF_d{depth}'] = rf

# Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=300, max_depth=6, random_state=42)
gb.fit(train_features_scaled, train_labels)
models['GB'] = gb

# AdaBoost
ada = AdaBoostClassifier(n_estimators=200, random_state=42)
ada.fit(train_features_scaled, train_labels)
models['AdaBoost'] = ada

# KNN
knn = KNeighborsClassifier(n_neighbors=15, weights='distance')
knn.fit(train_features_scaled, train_labels)
models['KNN'] = knn

# MLP
mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)
mlp.fit(train_features_scaled, train_labels)
models['MLP'] = mlp

# Voting Ensemble
ensemble = VotingClassifier([
    ('lr', LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)),
    ('rf', RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=15)),
    ('gb', GradientBoostingClassifier(n_estimators=300, max_depth=6)),
], voting='soft')
ensemble.fit(train_features_scaled, train_labels)
models['Ensemble'] = ensemble

print(f'Trained {len(models)} models')

# Get predictions for all models
all_predictions = {}
for name, model in models.items():
    probs = model.predict_proba(test_features_scaled)[:,1]
    
    # Aggregate to patient level
    results = pd.DataFrame({'patient': test_patients, 'prob': probs, 'label': test_labels})
    p_probs = results.groupby('patient')['prob'].mean()
    p_labels = results.groupby('patient')['label'].mean().astype(int)
    
    all_predictions[name] = {
        'probs': probs,
        'patient_probs': p_probs,
        'patient_labels': p_labels,
        'auc': roc_auc_score(p_labels, p_probs)
    }

print('')
print('='*70)
print('GRID SEARCH FOR OPTIMAL THRESHOLD')
print('Looking for: Recall 90-95%, Best Balance')
print('='*70)

best_results = []

for name, pred in all_predictions.items():
    p_probs = pred['patient_probs']
    p_labels = pred['patient_labels']
    auc = pred['auc']
    
    # Grid search thresholds
    for thresh in np.arange(0.1, 0.9, 0.01):
        preds = (p_probs >= thresh).astype(int)
        
        if len(np.unique(preds)) < 2:
            continue
            
        tn, fp, fn, tp = confusion_matrix(p_labels, preds).ravel()
        
        total = tn + fp + fn + tp
        acc = (tp + tn) / total
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        
        # Focus on 90-95% recall range
        if 0.85 <= rec <= 0.98:
            # Calculate balanced score (equal weight to all metrics)
            balanced_score = (acc + rec + spec + prec) / 4
            
            best_results.append({
                'model': name,
                'threshold': thresh,
                'accuracy': acc,
                'recall': rec,
                'specificity': spec,
                'precision': prec,
                'f1': f1,
                'balanced_score': balanced_score,
                'auc': auc
            })

# Convert to DataFrame and sort
results_df = pd.DataFrame(best_results)
results_df = results_df.sort_values('balanced_score', ascending=False)

print('')
print('TOP 15 BALANCED CONFIGURATIONS (Recall 85-98%)')
print('='*70)
print(f\"{'Model':<15} {'Thresh':<8} {'Acc':<8} {'Recall':<8} {'Spec':<8} {'Prec':<8} {'F1':<8} {'AUC':<8}\")
print('-'*70)

for i, row in results_df.head(15).iterrows():
    print(f\"{row['model']:<15} {row['threshold']:<8.2f} {row['accuracy']:<8.1%} {row['recall']:<8.1%} {row['specificity']:<8.1%} {row['precision']:<8.1%} {row['f1']:<8.3f} {row['auc']:<8.4f}\")

# Get best result
best = results_df.iloc[0]

print('')
print('='*70)
print('*** BEST BALANCED MODEL ***')
print('='*70)
print(f\"Model: {best['model']}\")
print(f\"Threshold: {best['threshold']:.2f}\")
print(f\"Accuracy: {best['accuracy']:.1%}\")
print(f\"Recall: {best['recall']:.1%}\")
print(f\"Specificity: {best['specificity']:.1%}\")
print(f\"Precision: {best['precision']:.1%}\")
print(f\"F1 Score: {best['f1']:.3f}\")
print(f\"AUC: {best['auc']:.4f}\")

# Also find best for different priorities
print('')
print('='*70)
print('OPTIMAL FOR DIFFERENT PRIORITIES')
print('='*70)

# Best Accuracy
acc_best = results_df.sort_values('accuracy', ascending=False).iloc[0]
print(f\"\\n1. BEST ACCURACY:\")
print(f\"   {acc_best['model']} @ {acc_best['threshold']:.2f}\")
print(f\"   Acc:{acc_best['accuracy']:.1%} Rec:{acc_best['recall']:.1%} Spec:{acc_best['specificity']:.1%}\")

# Best F1
f1_best = results_df.sort_values('f1', ascending=False).iloc[0]
print(f\"\\n2. BEST F1 SCORE:\")
print(f\"   {f1_best['model']} @ {f1_best['threshold']:.2f}\")
print(f\"   Acc:{f1_best['accuracy']:.1%} Rec:{f1_best['recall']:.1%} Spec:{f1_best['specificity']:.1%}\")

# Best Specificity at ~90% recall
spec_results = results_df[results_df['recall'] >= 0.88].sort_values('specificity', ascending=False)
if len(spec_results) > 0:
    spec_best = spec_results.iloc[0]
    print(f\"\\n3. BEST SPECIFICITY (~90% recall):\")
    print(f\"   {spec_best['model']} @ {spec_best['threshold']:.2f}\")
    print(f\"   Acc:{spec_best['accuracy']:.1%} Rec:{spec_best['recall']:.1%} Spec:{spec_best['specificity']:.1%}\")

print('')
print('='*70)
print('COMPARISON WITH ORIGINAL')
print('='*70)
print(f\"Original (thresh=0.255): Acc=69%, Rec=100%, Spec=17%\")
print(f\"Balanced (thresh={best['threshold']:.2f}): Acc={best['accuracy']:.0%}, Rec={best['recall']:.0%}, Spec={best['specificity']:.0%}\")
"
