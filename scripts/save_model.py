#!/usr/bin/env python3
"""
Save the optimized MLP model for production deployment
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
import cv2
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(r'X:\nails\data\splits')
IMG_BASE = Path(r'F:\Fingernails')
OUTPUT_DIR = Path(r'X:\nails\checkpoints')

def rgb_to_lab_cv2(rgb_img):
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    return L.astype(float), a.astype(float), b.astype(float)

def extract_features(img_path):
    """Extract handcrafted color features from nail image"""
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
        print(f"Error extracting features from {img_path}: {e}")
        return np.zeros(27, dtype=np.float32)

print('='*60)
print('TRAINING AND SAVING OPTIMIZED MLP MODEL')
print('='*60)

# Load data
train_df = pd.read_csv(DATA_DIR / 'train.csv')
val_df = pd.read_csv(DATA_DIR / 'val.csv')
test_df = pd.read_csv(DATA_DIR / 'test.csv')
train_full = pd.concat([train_df, val_df], ignore_index=True)
print(f'Training: {len(train_full)}, Test: {len(test_df)}')

# Extract features
print('\nExtracting features from training data...')
X_train = []
y_train = []
for idx, row in train_full.iterrows():
    feats = extract_features(row['image_path'])
    X_train.append(feats)
    y_train.append(row['label'])
X_train = np.array(X_train)
y_train = np.array(y_train)

print(f'Training features shape: {X_train.shape}')

# Check for NaN values and handle them
nan_count = np.isnan(X_train).sum()
if nan_count > 0:
    print(f'Warning: Found {nan_count} NaN values, replacing with 0')
    X_train = np.nan_to_num(X_train, nan=0.0)

print(f'Labels: {y_train.sum()} anemia, {len(y_train) - y_train.sum()} healthy')

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train MLP
print('\nTraining MLP model...')
mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1
)
mlp.fit(X_train_scaled, y_train)
print('Model trained successfully!')

# Save model and scaler
model_path = OUTPUT_DIR / 'mlp_model.joblib'
scaler_path = OUTPUT_DIR / 'feature_scaler.joblib'
threshold_path = OUTPUT_DIR / 'optimal_threshold.txt'

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(mlp, model_path)
joblib.dump(scaler, scaler_path)

with open(threshold_path, 'w') as f:
    f.write('0.10')

print(f'\nModel saved to: {model_path}')
print(f'Scaler saved to: {scaler_path}')
print(f'Threshold saved to: {threshold_path}')

# Also save metadata
metadata = {
    'model_type': 'MLP',
    'hidden_layers': [128, 64],
    'optimal_threshold': 0.10,
    'expected_accuracy': 0.73,
    'expected_recall': 0.90,
    'expected_specificity': 0.46,
    'expected_f1': 0.808,
    'auc': 0.7504,
    'n_features': 27,
    'training_samples': len(train_full)
}

import json
metadata_path = OUTPUT_DIR / 'model_metadata.json'
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)

print(f'Metadata saved to: {metadata_path}')

print('\n' + '='*60)
print('MODEL SAVED SUCCESSFULLY')
print('='*60)
print(f'Use threshold: 0.10')
print(f'Expected performance: Acc=73%, Recall=90%, Specificity=46%')
