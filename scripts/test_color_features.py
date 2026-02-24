"""
Test using simple color-based features for anemia detection.
Anemia often causes pallor (paleness) which can be detected in nail color.
"""
import torch
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, '.')
from PIL import Image
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix
from tqdm import tqdm

def extract_color_features(image_path, size=(100, 100)):
    """Extract color-based features from nail image."""
    img = Image.open(image_path).convert('RGB')
    img = img.resize(size)
    arr = np.array(img)
    
    # Split channels
    r = arr[:, :, 0].flatten().astype(float)
    g = arr[:, :, 1].flatten().astype(float)
    b = arr[:, :, 2].flatten().astype(float)
    
    # Compute features
    features = []
    
    # Mean channel values
    features.extend([r.mean(), g.mean(), b.mean()])
    
    # Std of channels
    features.extend([r.std(), g.std(), b.std()])
    
    # Channel ratios
    features.extend([
        (r / (g + 1)).mean(),  # R/G ratio
        (r / (b + 1)).mean(),  # R/B ratio
        (g / (b + 1)).mean(),  # G/B ratio
    ])
    
    # Brightness
    brightness = (0.299 * r + 0.587 * g + 0.114 * b)
    features.extend([brightness.mean(), brightness.std()])
    
    # Redness index
    redness = (r - g) / (r + g + 1)
    features.extend([redness.mean(), redness.std()])
    
    # Pallor index (inverse of redness)
    pallor = (g + b) / (r + g + b + 1)
    features.extend([pallor.mean(), pallor.std()])
    
    # Percentiles
    for p in [25, 50, 75]:
        features.extend([
            np.percentile(r, p),
            np.percentile(g, p),
            np.percentile(b, p),
        ])
    
    # Color variance (measure of color variation)
    color_var = np.var(arr, axis=2).mean()
    features.append(color_var)
    
    return np.array(features)

# Load data
train_df = pd.read_csv('data/splits/train.csv')
val_df = pd.read_csv('data/splits/val.csv')
test_df = pd.read_csv('data/splits/test.csv')

print('Extracting color features...')

# Extract features
def extract_all_features(df):
    features = []
    for path in tqdm(df['image_path']):
        feat = extract_color_features(path)
        features.append(feat)
    return np.vstack(features)

print('Training set:')
train_features = extract_all_features(train_df)
train_labels = train_df['label'].values

print('Validation set:')
val_features = extract_all_features(val_df)
val_labels = val_df['label'].values

print('Test set:')
test_features = extract_all_features(test_df)
test_labels = test_df['label'].values

print(f'\nFeature shape: {train_features.shape}')

# Normalize features
mean = train_features.mean(axis=0)
std = train_features.std(axis=0) + 1e-8
train_features = (train_features - mean) / std
val_features = (val_features - mean) / std
test_features = (test_features - mean) / std

# Check feature differences
train_anemic = train_features[train_labels == 1]
train_nonanemic = train_features[train_labels == 0]

print(f'\nColor feature differences:')
for i in range(min(10, train_features.shape[1])):
    diff = train_anemic[:, i].mean() - train_nonanemic[:, i].mean()
    print(f'  Feature {i}: anemic_mean={train_anemic[:, i].mean():.4f}, nonanemic_mean={train_nonanemic[:, i].mean():.4f}, diff={diff:.4f}')

# Train logistic regression
print('\nTraining logistic regression...')
clf = LogisticRegression(max_iter=1000, class_weight='balanced')
clf.fit(train_features, train_labels)

# Predictions
val_probs = clf.predict_proba(val_features)[:, 1]
test_probs = clf.predict_proba(test_features)[:, 1]

# Find threshold for 100% recall
print('\nFinding threshold for 100% recall...')
for thresh in np.arange(0.01, 0.5, 0.01):
    val_preds = (val_probs >= thresh).astype(int)
    recall = recall_score(val_labels, val_preds)
    if recall >= 1.0:
        # Calculate specificity
        tn, fp, fn, tp = confusion_matrix(val_labels, val_preds).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        print(f'  Threshold {thresh:.2f}: Val Recall={recall:.2%}, Val Specificity={specificity:.2%}')
        break

# Test set results
print('\nTest set results:')
for thresh in [0.2, 0.3, 0.4, 0.5]:
    preds = (test_probs >= thresh).astype(int)
    acc = accuracy_score(test_labels, preds)
    recall = recall_score(test_labels, preds)
    tn, fp, fn, tp = confusion_matrix(test_labels, preds).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f'  Threshold {thresh}: Acc={acc:.2%}, Recall={recall:.2%}, Specificity={specificity:.2%}')

print('\nFeature importances (top 10):')
importance = np.abs(clf.coef_[0])
top_indices = np.argsort(importance)[-10:]
for idx in reversed(top_indices):
    print(f'  Feature {idx}: importance={importance[idx]:.4f}')
