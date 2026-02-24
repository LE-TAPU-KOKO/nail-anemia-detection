import torch
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, '.')
from src.features.extractor import FeatureExtractor
from PIL import Image
from torchvision import transforms
import pandas as pd

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load data
train_df = pd.read_csv('data/splits/train.csv')
test_df = pd.read_csv('data/splits/test.csv')

print('Label distribution:')
print(f'Train: 0s={sum(train_df.label==0)}, 1s={sum(train_df.label==1)}')
print(f'Test: 0s={sum(test_df.label==0)}, 1s={sum(test_df.label==1)}')

# Load feature extractor
extractor = FeatureExtractor(model_name='resnet50', device=str(device))

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Sample features randomly from both classes
def extract_features_balanced(df, n_per_class=50):
    # Sample n_per_class from each class
    anemic_df = df[df.label == 1].sample(min(n_per_class, sum(df.label==1)), random_state=42)
    nonanemic_df = df[df.label == 0].sample(min(n_per_class, sum(df.label==0)), random_state=42)
    sampled = pd.concat([anemic_df, nonanemic_df])
    
    features = []
    labels = []
    for _, row in sampled.iterrows():
        img = Image.open(row['image_path']).convert('RGB')
        img_tensor = transform(img)
        feat = extractor.extract(img_tensor)
        features.append(feat.numpy())
        labels.append(row['label'])
    return np.vstack(features), np.array(labels)

print('\nExtracting train features (balanced)...')
train_features, train_labels = extract_features_balanced(train_df, 50)

print('Extracting test features (balanced)...')
test_features, test_labels = extract_features_balanced(test_df, 50)

# Compute statistics
print('\n=== Feature Statistics ===')
print(f'Train features: mean={train_features.mean():.4f}, std={train_features.std():.4f}')
print(f'Test features: mean={test_features.mean():.4f}, std={test_features.std():.4f}')

# Check anemic vs non-anemic
train_anemic = train_features[train_labels == 1]
train_nonanemic = train_features[train_labels == 0]
test_anemic = test_features[test_labels == 1]
test_nonanemic = test_features[test_labels == 0]

print(f'\nTrain anemic: mean={train_anemic.mean():.4f}, std={train_anemic.std():.4f}, n={len(train_anemic)}')
print(f'Train non-anemic: mean={train_nonanemic.mean():.4f}, std={train_nonanemic.std():.4f}, n={len(train_nonanemic)}')
print(f'Test anemic: mean={test_anemic.mean():.4f}, std={test_anemic.std():.4f}, n={len(test_anemic)}')
print(f'Test non-anemic: mean={test_nonanemic.mean():.4f}, std={test_nonanemic.std():.4f}, n={len(test_nonanemic)}')

# Check feature-wise difference
diff_train = train_anemic.mean(axis=0) - train_nonanemic.mean(axis=0)
print(f'\nFeature-wise difference (anemic - non-anemic) in train:')
print(f'  Mean diff: {diff_train.mean():.6f}')
print(f'  Std diff: {diff_train.std():.6f}')
print(f'  Max abs diff: {np.abs(diff_train).max():.6f}')

# Visualize top features with largest differences
top_k = 10
top_indices = np.argsort(np.abs(diff_train))[-top_k:]
print(f'\nTop {top_k} features with largest differences:')
for idx in reversed(top_indices):
    print(f'  Feature {idx}: diff={diff_train[idx]:.4f}')

# Check if these features are also different in test
diff_test = test_anemic.mean(axis=0) - test_nonanemic.mean(axis=0)
print(f'\nCorrelation of train/test feature differences: {np.corrcoef(diff_train, diff_test)[0,1]:.4f}')
