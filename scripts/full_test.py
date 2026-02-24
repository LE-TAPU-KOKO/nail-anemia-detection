import torch
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, '.')
from src.training.classifier import LinearClassifier
from src.features.extractor import FeatureExtractor
from PIL import Image
from torchvision import transforms
import pandas as pd
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load test data
test_df = pd.read_csv('data/splits/test.csv')
test_labels = test_df['label'].values

# Load feature extractor
extractor = FeatureExtractor(model_name='resnet50', device=str(device))

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Extract ALL test features
print('Extracting ALL test features...')
test_features = []
for i in tqdm(range(len(test_df))):
    row = test_df.iloc[i]
    img = Image.open(row['image_path']).convert('RGB')
    img_tensor = transform(img)
    feat = extractor.extract(img_tensor)
    test_features.append(feat.numpy())
test_features = np.vstack(test_features)

print(f'Test features shape: {test_features.shape}')
print(f'Test labels distribution: 0s={np.sum(test_labels==0)}, 1s={np.sum(test_labels==1)}')

# Load all models and ensemble
all_probs = []
for model_idx in range(5):
    model_dir = Path(f'checkpoints/ensemble/model_{model_idx}')
    ckpt_path = model_dir / 'best_model.pt'
    if not ckpt_path.exists():
        continue
    
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = LinearClassifier(input_dim=2048, hidden_dim=512, dropout=0.3)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()
    
    test_tensor = torch.tensor(test_features, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(test_tensor).squeeze()
        probs = torch.sigmoid(logits).cpu().numpy()
    
    all_probs.append(probs)
    print(f'Model {model_idx}: mean_prob={probs.mean():.4f}, std_prob={probs.std():.4f}')

# Ensemble
ensemble_probs = np.mean(all_probs, axis=0)
print(f'\nEnsemble: mean_prob={ensemble_probs.mean():.4f}, std_prob={ensemble_probs.std():.4f}')

# Check different thresholds
print('\nThreshold analysis:')
for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
    preds = (ensemble_probs >= thresh).astype(int)
    tp = ((test_labels == 1) & (preds == 1)).sum()
    fn = ((test_labels == 1) & (preds == 0)).sum()
    tn = ((test_labels == 0) & (preds == 0)).sum()
    fp = ((test_labels == 0) & (preds == 1)).sum()
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    accuracy = (tp + tn) / len(test_labels)
    print(f'  Threshold {thresh}: Acc={accuracy:.2%}, Recall={recall:.2%}, Specificity={specificity:.2%}')

# Check why training showed 0% recall
print('\nFirst 20 probs:', ensemble_probs[:20])
print('Last 20 probs:', ensemble_probs[-20:])
