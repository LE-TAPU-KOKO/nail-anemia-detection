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

# Extract test features
print('Extracting test features...')
test_features = []
for i in range(min(100, len(test_df))):
    row = test_df.iloc[i]
    img = Image.open(row['image_path']).convert('RGB')
    img_tensor = transform(img)
    feat = extractor.extract(img_tensor)
    test_features.append(feat.numpy())
test_features = np.vstack(test_features)
test_labels_subset = test_labels[:100]

print(f'Test features shape: {test_features.shape}')
print(f'Test features stats: mean={test_features.mean():.4f}, std={test_features.std():.4f}')
print(f'Test labels: {test_labels_subset[:20]}')

# Load model 0 and check predictions
ckpt_path = Path('checkpoints/ensemble/model_0/best_model.pt')
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
model = LinearClassifier(input_dim=2048, hidden_dim=512, dropout=0.3)
model.load_state_dict(ckpt['model_state_dict'])
model.to(device)
model.eval()

test_tensor = torch.tensor(test_features, dtype=torch.float32).to(device)
with torch.no_grad():
    logits = model(test_tensor).squeeze()
    probs = torch.sigmoid(logits).cpu().numpy()

print(f'\nModel 0 predictions:')
print(f'  Probs: mean={probs.mean():.4f}, std={probs.std():.4f}, min={probs.min():.4f}, max={probs.max():.4f}')
print(f'  First 20 probs: {probs[:20]}')
print(f'  First 20 labels: {test_labels_subset[:20]}')

# Check predictions at threshold 0.5
preds_05 = (probs >= 0.5).astype(int)
correct = (preds_05 == test_labels_subset).sum()
print(f'\n  Preds >= 0.5: {preds_05.sum()}/100')
print(f'  Correct: {correct}/100')

# Check different thresholds
for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
    preds = (probs >= thresh).astype(int)
    tp = ((test_labels_subset == 1) & (preds == 1)).sum()
    fn = ((test_labels_subset == 1) & (preds == 0)).sum()
    tn = ((test_labels_subset == 0) & (preds == 0)).sum()
    fp = ((test_labels_subset == 0) & (preds == 1)).sum()
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f'  Threshold {thresh}: Recall={recall:.2f}, Specificity={specificity:.2f}')
