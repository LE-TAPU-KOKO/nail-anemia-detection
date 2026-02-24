import torch
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, '.')
from src.training.classifier import LinearClassifier

# Load all models and check predictions
for model_idx in range(5):
    model_dir = Path(f'checkpoints/ensemble/model_{model_idx}')
    ckpt_path = model_dir / 'best_model.pt'
    if not ckpt_path.exists():
        print(f'Model {model_idx}: No checkpoint')
        continue
    
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = LinearClassifier(input_dim=2048, hidden_dim=512, dropout=0.3)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    
    # Test with random features
    test_tensor = torch.randn(100, 2048)
    with torch.no_grad():
        logits = model(test_tensor).squeeze()
        probs = torch.sigmoid(logits).numpy()
    
    epoch = ckpt['epoch']
    recall = ckpt['metrics']['recall']
    print(f'Model {model_idx}: Epoch {epoch}, Val Recall {recall:.4f}')
    print(f'  Random probs: mean={probs.mean():.4f}, std={probs.std():.4f}, min={probs.min():.4f}, max={probs.max():.4f}')
    print(f'  Preds >= 0.5: {(probs >= 0.5).sum()}/100')
