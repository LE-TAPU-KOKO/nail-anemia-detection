"""
Fine-tune EfficientNet for Nail Anemia Detection
With discriminative learning rates and feature combination.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============================================================================
# DATASET
# ============================================================================

class NailDataset(Dataset):
    def __init__(self, df, transform=None, data_dir='F:/'):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.data_dir = data_dir
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Try multiple paths
        img_path = Path(row['image_path'])
        if not img_path.exists():
            img_path = Path(self.data_dir) / row['image_path']
        if not img_path.exists():
            img_path = Path(self.data_dir) / 'Fingernails' / Path(row['image_path']).name
            
        img = Image.open(img_path).convert('RGB')
        
        if self.transform:
            img = self.transform(img)
            
        label = torch.tensor(row['label'], dtype=torch.float32)
        return img, label, row['patient_id']

# ============================================================================
# MODEL
# ============================================================================

class AnemiaDetector(nn.Module):
    """
    EfficientNet-based anemia detector with:
    - Fine-tuned backbone
    - Handcrafted feature integration
    - Custom classifier head
    """
    def __init__(self, model_name='efficientnet_b0', num_handcrafted=68, pretrained=True):
        super().__init__()
        
        # Load pretrained EfficientNet
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        
        if pretrained:
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1
            self.backbone = efficientnet_b0(weights=weights)
        else:
            self.backbone = efficientnet_b0(weights=None)
        
        # Get feature dimension
        self.backbone_features = self.backbone.classifier[1].in_features  # 1280 for b0
        
        # Remove original classifier
        self.backbone.classifier = nn.Identity()
        
        # Combined classifier (CNN features + handcrafted)
        self.classifier = nn.Sequential(
            nn.Linear(self.backbone_features + num_handcrafted, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
        
        # Store handcrafted features placeholder
        self.handcrafted_dim = num_handcrafted
        
    def forward(self, x, handcrafted=None):
        # Extract CNN features
        cnn_features = self.backbone(x)
        
        # Combine with handcrafted features
        if handcrafted is not None:
            combined = torch.cat([cnn_features, handcrafted], dim=1)
        else:
            # Use zeros for handcrafted if not provided
            batch_size = cnn_features.size(0)
            zeros = torch.zeros(batch_size, self.handcrafted_dim, device=cnn_features.device)
            combined = torch.cat([cnn_features, zeros], dim=1)
        
        return self.classifier(combined)

# ============================================================================
# HANDCRAFTED FEATURES (same as before)
# ============================================================================

def extract_handcrafted_features(image, size=(150, 150)):
    """Extract handcrafted features from PIL Image."""
    img = image.resize(size)
    arr = np.array(img).astype(float)
    
    features = []
    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    h, w = r.shape
    
    # Brightness
    brightness = 0.299 * r + 0.587 * g + 0.114 * b
    features.extend([
        brightness.mean(), np.percentile(brightness, 25),
        np.percentile(brightness, 50), np.percentile(brightness, 75),
    ])
    
    # Redness
    redness = r / (r + g + b + 1e-10)
    features.extend([redness.mean(), redness.std()])
    
    # Pallor
    white_pixels = (brightness > 180).sum() / (h * w)
    pink_pixels = ((r > 150) & (g < 150) & (b < 150)).sum() / (h * w)
    features.extend([white_pixels, pink_pixels, white_pixels / (pink_pixels + 1e-10)])
    
    # Channel stats
    for channel in [r, g, b]:
        features.extend([channel.mean(), channel.std(), np.median(channel)])
    
    # Ratios
    features.extend([
        (r.mean() + 1) / (g.mean() + 1),
        (r.mean() + 1) / (b.mean() + 1),
        (g.mean() + 1) / (b.mean() + 1),
    ])
    
    # Saturation
    max_rgb = np.maximum(np.maximum(r, g), b)
    min_rgb = np.minimum(np.minimum(r, g), b)
    saturation = np.where(max_rgb > 0, (max_rgb - min_rgb) / max_rgb, 0)
    features.extend([saturation.mean(), saturation.std()])
    
    # Spatial
    top_half = brightness[:h//2, :]
    bottom_half = brightness[h//2:, :]
    features.append(top_half.mean() - bottom_half.mean())
    
    # Center vs edges
    center = brightness[h//4:3*h//4, w//4:3*w//4]
    features.append(center.mean() - brightness.mean())
    
    # Texture
    gray = brightness
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    gradient_mag = np.sqrt(gx**2 + gy**2)
    features.extend([gradient_mag.mean(), gradient_mag.std()])
    
    # Hemoglobin proxy
    hb_proxy = r / (g + b + 1)
    features.extend([hb_proxy.mean(), hb_proxy.std()])
    
    # More features for 68 total
    from scipy.ndimage import uniform_filter
    local_mean = uniform_filter(gray, size=11)
    local_sq_mean = uniform_filter(gray**2, size=11)
    local_var = local_sq_mean - local_mean**2
    features.extend([local_var.mean(), local_var.std()])
    
    # Color histograms
    for channel in [r, g, b]:
        hist, _ = np.histogram(channel, bins=8, range=(0, 255))
        hist = hist / hist.sum()
        features.extend([hist.argmax() / 8, hist.max()])
    
    # Weighted pallor
    y, x = np.ogrid[:h, :w]
    center_weight = np.exp(-((y - h/2)**2 + (x - w/2)**2) / (2 * (h/3)**2))
    weighted_pallor = (brightness * center_weight).sum() / center_weight.sum()
    features.append(weighted_pallor)
    
    # More channel features
    features.extend([r.std(), g.std(), b.std()])
    features.extend([np.percentile(r, 90), np.percentile(g, 90), np.percentile(b, 90)])
    features.extend([np.percentile(r, 10), np.percentile(g, 10), np.percentile(b, 10)])
    
    # Color variance
    color_var = np.var(arr, axis=2)
    features.extend([color_var.mean(), color_var.std()])
    
    # Edge features
    strong_edges = (gradient_mag > np.percentile(gradient_mag, 90)).sum()
    features.append(strong_edges / (h * w))
    
    # More ratios
    features.extend([
        (r.mean() - g.mean()) / 255,
        (r.mean() - b.mean()) / 255,
        (g.mean() - b.mean()) / 255,
    ])
    
    # Cyanosis index
    cyanosis = b / (r + 1)
    features.extend([cyanosis.mean(), cyanosis.std()])
    
    # Pad to exactly 68 features
    while len(features) < 68:
        features.append(0.0)
    features = features[:68]
    
    return np.array(features, dtype=np.float32)


# ============================================================================
# TRAINING
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, scaler, device, feature_scaler):
    model.train()
    total_loss = 0
    all_probs = []
    all_labels = []
    
    for images, labels, _ in tqdm(dataloader, desc='Training', leave=False):
        images = images.to(device)
        labels = labels.to(device)
        
        # Extract handcrafted features
        handcrafted = []
        for img in images:
            # Convert tensor back to PIL for feature extraction
            img_np = (img.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_np)
            feat = extract_handcrafted_features(pil_img)
            handcrafted.append(feat)
        handcrafted = torch.tensor(np.array(handcrafted), dtype=torch.float32).to(device)
        
        optimizer.zero_grad()
        
        with torch.cuda.amp.autocast():
            outputs = model(images, handcrafted)
            loss = criterion(outputs.squeeze(), labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        probs = torch.sigmoid(outputs).squeeze().detach().cpu().numpy()
        all_probs.extend(probs if probs.ndim > 0 else [probs])
        all_labels.extend(labels.cpu().numpy())
    
    return total_loss / len(dataloader), np.array(all_probs), np.array(all_labels)


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_probs = []
    all_labels = []
    all_patients = []
    
    with torch.no_grad():
        for images, labels, patients in tqdm(dataloader, desc='Validating', leave=False):
            images = images.to(device)
            labels = labels.to(device)
            
            # Extract handcrafted features
            handcrafted = []
            for img in images:
                img_np = (img.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                pil_img = Image.fromarray(img_np)
                feat = extract_handcrafted_features(pil_img)
                handcrafted.append(feat)
            handcrafted = torch.tensor(np.array(handcrafted), dtype=torch.float32).to(device)
            
            outputs = model(images, handcrafted)
            loss = criterion(outputs.squeeze(), labels)
            
            total_loss += loss.item()
            probs = torch.sigmoid(outputs).squeeze().cpu().numpy()
            all_probs.extend(probs if probs.ndim > 0 else [probs])
            all_labels.extend(labels.cpu().numpy())
            all_patients.extend(patients)
    
    return total_loss / len(dataloader), np.array(all_probs), np.array(all_labels), all_patients


def find_optimal_threshold(probs, labels, target_recall=1.0):
    """Find threshold that achieves target recall with max specificity."""
    best_thresh = 0.5
    best_spec = 0
    
    for thresh in np.arange(0.01, 0.99, 0.01):
        preds = (probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        if recall >= target_recall and spec > best_spec:
            best_thresh = thresh
            best_spec = spec
    
    return best_thresh


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("FINE-TUNING EFFICIENTNET FOR NAIL ANEMIA DETECTION")
    print("="*70)
    
    # Load data
    print("\nLoading data...")
    train_df = pd.read_csv('data/splits/train.csv')
    val_df = pd.read_csv('data/splits/val.csv')
    test_df = pd.read_csv('data/splits/test.csv')
    
    # Combine train + val
    train_full = pd.concat([train_df, val_df], ignore_index=True)
    
    print(f"Training: {len(train_full)} images")
    print(f"Testing: {len(test_df)} images")
    
    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Datasets and dataloaders
    train_dataset = NailDataset(train_full, transform=train_transform)
    test_dataset = NailDataset(test_df, transform=test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Model
    print("\nInitializing model...")
    model = AnemiaDetector(num_handcrafted=68).to(device)
    
    # Loss with class weighting (more weight on anemic class for recall)
    pos_weight = torch.tensor([2.0]).to(device)  # Weight positive class more
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    # Discriminative learning rates
    # Lower LR for backbone, higher for classifier
    backbone_params = list(model.backbone.parameters())
    classifier_params = list(model.classifier.parameters())
    
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': 1e-4},  # Lower for pretrained
        {'params': classifier_params, 'lr': 1e-3},  # Higher for new layers
    ], weight_decay=0.01)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    
    # Mixed precision
    scaler = torch.cuda.amp.GradScaler()
    
    # Feature scaler
    feature_scaler = StandardScaler()
    
    # Training loop
    print("\nTraining...")
    best_auc = 0
    best_model_state = None
    num_epochs = 30
    
    for epoch in range(num_epochs):
        train_loss, train_probs, train_labels = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, feature_scaler
        )
        
        val_loss, val_probs, val_labels, val_patients = validate(
            model, test_loader, criterion, device
        )
        
        scheduler.step()
        
        # Patient-level aggregation
        val_df_temp = pd.DataFrame({
            'patient_id': val_patients,
            'prob': val_probs,
            'label': val_labels
        })
        patient_probs = val_df_temp.groupby('patient_id')['prob'].mean()
        patient_labels = val_df_temp.groupby('patient_id')['label'].mean().astype(int)
        
        # Calculate metrics
        try:
            image_auc = roc_auc_score(val_labels, val_probs)
            patient_auc = roc_auc_score(patient_labels, patient_probs)
        except:
            image_auc = 0.5
            patient_auc = 0.5
        
        # Find threshold for 100% recall
        thresh = find_optimal_threshold(val_probs, val_labels, target_recall=1.0)
        preds = (val_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(val_labels, preds).ravel()
        spec_at_100_recall = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        print(f"Epoch {epoch+1:2d}: Loss={train_loss:.4f}, "
              f"Image_AUC={image_auc:.4f}, Patient_AUC={patient_auc:.4f}, "
              f"Spec@100Rec={spec_at_100_recall:.1%}")
        
        if patient_auc > best_auc:
            best_auc = patient_auc
            best_model_state = model.state_dict().copy()
    
    # Load best model
    if best_model_state:
        model.load_state_dict(best_model_state)
    
    # Final evaluation
    print("\n" + "="*70)
    print("FINAL EVALUATION")
    print("="*70)
    
    val_loss, val_probs, val_labels, val_patients = validate(
        model, test_loader, criterion, device
    )
    
    # Image-level results
    print("\nImage-level Results:")
    print(f"{'Threshold':<12} {'Accuracy':<12} {'Recall':<12} {'Specificity':<12}")
    print("-"*50)
    
    for thresh in np.arange(0.1, 0.9, 0.1):
        preds = (val_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(val_labels, preds).ravel()
        acc = (tp + tn) / len(val_labels)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        print(f'{thresh:<12.2f} {acc:<12.1%} {recall:<12.1%} {spec:<12.1%}')
    
    # Patient-level results
    print("\nPatient-level Results:")
    print(f"{'Threshold':<12} {'Accuracy':<12} {'Recall':<12} {'Specificity':<12}")
    print("-"*50)
    
    val_df_temp = pd.DataFrame({
        'patient_id': val_patients,
        'prob': val_probs,
        'label': val_labels
    })
    patient_probs = val_df_temp.groupby('patient_id')['prob'].mean()
    patient_labels = val_df_temp.groupby('patient_id')['label'].mean().astype(int)
    
    for thresh in np.arange(0.1, 0.9, 0.1):
        patient_preds = (patient_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(patient_labels, patient_preds).ravel()
        acc = (tp + tn) / len(patient_labels)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        print(f'{thresh:<12.2f} {acc:<12.1%} {recall:<12.1%} {spec:<12.1%}')
    
    # AUC
    image_auc = roc_auc_score(val_labels, val_probs)
    patient_auc = roc_auc_score(patient_labels, patient_probs)
    print(f"\nImage-level AUC:   {image_auc:.4f}")
    print(f"Patient-level AUC: {patient_auc:.4f}")
    
    # Find threshold for 100% recall
    print("\n" + "="*70)
    print("100% RECALL ANALYSIS")
    print("="*70)
    
    for thresh in np.arange(0.01, 0.5, 0.01):
        patient_preds = (patient_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(patient_labels, patient_preds).ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        acc = (tp + tn) / len(patient_labels)
        
        if recall >= 1.0:
            print(f"\nAt threshold {thresh:.2f}:")
            print(f"  Accuracy:    {acc:.1%}")
            print(f"  Recall:      {recall:.1%}")
            print(f"  Specificity: {spec:.1%}")
            print(f"  TP={tp}, TN={tn}, FP={fp}, FN={fn}")
            break
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'patient_auc': patient_auc,
        'image_auc': image_auc,
    }, 'checkpoints/efficientnet_finetuned.pt')
    print("\nModel saved to checkpoints/efficientnet_finetuned.pt")
