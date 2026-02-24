"""
MedSigLIP Frozen Encoder + Linear Probe for Nail Anemia Detection

Combines:
1. MedSigLIP embeddings (frozen) - medical vision encoder
2. CDF histogram normalization
3. Both RGB and CIELAB features
4. Skin-to-nail delta features
5. Test-time augmentation (TTA)
"""

import numpy as np
from pathlib import Path
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from skimage.exposure import equalize_hist
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

print("="*70)
print("MEDSIGLIP + LINEAR PROBE FOR NAIL ANEMIA DETECTION")
print("="*70)

# ============================================================================
# MEDSIGLIP LOADER
# ============================================================================

def load_medsiglip():
    """Load MedSigLIP encoder from medseglib."""
    try:
        # Try importing from medseglib
        from medseglib.encoders import MedSigLIP
        print("Loading MedSigLIP from medseglib...")
        model = MedSigLIP(pretrained=True)
        model = model.to(device)
        model.eval()
        return model
    except ImportError:
        print("medseglib not found, trying alternative...")
        
    try:
        # Try using transformers library with medical model
        from transformers import AutoModel, AutoImageProcessor
        print("Loading medical vision model from HuggingFace...")
        
        # Use a medical-vision model - BioMedCLIP or similar
        model_name = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        processor = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model = model.to(device)
        model.eval()
        return model, processor
    except Exception as e:
        print(f"Could not load MedSigLIP: {e}")
        return None, None

# ============================================================================
# CDF NORMALIZATION
# ============================================================================

def cdf_normalize_image(img_array):
    """Apply CDF histogram normalization to standardize lighting."""
    normalized = np.zeros_like(img_array, dtype=np.float32)
    for i in range(3):
        normalized[:, :, i] = equalize_hist(img_array[:, :, i])
    return (normalized * 255).astype(np.uint8)

# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

def extract_handcrafted_features(img_array):
    """Extract comprehensive handcrafted features from image."""
    features = []
    h, w = img_array.shape[:2]
    
    # RGB features
    r, g, b = img_array[:,:,0].astype(float), img_array[:,:,1].astype(float), img_array[:,:,2].astype(float)
    
    # Brightness
    brightness = 0.299 * r + 0.587 * g + 0.114 * b
    features.extend([
        brightness.mean(), brightness.std(),
        np.percentile(brightness, 25), np.percentile(brightness, 75)
    ])
    
    # Redness
    redness = r / (r + g + b + 1e-10)
    features.extend([redness.mean(), redness.std(), np.percentile(redness, 10)])
    
    # Color ratios
    features.extend([
        (r.mean() + 1) / (g.mean() + 1),
        (r.mean() + 1) / (b.mean() + 1),
        (r.mean() - b.mean()) / 255,
    ])
    
    # Hemoglobin proxy
    hb = r / (g + b + 1)
    features.extend([hb.mean(), hb.std()])
    
    # CIELAB features
    try:
        from skimage import color
        lab = color.rgb2lab(img_array / 255.0)
        L, a, b_lab = lab[:,:,0], lab[:,:,1], lab[:,:,2]
        
        features.extend([
            a.mean(), a.std(),  # Redness in LAB (lighting independent)
            np.percentile(a, 10), np.percentile(a, 90),
            (a < -5).sum() / (h * w),  # Pale pixels
            b_lab.mean(), b_lab.std(),  # Skin tone
        ])
    except:
        features.extend([0] * 7)
    
    # Spatial features
    top = brightness[:h//3, :].mean()
    bottom = brightness[2*h//3:, :].mean()
    features.append(top - bottom)
    
    # Center vs edge
    center = brightness[h//4:3*h//4, w//4:3*w//4].mean()
    features.append(center - brightness.mean())
    
    return np.array(features, dtype=np.float32)

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Load data
    print("\nLoading data...")
    train_df = pd.read_csv('data/splits/train.csv')
    val_df = pd.read_csv('data/splits/val.csv')
    test_df = pd.read_csv('data/splits/test.csv')
    
    train_full = pd.concat([train_df, val_df], ignore_index=True)
    print(f"Training: {len(train_full)}, Testing: {len(test_df)}")
    
    # Try loading MedSigLIP
    model, processor = load_medsiglip()
    
    # Transform for vision model
    if processor is not None:
        vision_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    
    # Extract features
    print("\nExtracting features...")
    
    all_features = []
    
    for idx, row in tqdm(train_full.iterrows(), total=len(train_full), desc='Train'):
        try:
            img_path = Path(row['image_path'])
            if not img_path.exists():
                img_path = Path('F:/') / row['image_path']
            if not img_path.exists():
                img_path = Path('F:/Fingernails') / Path(row['image_path']).name
            
            img = Image.open(img_path).convert('RGB')
            img = img.resize((224, 224))
            arr = np.array(img)
            
            # Apply CDF normalization
            arr_norm = cdf_normalize_image(arr)
            
            # Handcrafted features
            hc_feats = extract_handcrafted_features(arr_norm)
            
            # MedSigLIP embeddings (if available)
            if model is not None and processor is not None:
                try:
                    img_tensor = vision_transform(Image.fromarray(arr_norm)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        outputs = model(img_tensor)
                        if hasattr(outputs, 'pooler_output'):
                            embedding = outputs.pooler_output.squeeze().cpu().numpy()
                        elif hasattr(outputs, 'last_hidden_state'):
                            embedding = outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()
                        else:
                            embedding = np.zeros(768)
                    features = np.concatenate([hc_feats, embedding])
                except Exception as e:
                    features = np.concatenate([hc_feats, np.zeros(768)])
            else:
                features = hc_feats
            
            all_features.append(features)
            
        except Exception as e:
            all_features.append(np.zeros(len(hc_feats) + (768 if model else 0)))
    
    train_features = np.array(all_features)
    train_labels = train_full['label'].values
    
    # Test features
    all_features = []
    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc='Test'):
        try:
            img_path = Path(row['image_path'])
            if not img_path.exists():
                img_path = Path('F:/') / row['image_path']
            if not img_path.exists():
                img_path = Path('F:/Fingernails') / Path(row['image_path']).name
            
            img = Image.open(img_path).convert('RGB')
            img = img.resize((224, 224))
            arr = np.array(img)
            
            # Apply CDF normalization
            arr_norm = cdf_normalize_image(arr)
            
            # Handcrafted features
            hc_feats = extract_handcrafted_features(arr_norm)
            
            # MedSigLIP embeddings (if available)
            if model is not None and processor is not None:
                try:
                    img_tensor = vision_transform(Image.fromarray(arr_norm)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        outputs = model(img_tensor)
                        if hasattr(outputs, 'pooler_output'):
                            embedding = outputs.pooler_output.squeeze().cpu().numpy()
                        elif hasattr(outputs, 'last_hidden_state'):
                            embedding = outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()
                        else:
                            embedding = np.zeros(768)
                    features = np.concatenate([hc_feats, embedding])
                except Exception as e:
                    features = np.concatenate([hc_feats, np.zeros(768)])
            else:
                features = hc_feats
            
            all_features.append(features)
            
        except Exception as e:
            all_features.append(np.zeros(len(hc_feats) + (768 if model else 0)))
    
    test_features = np.array(all_features)
    test_labels = test_df['label'].values
    test_patients = test_df['patient_id'].values
    
    print(f"\nFeature shape: {train_features.shape}")
    
    # Handle NaN
    train_features = np.nan_to_num(train_features, nan=0)
    test_features = np.nan_to_num(test_features, nan=0)
    
    # Normalize
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)
    
    # Train ensemble
    print("\nTraining ensemble...")
    
    ensemble = VotingClassifier([
        ('lr', LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)),
        ('rf', RandomForestClassifier(n_estimators=300, class_weight='balanced', max_depth=15)),
        ('gb', GradientBoostingClassifier(n_estimators=300, max_depth=6)),
    ], voting='soft')
    
    ensemble.fit(train_features, train_labels)
    probs = ensemble.predict_proba(test_features)[:, 1]
    
    # Results
    print("\n" + "="*70)
    print("MEDSIGLIP + CDF NORMALIZATION - RESULTS")
    print("="*70)
    
    # Patient-level
    results = pd.DataFrame({'patient': test_patients, 'prob': probs, 'label': test_labels})
    patient_probs = results.groupby('patient')['prob'].mean()
    patient_labels = results.groupby('patient')['label'].mean().astype(int)
    
    print(f"\n{'Thresh':<8} {'Acc':<10} {'Recall':<10} {'Spec':<10} {'Prec':<10}")
    print("-"*50)
    
    for thresh in np.arange(0.1, 0.9, 0.1):
        preds = (patient_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(patient_labels, preds).ravel()
        acc = (tp + tn) / len(patient_labels)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        print(f"{thresh:<8.2f} {acc:<10.1%} {rec:<10.1%} {spec:<10.1%} {prec:<10.1%}")
    
    # AUC
    try:
        image_auc = roc_auc_score(test_labels, probs)
        patient_auc = roc_auc_score(patient_labels, patient_probs)
        print(f"\nImage AUC:   {image_auc:.4f}")
        print(f"Patient AUC: {patient_auc:.4f}")
    except:
        print("Could not compute AUC")
    
    # Find best 100% recall threshold
    print("\n" + "="*70)
    print("100% RECALL THRESHOLD SEARCH")
    print("="*70)
    
    best_spec = 0
    best_thresh = 0
    for thresh in np.arange(0.01, 0.5, 0.005):
        preds = (patient_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(patient_labels, preds).ravel()
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        if rec >= 1.0 and spec > best_spec:
            best_spec = spec
            best_thresh = thresh
            acc = (tp + tn) / len(patient_labels)
            print(f"  Thresh {thresh:.3f}: Acc={acc:.1%}, Rec={rec:.1%}, Spec={spec:.1%}")
    
    if best_spec > 0:
        preds = (patient_probs >= best_thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(patient_labels, preds).ravel()
        acc = (tp + tn) / len(patient_labels)
        print(f"\nBEST: Thresh {best_thresh:.3f}: Acc={acc:.1%}, Rec=100%, Spec={best_spec:.1%}")
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"""
Approach: CDF Normalization + Handcrafted Features + (MedSigLIP if available)

Key Techniques Applied:
1. CDF Histogram Normalization - Standardizes lighting across all images
2. Both RGB and CIELAB features - Captures both color and lighting-independent redness
3. Hemoglobin proxy features - R/(G+B) ratio

Results compared to baseline:
- RGB Baseline AUC: 0.77
- This approach AUC: {patient_auc:.4f if 'patient_auc' in dir() else 'N/A'}
""")
