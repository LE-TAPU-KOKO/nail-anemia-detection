#!/usr/bin/env python3
"""
Production-ready inference script for nail anemia detection
Usage: python inference_production.py <image_path>
"""

import os
import sys
import numpy as np
from pathlib import Path
import joblib
import json
from PIL import Image

# Configuration
CHECKPOINT_DIR = Path(r'X:\nails\checkpoints')
DEFAULT_THRESHOLD = 0.10

def load_model():
    """Load the trained model and preprocessing components"""
    model = joblib.load(CHECKPOINT_DIR / 'mlp_model.joblib')
    scaler = joblib.load(CHECKPOINT_DIR / 'feature_scaler.joblib')
    
    with open(CHECKPOINT_DIR / 'model_metadata.json', 'r') as f:
        metadata = json.load(f)
    
    with open(CHECKPOINT_DIR / 'optimal_threshold.txt', 'r') as f:
        threshold = float(f.read().strip())
    
    return model, scaler, threshold, metadata

def extract_features(img_path):
    """Extract handcrafted color features from nail image"""
    import cv2
    from scipy.ndimage import uniform_filter
    
    try:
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
        local_mean = uniform_filter(brightness, size=7)
        local_var = uniform_filter((brightness - local_mean)**2, size=7)
        features.extend([np.sqrt(local_var).mean(), np.sqrt(local_var).std()])
        
        return np.array(features, dtype=np.float32)
    except Exception as e:
        print(f"Error extracting features from {img_path}: {e}")
        return None

def predict(img_path, model=None, scaler=None, threshold=None):
    """
    Make a prediction on a single nail image
    
    Returns:
        dict: {
            'prediction': 'anemia' or 'healthy',
            'probability': float (probability of anemia),
            'threshold_used': float,
            'recommendation': str
        }
    """
    # Load model if not provided
    if model is None:
        model, scaler, threshold, metadata = load_model()
    
    # Extract features
    features = extract_features(img_path)
    if features is None:
        return {
            'error': f'Failed to extract features from {img_path}',
            'prediction': 'error',
            'probability': 0.0
        }
    
    # Handle NaN values
    features = np.nan_to_num(features, nan=0.0)
    
    # Scale and predict
    features_scaled = scaler.transform(features.reshape(1, -1))
    prob = model.predict_proba(features_scaled)[0, 1]
    
    # Apply threshold
    is_anemic = prob >= threshold
    
    # Determine recommendation
    if is_anemic:
        recommendation = "POSITIVE - Please confirm with blood test (hemoglobin/hematocrit)"
    else:
        recommendation = "NEGATIVE - Low probability of anemia"
    
    return {
        'prediction': 'anemia' if is_anemic else 'healthy',
        'probability': float(prob),
        'threshold_used': threshold,
        'recommendation': recommendation
    }

def batch_predict(image_paths, model=None, scaler=None, threshold=None):
    """Make predictions on multiple images"""
    results = []
    for img_path in image_paths:
        result = predict(img_path, model, scaler, threshold)
        result['image_path'] = str(img_path)
        results.append(result)
    return results

def main():
    if len(sys.argv) < 2:
        print("Usage: python inference_production.py <image_path>")
        print("       python inference_production.py <image_dir>")
        sys.exit(1)
    
    input_path = Path(sys.argv[1])
    
    # Load model
    print("Loading model...")
    model, scaler, threshold, metadata = load_model()
    print(f"Model loaded: {metadata['model_type']}")
    print(f"Threshold: {threshold}")
    print(f"Expected performance: Acc={metadata['expected_accuracy']:.0%}, Recall={metadata['expected_recall']:.0%}, Spec={metadata['expected_specificity']:.0%}")
    print()
    
    if input_path.is_file():
        # Single image
        print(f"Predicting: {input_path}")
        result = predict(input_path, model, scaler, threshold)
        
        print(f"\n{'='*50}")
        print(f"RESULT: {result['prediction'].upper()}")
        print(f"Probability of anemia: {result['probability']:.1%}")
        print(f"Threshold used: {result['threshold_used']}")
        print(f"\nRecommendation: {result['recommendation']}")
        print(f"{'='*50}")
        
    elif input_path.is_dir():
        # Directory of images
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_paths = [f for f in input_path.iterdir() if f.suffix.lower() in image_extensions]
        
        print(f"Found {len(image_paths)} images")
        results = batch_predict(image_paths, model, scaler, threshold)
        
        # Aggregate results (majority vote)
        anemia_count = sum(1 for r in results if r['prediction'] == 'anemia')
        healthy_count = len(results) - anemia_count
        
        avg_prob = np.mean([r['probability'] for r in results])
        
        print(f"\n{'='*50}")
        print(f"BATCH RESULT:")
        print(f"Anemia: {anemia_count}, Healthy: {healthy_count}")
        print(f"Average probability: {avg_prob:.1%}")
        print(f"Overall prediction: {'ANEMIA' if anemia_count > healthy_count else 'HEALTHY'}")
        print(f"{'='*50}")
        
    else:
        print(f"Error: {input_path} not found")
        sys.exit(1)

if __name__ == '__main__':
    main()
