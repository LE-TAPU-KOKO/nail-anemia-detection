#!/usr/bin/env python3
"""
Flask API for Nail Anemia Detection - Cloud Run Deployment
"""

import os
import io
import json
import numpy as np
from PIL import Image
import joblib
from pathlib import Path
from flask import Flask, request, jsonify
from scipy.ndimage import uniform_filter

app = Flask(__name__)

# Configuration
MODEL_DIR = Path(__file__).parent
THRESHOLD = 0.10

# Global model objects
model = None
scaler = None

def load_model():
    """Load model and scaler at startup"""
    global model, scaler
    model = joblib.load(MODEL_DIR / 'mlp_model.joblib')
    scaler = joblib.load(MODEL_DIR / 'feature_scaler.joblib')
    print("Model loaded successfully!")

def extract_features(img):
    """Extract handcrafted color features from nail image"""
    try:
        # Convert to RGB and resize
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img = img.resize((224, 224))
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
        # Handle negative values from numerical precision
        local_var = np.maximum(local_var, 0)
        features.extend([np.sqrt(local_var).mean(), np.sqrt(local_var).std()])
        
        return np.array(features, dtype=np.float32)
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

def predict(img_bytes):
    """Make prediction on image bytes"""
    try:
        img = Image.open(io.BytesIO(img_bytes))
        features = extract_features(img)
        
        if features is None:
            return None
        
        # Handle NaN values
        features = np.nan_to_num(features, nan=0.0)
        
        # Scale and predict
        features_scaled = scaler.transform(features.reshape(1, -1))
        prob = model.predict_proba(features_scaled)[0, 1]
        
        is_anemic = prob >= THRESHOLD
        
        return {
            'prediction': 'anemia' if is_anemic else 'healthy',
            'probability': float(prob),
            'threshold': THRESHOLD
        }
    except Exception as e:
        print(f"Error in prediction: {e}")
        return None

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model': 'loaded'})

@app.route('/predict', methods=['POST'])
def predict_endpoint():
    """Prediction endpoint"""
    if 'image' not in request.files:
        # Check for base64 image
        if request.json and 'image_base64' in request.json:
            import base64
            img_bytes = base64.b64decode(request.json['image_base64'])
        else:
            return jsonify({'error': 'No image provided'}), 400
    else:
        img_bytes = request.files['image'].read()
    
    result = predict(img_bytes)
    
    if result is None:
        return jsonify({'error': 'Prediction failed'}), 500
    
    # Add recommendation
    if result['prediction'] == 'anemia':
        result['recommendation'] = 'POSITIVE - Please confirm with blood test (hemoglobin/hematocrit)'
    else:
        result['recommendation'] = 'NEGATIVE - Low probability of anemia'
    
    return jsonify(result)

@app.route('/', methods=['GET'])
def root():
    """Root endpoint with usage info"""
    return jsonify({
        'service': 'Nail Anemia Detection API',
        'version': '1.0',
        'endpoints': {
            'health': '/health',
            'predict': '/predict (POST - multipart/form-data with "image" field)'
        },
        'model_info': {
            'threshold': THRESHOLD,
            'expected_accuracy': 0.73,
            'expected_recall': 0.90,
            'expected_specificity': 0.46
        }
    })

if __name__ == '__main__':
    load_model()
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port)
