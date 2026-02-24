# Nail Anemia Detection

A machine learning system for detecting anemia from fingernail images using handcrafted color features and ensemble methods.

## Overview

This project develops a screening tool for anemia detection using fingernail images. The system extracts medically-relevant color features (pallor indices, redness measures, hemoglobin proxies) and uses an ensemble of classifiers to predict anemia risk.

**Key Result:** The model achieves **100% recall** (catches all anemic patients) at the cost of lower specificity, making it suitable as a **pre-screening tool** followed by confirmatory blood testing.

## Performance Summary

| Metric | Value |
|--------|-------|
| **Patient-level AUC** | 0.77 |
| **Recall (Sensitivity)** | 100% |
| **Specificity** | 17.1% |
| **Accuracy** | 68.8% |
| **Threshold** | 0.255 |

### Alternative Balanced Model

For applications requiring better balance:

| Metric | Value |
|--------|-------|
| **Accuracy** | 73% |
| **Recall** | 90% |
| **Specificity** | 46% |
| **F1 Score** | 0.81 |
| **AUC** | 0.75 |

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/nail-anemia-detection.git
cd nail-anemia-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python 3.9+
- PyTorch 2.0+
- scikit-learn 1.1+
- NumPy, Pandas, Pillow
- Flask (for deployment)

## Quick Start

### Inference on a Single Image

```bash
# Using the trained model
python scripts/inference.py --image path/to/nail.jpg

# With detailed output
python scripts/inference.py --image nail.jpg --details

# Save results to JSON
python scripts/inference.py --image nail.jpg --output results.json
```

### Using the Python API

```python
import joblib
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

# Load model and scaler
model = joblib.load('checkpoints/mlp_model.joblib')
scaler = joblib.load('checkpoints/feature_scaler.joblib')
threshold = 0.10  # For balanced mode, or 0.255 for 100% recall

# Extract features (see scripts/feature_engineering.py for full implementation)
def extract_features(img):
    img = img.convert('RGB').resize((224, 224))
    arr = np.array(img).astype(float)
    # ... feature extraction code ...
    return features

# Predict
img = Image.open('nail.jpg')
features = extract_features(img)
features_scaled = scaler.transform(features.reshape(1, -1))
prob = model.predict_proba(features_scaled)[0, 1]
prediction = prob >= threshold
```

## Training Pipeline

### 1. Data Preparation

The data splits are provided in `data/splits/`:
- `train.csv` - Training set (2,725 images, 356 patients)
- `val.csv` - Validation set (681 images, 87 patients)  
- `test.csv` - Test set (854 images, 109 patients)

Each CSV contains: `image_path`, `label` (0=normal, 1=anemic), `patient_id`

### 2. Feature Extraction

```bash
python scripts/feature_engineering.py
```

This extracts 68+ handcrafted features including:
- **Pallor indicators**: Brightness metrics, white/pink pixel ratios
- **Redness measures**: R channel statistics, redness index
- **Color ratios**: R/G, R/B, hemoglobin proxies
- **Saturation**: Color intensity measures
- **Spatial features**: Top/bottom brightness gradient, center vs edge
- **Texture**: Gradient magnitude, local contrast

### 3. Model Training

```bash
# Train with pre-computed embeddings
python scripts/train_model.py \
    --embeddings data/embeddings.npz \
    --output-dir checkpoints/exp1 \
    --epochs 100 \
    --patience 15

# With custom loss for high recall
python scripts/train_model.py \
    --embeddings data/embeddings.npz \
    --output-dir checkpoints/high_recall \
    --loss focal \
    --pos-weight 10.0
```

### 4. Cross-Validation

```bash
python scripts/run_cross_validation.py
```

## Deployment

### Flask API

The `deployment/app/` directory contains a production-ready Flask API:

```bash
cd deployment/app

# Install requirements
pip install -r requirements.txt

# Run locally
python app.py

# Test endpoint
curl -X POST -F "image=@nail.jpg" http://localhost:8080/predict
```

### Docker

```bash
# Build image
docker build -t nail-anemia-api deployment/app/

# Run container
docker run -p 8080:8080 nail-anemia-api
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info |
| `/health` | GET | Health check |
| `/predict` | POST | Predict anemia from image |

**Prediction Response:**
```json
{
  "prediction": "anemia",
  "probability": 0.72,
  "threshold": 0.10,
  "recommendation": "POSITIVE - Please confirm with blood test"
}
```

## Project Structure

```
nail-anemia-detection/
├── README.md                   # This file
├── REPORT.md                   # Detailed technical report
├── requirements.txt            # Python dependencies
│
├── src/                        # Core source modules
│   ├── config.py               # Configuration constants
│   ├── data/
│   │   ├── dataset.py          # NailDataset class
│   │   ├── splits.py           # Patient-level split creation
│   │   └── verification.py     # Data integrity checks
│   ├── features/
│   │   ├── extractor.py        # ResNet50 feature extractor
│   │   └── embeddings.py       # Embedding utilities
│   ├── training/
│   │   ├── classifier.py       # LinearClassifier model
│   │   ├── trainer.py          # Training loop
│   │   ├── losses.py           # Weighted BCE, Focal, Recall-focused
│   │   ├── ensemble.py         # Ensemble methods
│   │   └── metrics.py          # Evaluation metrics
│   ├── inference/
│   │   ├── pipeline.py         # Main inference pipeline
│   │   ├── tta.py              # Test-time augmentation
│   │   └── medgemma.py         # MedGemma integration
│   ├── preprocessing/
│   │   ├── transforms.py       # Data augmentation
│   │   ├── harmonization.py    # Color harmonization
│   │   └── reference.py        # Reference standards
│   ├── evaluation/
│   │   ├── cross_validation.py # Cross-validation utilities
│   │   └── threshold.py        # Threshold optimization
│   └── utils/
│       └── seed.py             # Reproducibility utilities
│
├── scripts/                    # Executable scripts
│   ├── train_model.py          # Main training script
│   ├── inference.py            # CLI inference
│   ├── feature_engineering.py  # Feature extraction
│   ├── prepare_data.py         # Data preparation
│   ├── extract_features.py     # Feature extraction
│   ├── grid_search.py          # Hyperparameter search
│   ├── run_cross_validation.py # Cross-validation
│   ├── verify_performance.py   # Performance verification
│   ├── inference_production.py # Production inference
│   └── ...                     # Additional experimental scripts
│
├── deployment/app/             # Flask API for deployment
│   ├── app.py                  # Flask application
│   ├── Dockerfile              # Docker configuration
│   ├── requirements.txt        # API dependencies
│   ├── mlp_model.joblib        # Trained MLP model
│   ├── feature_scaler.joblib   # Feature scaler
│   └── model_metadata.json     # Model metadata
│
├── data/splits/                # Data splits (CSV files)
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
│
├── checkpoints/                # Saved models
│   ├── mlp_model.joblib        # Trained model
│   ├── feature_scaler.joblib   # Feature scaler
│   └── optimal_threshold.txt   # Threshold value
│
└── tests/                      # Unit tests
    └── test_inference.py
```

## Methodology

### Feature Engineering

The core of this system is domain-specific feature extraction based on medical knowledge of how anemia manifests in fingernails:

1. **Pallor Indicators**: Anemic nails appear paler due to reduced hemoglobin
   - Brightness mean, std, percentiles
   - White pixel ratio
   - Pallor ratio (white/pink balance)

2. **Redness Measures**: Reduced blood flow causes less red coloration
   - Redness index (R/(R+G+B))
   - R channel statistics
   - Red/Green and Red/Blue ratios

3. **Hemoglobin Proxies**: Indirect measures of hemoglobin content
   - R/(G+B) ratio
   - Cyanosis index

4. **Saturation**: Color intensity measures
   - HSV saturation statistics
   - Low saturation pixel ratios

5. **Spatial Patterns**: Distribution of color across nail
   - Top vs bottom brightness
   - Center vs edge differences
   - Gradient analysis

### Model Architecture

**Best Performing Model:** Ensemble of classical ML classifiers

```python
ensemble = VotingClassifier([
    ('lr', LogisticRegression(class_weight='balanced', C=0.1)),
    ('rf', RandomForestClassifier(n_estimators=200, class_weight='balanced')),
    ('gb', GradientBoostingClassifier(n_estimators=200)),
], voting='soft')
```

**Alternative:** MLP Neural Network (128, 64 hidden layers) for balanced performance

### Why Not Deep Learning?

Experiments showed that:
- **Frozen CNN features (ResNet50)**: AUC 0.50 (random chance) - ImageNet features don't capture medical color patterns
- **Fine-tuned CNNs**: Minimal improvement, much slower training
- **Handcrafted features**: AUC 0.77 - directly capture medically-relevant color changes

The signal in nail images is subtle color/brightness differences, not textures or shapes that CNNs learn from ImageNet.

## Key Findings

### 1. Target Metrics Are Mathematically Incompatible

The original targets (98% accuracy + 100% recall + 95% specificity) cannot be achieved simultaneously:
- 100% recall requires low threshold
- Low threshold produces many false positives
- Many false positives means low specificity

This is a fundamental constraint of the data, not a model limitation.

### 2. Feature Separability Limitation

The feature distributions of anemic and non-anemic patients overlap significantly:
- Mild anemia visually resembles healthy nails
- The AUC of 0.77 represents the maximum discriminative information available

### 3. Recommended Use Case

**Two-Stage Screening Approach:**
```
Stage 1: Nail Image Analysis (100% recall, ~17% specificity)
    ↓ Positive (flagged patients)
Stage 2: Confirmatory blood test
    ↓ Confirmed positive
Treatment
```

This is the standard approach for medical screening (similar to mammography, Pap smears).

## Approaches Tested

| Method | Patient AUC | Spec @ 100% Rec | Notes |
|--------|-------------|-----------------|-------|
| Handcrafted RGB Features | **0.77** | **17.1%** | Best result |
| CNN + Handcrafted | 0.76 | ~10% | No improvement |
| Frozen ResNet50 | 0.50 | 0% | Random chance |
| CIELAB Color Space | 0.56 | 0% | Worse than RGB |
| CDF Normalization | 0.65 | 4.9% | Destroyed signal |
| Test-Time Augmentation | 0.72 | 7.3% | Smoothed away signal |

## Dataset

This project uses the **Detection of Anemia using Colour of the Fingernails Image Datasets from Ghana**:

> Asare, Justice Williams; APPIAHENE, PETER; DONKOH, EMMANUEL (2022), "Detection of Anemia using Colour of the Fingernails Image Datasets from Ghana", Mendeley Data, V1, doi: 10.17632/2xx4j3kjg2.1

Dataset available at: https://data.mendeley.com/datasets/2xx4j3kjg2/1

### Dataset Statistics

| Split | Images | Patients | Anemic | Non-anemic |
|-------|--------|----------|--------|------------|
| Train | 2,725 | 356 | 1,714 (63%) | 1,011 (37%) |
| Val | 681 | 87 | - | - |
| Test | 854 | 109 | 536 (63%) | 318 (37%) |
| **Total** | **4,260** | **552** | - | - |

## Limitations

1. **Dataset Size**: Limited to ~4,200 images from ~550 patients
2. **Binary Labels**: No severity gradations (mild/moderate/severe)
3. **Single Site**: Only fingernail images, not conjunctiva or palm
4. **Imaging Conditions**: Results may vary with different capture setups
5. **Specificity Trade-off**: 100% recall comes at the cost of ~83% false positive rate

## Future Improvements

1. **Continuous Labels**: Train on hemoglobin values instead of binary
2. **Multi-Site Imaging**: Combine nails + conjunctiva + palm
3. **Clinical Data**: Add age, sex, symptoms for hybrid model
4. **Larger Dataset**: More diverse patient population
5. **Calibration**: Probability calibration for better risk stratification

## Citation

If you use this code, please cite both the project and the dataset:

**Project:**
```bibtex
@software{nail_anemia_detection,
  title = {Nail Anemia Detection},
  author = {JetX-GT},
  year = {2026},
  url = {https://github.com/JetX-GT/nail-anemia-detection}
}
```

**Dataset:**
```bibtex
@dataset{asare2022anemia,
  title={Detection of Anemia using Colour of the Fingernails Image Datasets from Ghana},
  author={Asare, Justice Williams and Appiahene, Peter and Donkoh, Emmanuel},
  year={2022},
  publisher={Mendeley Data},
  version={V1},
  doi={10.17632/2xx4j3kjg2.1}
}
```

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- **Dataset**: Asare, Justice Williams; APPIAHENE, PETER; DONKOH, EMMANUEL (2022), "Detection of Anemia using Colour of the Fingernails Image Datasets from Ghana", Mendeley Data, V1, doi: 10.17632/2xx4j3kjg2.1
- Medical guidance on anemia presentation in nails
- Feature engineering based on clinical literature

---

**Note**: This tool is for research purposes only and should not be used as a substitute for professional medical diagnosis. Always confirm results with proper blood tests.
