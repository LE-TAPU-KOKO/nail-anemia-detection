# Nail Anemia Detection API - Deployment Package

## Files Included

```
app/
├── app.py                    # Flask API application
├── Dockerfile                # Container build file
├── requirements.txt         # Python dependencies
├── mlp_model.joblib         # Trained MLP model
├── feature_scaler.joblib    # Feature scaler
├── optimal_threshold.txt    # Threshold (0.10)
└── model_metadata.json      # Model metadata
```

## Quick Test (Local)

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run locally:
```bash
python app.py
```

3. Test the API:
```bash
# Health check
curl http://localhost:8080/health

# Predict (replace path to a nail image)
curl -X POST -F "image=@/path/to/nail_image.jpg" http://localhost:8080/predict
```

## Deploy to Cloud Run

### Option 1: Using gcloud CLI

```bash
# Set project
export PROJECT_ID="your-gcp-project-id"

# Build and deploy
gcloud builds submit --tag gcr.io/$PROJECT_ID/nail-anemia-api
gcloud run deploy nail-anemia-api \
  --image gcr.io/$PROJECT_ID/nail-anemia-api \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

### Option 2: Using Docker directly

```bash
# Build
docker build -t nail-anemia-api .

# Run locally
docker run -p 8080:8080 nail-anemia-api

# Push to GCR
docker tag nail-anemia-api gcr.io/$PROJECT_ID/nail-anemia-api
docker push gcr.io/$PROJECT_ID/nail-anemia-api
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Service info |
| `/health` | GET | Health check |
| `/predict` | POST | Image prediction |

## Request Format

**POST /predict**

```
Content-Type: multipart/form-data

Body:
  image: <image file> (JPEG, PNG supported)
```

Or JSON with base64:
```json
{
  "image_base64": "<base64 encoded image>"
}
```

## Response Format

```json
{
  "prediction": "anemia",
  "probability": 0.85,
  "threshold": 0.10,
  "recommendation": "POSITIVE - Please confirm with blood test"
}
```

## Model Performance

| Metric | Value |
|--------|-------|
| Accuracy | 73% |
| Recall (Sensitivity) | 90% |
| Specificity | 46% |
| F1 Score | 0.81 |
| AUC | 0.75 |

**Note:** This model is designed as a screening tool. Positive results should be confirmed with a blood test (hemoglobin/hematocrit).

## Cloud Run Configuration (Optional)

For production, you may want to add `cloudbuild.yaml`:
```yaml
steps:
  - name: 'gcr.io/cloud-builders/docker'
    args: ['build', '-t', 'gcr.io/$PROJECT_ID/nail-anemia-api', '.']
  - name: 'gcr.io/cloud-builders/docker'
    args: ['push', 'gcr.io/$PROJECT_ID/nail-anemia-api']
images:
  - 'gcr.io/$PROJECT_ID/nail-anemia-api'
```

## Troubleshooting

- **Memory issues**: Cloud Run has 2GB memory limit by default. The model uses ~100MB so should be fine.
- **Cold starts**: First request may take 2-3 seconds. Set min instances to 1 if needed.
- **Image size**: Keep images under 10MB for best performance.
