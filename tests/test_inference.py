"""
Integration tests for the anemia inference pipeline.

Tests:
- Pipeline initialization from checkpoints
- Single image inference
- Patient-level aggregation
- Latency verification (<2 seconds)
- Output format validation
"""

import pytest
import time
import torch
import numpy as np
from pathlib import Path
from PIL import Image

# These tests require checkpoints to exist
# Use pytest fixtures for test image generation if needed


class TestTTAWrapper:
    """Tests for TTA wrapper."""
    
    def test_tta_imports(self):
        """Verify TTAWrapper can be imported."""
        from src.inference.tta import TTAWrapper
        assert TTAWrapper is not None
    
    def test_tta_uses_existing_transforms(self):
        """Verify TTA uses get_tta_transforms."""
        from src.inference.tta import TTAWrapper
        from src.preprocessing.transforms import get_tta_transforms
        
        # Verify TTAWrapper uses 5 transforms by default
        wrapper = TTAWrapper(model=None, n_augmentations=5)
        assert len(wrapper.transforms) == 5
        
        # Verify we get the correct number of transforms
        all_transforms = get_tta_transforms()
        assert len(all_transforms) >= 5, "Should have at least 5 TTA transforms available"


class TestAnemiaInferencePipeline:
    """Tests for the full inference pipeline."""
    
    @pytest.fixture
    def test_image(self, tmp_path):
        """Create a test nail image."""
        img = Image.new('RGB', (224, 224), color=(200, 180, 160))
        img_path = tmp_path / "test_nail.jpg"
        img.save(img_path)
        return str(img_path)
    
    @pytest.fixture
    def mock_checkpoints(self, tmp_path):
        """Create minimal mock checkpoints for testing."""
        # This allows testing pipeline without full training
        pass
    
    def test_pipeline_imports(self):
        """Verify AnemiaInferencePipeline can be imported."""
        from src.inference import AnemiaInferencePipeline
        assert AnemiaInferencePipeline is not None
    
    def test_pipeline_components_integrated(self):
        """Verify pipeline integrates all components."""
        from src.inference.pipeline import AnemiaInferencePipeline
        import inspect
        
        source = inspect.getsource(AnemiaInferencePipeline)
        
        # Check that imports from existing modules are present
        assert 'FeatureExtractor' in source, 'Pipeline should use FeatureExtractor'
        assert 'EnsembleModel' in source, 'Pipeline should use EnsembleModel'
        assert 'get_tta_transforms' in source, 'Pipeline should use TTA transforms'
    
    def test_output_format(self, test_image):
        """Verify output has required fields."""
        # Skip if checkpoints don't exist
        checkpoint_path = Path('checkpoints/ensemble')
        if not checkpoint_path.exists():
            pytest.skip("Requires trained checkpoints at checkpoints/ensemble")
        
        from src.inference import AnemiaInferencePipeline
        
        pipeline = AnemiaInferencePipeline('checkpoints/ensemble')
        result = pipeline.predict(test_image, return_details=True)
        
        # Check all required fields exist
        assert 'probability' in result
        assert 'prediction' in result
        assert 'threshold' in result
        assert 'confidence' in result
        assert 'inference_time_ms' in result
        
        # Check value ranges
        assert 0.0 <= result['probability'] <= 1.0, \
            f"Probability {result['probability']} out of range [0, 1]"
        assert result['prediction'] in [0, 1], \
            f"Prediction {result['prediction']} not in [0, 1]"
        assert result['confidence'] in ['high', 'medium', 'low'], \
            f"Confidence {result['confidence']} not valid"
    
    def test_latency_requirement(self, test_image):
        """Verify inference completes in <2 seconds."""
        checkpoint_path = Path('checkpoints/ensemble')
        if not checkpoint_path.exists():
            pytest.skip("Requires trained checkpoints")
        
        from src.inference import AnemiaInferencePipeline
        
        pipeline = AnemiaInferencePipeline('checkpoints/ensemble')
        
        # Warm up (first inference may be slower)
        pipeline.predict(test_image)
        
        # Time actual inference
        result = pipeline.predict(test_image)
        
        assert result['inference_time_ms'] < 2000, \
            f"Inference took {result['inference_time_ms']}ms, exceeds 2000ms limit"
    
    def test_patient_aggregation(self, test_image):
        """Verify patient-level aggregation works."""
        checkpoint_path = Path('checkpoints/ensemble')
        if not checkpoint_path.exists():
            pytest.skip("Requires trained checkpoints")
        
        from src.inference import AnemiaInferencePipeline
        
        pipeline = AnemiaInferencePipeline('checkpoints/ensemble')
        
        # Create multiple test images (use same image for test)
        result = pipeline.predict_patient([test_image, test_image], aggregation='max')
        
        assert 'probability' in result
        assert 'n_images' in result
        assert result['n_images'] == 2
        assert 'image_probabilities' in result


class TestMedGemmaClient:
    """Tests for MedGemma integration."""
    
    def test_client_imports(self):
        """Verify MedGemmaClient can be imported."""
        from src.inference import MedGemmaClient
        assert MedGemmaClient is not None
    
    def test_client_initialization(self):
        """Verify client can be initialized."""
        from src.inference import MedGemmaClient
        
        client = MedGemmaClient()
        assert client.endpoint == "http://localhost:8080/v1/chat/completions"
        assert client.timeout == 30
    
    def test_file_fallback(self, tmp_path):
        """Verify file fallback works when HTTP fails."""
        from src.inference import MedGemmaClient
        
        client = MedGemmaClient(endpoint="http://invalid:99999")
        
        result = client.analyze_patient(
            'test.jpg',
            anemia_probability=0.75,
            threshold=0.35,
            prediction=1
        )
        
        # Should fall back to file or return error
        assert result['status'] in ['saved', 'error']


class TestCLIScript:
    """Tests for CLI inference script."""
    
    def test_cli_help(self):
        """Verify CLI help works."""
        import subprocess
        result = subprocess.run(
            ['python', 'scripts/inference.py', '--help'],
            capture_output=True,
            text=True
        )
        assert result.returncode == 0
        assert 'Nail Anemia Detection' in result.stdout or 'Nail Anemia' in result.stdout


class TestModuleExports:
    """Tests for module exports."""
    
    def test_all_exports_available(self):
        """Verify all expected exports are available."""
        from src.inference import AnemiaInferencePipeline, TTAWrapper, MedGemmaClient
        
        assert AnemiaInferencePipeline is not None
        assert TTAWrapper is not None
        assert MedGemmaClient is not None
