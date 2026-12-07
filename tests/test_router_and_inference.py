"""
Unit tests for ModelRouter and InferencePipeline.

Tests:
- ModelRouter input validation
- Invalid/corrupted image rejection
- Routing to correct specialist models
- End-to-end inference pipeline
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import tempfile
import os
import sys
sys.path.insert(0, "src")

from src.routing.router import ModelRouter, RoutingResult
from src.inference.pipeline import InferencePipeline, InferenceConfig, InferenceReport
from src.data.validation.image_validator import ImageValidator
from src.models.model_factory import quick_model
from src.models.base_model import BaseSpecialistModel
from src.inference.ood_detector import OODDetector, OODMethod
from src.explainability.gradcam import GradCAM


# ============== Fixtures ==============

@pytest.fixture
def device():
    """Get test device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def dummy_image():
    """Create dummy PIL image."""
    return Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))


@pytest.fixture
def dummy_image_path(dummy_image):
    """Save dummy image to temp file."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        dummy_image.save(tmp.name)
        yield tmp.name
    os.unlink(tmp.name)


@pytest.fixture
def mock_router(device):
    """Create a ModelRouter with mocked components for testing."""
    router = ModelRouter(device=device, mc_samples=1, verify_modality=False)
    # Mock the model loading to avoid checkpoint dependency
    router._load_model = lambda modality, checkpoint_path=None: quick_model(
        modality, pretrained=False, num_classes=router.MODALITY_CONFIGS[modality]["num_classes"], device=device
    )
    # Mock the modality verifier to avoid open_clip dependency
    router.modality_verifier = None
    return router


@pytest.fixture
def chest_model(device):
    """Create ChestXrayModel for testing."""
    return quick_model("chest", pretrained=False, num_classes=8, device=device)


@pytest.fixture
def skin_model(device):
    """Create SkinLesionModel for testing."""
    return quick_model("skin", pretrained=False, num_classes=7, device=device)


@pytest.fixture
def retina_model(device):
    """Create RetinaDRModel for testing."""
    return quick_model("retina", pretrained=False, num_classes=5, device=device)


# ============== ModelRouter Tests ==============

class TestModelRouter:
    """Tests for ModelRouter."""

    def test_router_initialization(self, device):
        """ModelRouter should initialize correctly."""
        router = ModelRouter(device=device)
        assert router.device == device
        assert router.mc_samples == 10
        assert router.enable_gradcam == True

    def test_router_supported_modalities(self, device):
        """Router should support all seven modalities."""
        router = ModelRouter(device=device)
        assert set(router.MODALITY_CONFIGS.keys()) == {"chest", "skin", "retina", "brain", "bone", "ultrasound", "pathology"}

    def test_router_invalid_modality(self, device, dummy_image_path):
        """Router should reject unsupported modalities."""
        router = ModelRouter(device=device, verify_modality=False)
        result = router.route(dummy_image_path, "invalid_modality")

        assert result.is_valid == False
        assert "Unsupported modality" in result.error_reason

    def test_router_input_validation_passes(self, mock_router, dummy_image_path):
        """Router should accept valid images."""
        result = mock_router.route(dummy_image_path, "chest")

        assert result.is_valid == True
        assert isinstance(result.predictions, dict)
        assert len(result.predictions) > 0

    def test_router_rejects_corrupted_image(self, device):
        """Router should reject corrupted/invalid images."""
        router = ModelRouter(device=device, verify_modality=False)

        # Create corrupted image file
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(b"not an image")
            tmp_path = tmp.name

        try:
            result = router.route(tmp_path, "chest")
            assert result.is_valid == False
            assert result.error_reason is not None
        finally:
            os.unlink(tmp_path)

    def test_router_rejects_unsupported_extension(self, device):
        """Router should reject unsupported file extensions."""
        router = ModelRouter(device=device, verify_modality=False)

        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp.write(b"not an image")
            tmp_path = tmp.name

        try:
            result = router.route(tmp_path, "chest")
            assert result.is_valid == False
            assert "Unsupported file extension" in result.error_reason
        finally:
            os.unlink(tmp_path)

    def test_router_rejects_tiny_image(self, device):
        """Router should reject images smaller than 64x64."""
        router = ModelRouter(device=device, verify_modality=False)

        # Create tiny image
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            img = Image.new("RGB", (10, 10), color="white")
            img.save(tmp.name)
            tmp_path = tmp.name

        try:
            result = router.route(tmp_path, "chest")
            assert result.is_valid == False
            assert "too small" in result.error_reason.lower()
        finally:
            os.unlink(tmp_path)

    def test_router_rejects_blank_image(self, device):
        """Router should reject blank/uniform images."""
        router = ModelRouter(device=device, verify_modality=False)

        # Create blank image
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            img = Image.new("RGB", (128, 128), color=(128, 128, 128))
            img.save(tmp.name)
            tmp_path = tmp.name

        try:
            result = router.route(tmp_path, "chest")
            assert result.is_valid == False
            assert "blank" in result.error_reason.lower()
        finally:
            os.unlink(tmp_path)

    def test_router_multilabel_output(self, mock_router, dummy_image_path):
        """Router should return correct format for multi-label (chest)."""
        result = mock_router.route(dummy_image_path, "chest")

        assert result.is_valid == True
        assert isinstance(result.predictions, dict)
        assert "Atelectasis" in result.predictions
        assert "top_predictions" in result.predictions

    def test_router_multiclass_output(self, mock_router, dummy_image_path):
        """Router should return correct format for multi-class (skin)."""
        result = mock_router.route(dummy_image_path, "skin")

        assert result.is_valid == True
        assert "predicted_class" in result.predictions
        assert "confidence" in result.predictions

    def test_router_ordinal_output(self, mock_router, dummy_image_path):
        """Router should return correct format for ordinal (retina)."""
        result = mock_router.route(dummy_image_path, "retina")

        assert result.is_valid == True
        assert "predicted_grade" in result.predictions
        assert "grade_name" in result.predictions
        assert "confidence" in result.predictions

    def test_router_mc_dropout_uncertainty(self, mock_router, dummy_image_path):
        """Router should compute MC Dropout uncertainty."""
        mock_router.mc_samples = 5
        result = mock_router.route(dummy_image_path, "chest")

        assert result.is_valid == True
        assert "uncertainty" in result.__dict__
        assert "epistemic_uncertainty" in result.uncertainty
        assert "aleatoric_uncertainty" in result.uncertainty

    def test_router_ood_detection(self, device, dummy_image_path):
        """Router should run OOD detection."""
        router = ModelRouter(device=device, mc_samples=2, ood_method="entropy")
        router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        result = router.route(dummy_image_path, "chest")

        assert result.is_valid == True
        assert result.ood_result is not None
        assert hasattr(result.ood_result, "is_ood")
        assert hasattr(result.ood_result, "score")

    def test_router_gradcam_generation(self, device, dummy_image_path):
        """Router should generate Grad-CAM heatmaps."""
        router = ModelRouter(device=device, mc_samples=1, enable_gradcam=True)
        router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        result = router.route(dummy_image_path, "chest")

        assert result.is_valid == True
        assert len(result.gradcam) > 0
        for gc in result.gradcam:
            assert "heatmap" in gc
            assert "target_class" in gc
            assert "target_class_name" in gc

    def test_router_gradcam_target_classes(self, device, dummy_image_path):
        """Router should respect target_classes for Grad-CAM."""
        router = ModelRouter(device=device, mc_samples=1, enable_gradcam=True)
        router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        result = router.route(dummy_image_path, "chest", target_classes=[0, 2])

        assert result.is_valid == True
        assert len(result.gradcam) == 2
        target_classes = [gc["target_class"] for gc in result.gradcam]
        assert 0 in target_classes
        assert 2 in target_classes

    def test_router_to_dict(self, device, dummy_image_path):
        """RoutingResult.to_dict() should return serializable dict."""
        router = ModelRouter(device=device, mc_samples=1)
        router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        result = router.route(dummy_image_path, "chest")
        result_dict = result.to_dict()

        assert isinstance(result_dict, dict)
        assert result_dict["modality"] == "chest"
        assert result_dict["is_valid"] == True
        assert "predictions" in result_dict
        assert "uncertainty" in result_dict

    def test_router_batch_route(self, device, dummy_image_path):
        """Router should handle batch routing."""
        router = ModelRouter(device=device, mc_samples=1)
        router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        results = router.batch_route([dummy_image_path, dummy_image_path], "chest")

        assert len(results) == 2
        assert all(r.is_valid for r in results)

    def test_router_model_info(self, device):
        """Router should provide model info."""
        router = ModelRouter(device=device)
        info = router.get_model_info("chest")

        assert info["modality"] == "chest"
        assert "config" in info
        assert "loaded" in info


# ============== InferencePipeline Tests ==============

class TestInferencePipeline:
    """Tests for InferencePipeline."""

    def test_pipeline_creation(self, device):
        """InferencePipeline should create with config."""
        config = InferenceConfig(modality="chest", mc_samples=1)
        pipeline = InferencePipeline(config)

        assert pipeline.config.modality == "chest"
        assert pipeline.config.mc_samples == 1
        assert pipeline.router is not None

    def test_pipeline_run(self, device, dummy_image_path):
        """InferencePipeline.run() should execute full pipeline."""
        config = InferenceConfig(modality="chest", mc_samples=1, enable_gradcam=True)
        pipeline = InferencePipeline(config)

        # Mock router
        pipeline.router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        report = pipeline.run(dummy_image_path, modality="chest")

        assert isinstance(report, InferenceReport)
        assert report.modality == "chest"
        assert report.predictions is not None
        assert report.confidence >= 0
        assert report.inference_time_ms > 0

    def test_pipeline_report_structure(self, device, dummy_image_path):
        """InferenceReport should have all required fields."""
        config = InferenceConfig(modality="chest", mc_samples=1)
        pipeline = InferencePipeline(config)

        pipeline.router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        report = pipeline.run(dummy_image_path, modality="chest")

        # Check required fields
        assert hasattr(report, "timestamp")
        assert hasattr(report, "modality")
        assert hasattr(report, "image_path")
        assert hasattr(report, "predictions")
        assert hasattr(report, "confidence")
        assert hasattr(report, "inference_time_ms")
        assert hasattr(report, "device")
        assert hasattr(report, "disclaimer")

    def test_pipeline_report_serialization(self, device, dummy_image_path):
        """InferenceReport should serialize to dict and JSON."""
        config = InferenceConfig(modality="chest", mc_samples=1)
        pipeline = InferencePipeline(config)

        pipeline.router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        report = pipeline.run(dummy_image_path, modality="chest")

        # Test dict conversion
        report_dict = report.to_dict()
        assert isinstance(report_dict, dict)
        assert "modality" in report_dict

        # Test JSON conversion
        report_json = report.to_json()
        assert isinstance(report_json, str)
        assert "chest" in report_json

    def test_pipeline_save_report(self, device, dummy_image_path):
        """InferenceReport should save to file."""
        config = InferenceConfig(modality="chest", mc_samples=1)
        pipeline = InferencePipeline(config)

        pipeline.router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        report = pipeline.run(dummy_image_path, modality="chest")

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            pipeline.save_report(report, tmp_path)
            assert os.path.exists(tmp_path)

            # Verify content
            import json
            with open(tmp_path) as f:
                data = json.load(f)
            assert data["modality"] == "chest"
        finally:
            os.unlink(tmp_path)

    def test_pipeline_batch_run(self, device, dummy_image_path):
        """Pipeline should support batch inference."""
        config = InferenceConfig(modality="chest", mc_samples=1)
        pipeline = InferencePipeline(config)

        pipeline.router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        reports = pipeline.run_batch([dummy_image_path, dummy_image_path], modality="chest")

        assert len(reports) == 2
        assert all(isinstance(r, InferenceReport) for r in reports)

    def test_pipeline_modality_override(self, device, dummy_image_path):
        """Pipeline should allow modality override at runtime."""
        config = InferenceConfig(modality="skin", mc_samples=1)
        pipeline = InferencePipeline(config)

        pipeline.router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False,
            num_classes=7 if modality == "skin" else (8 if modality == "chest" else 5),
            device=device
        )

        report = pipeline.run(dummy_image_path, modality="chest")

        assert report.modality == "chest"


# ============== InferenceConfig Tests ==============

class TestInferenceConfig:
    """Tests for InferenceConfig dataclass."""

    def test_default_config(self):
        """Default config should have sensible values."""
        config = InferenceConfig()
        assert config.modality == "chest"
        assert config.mc_samples == 10
        assert config.ood_method == "auto"
        assert config.enable_gradcam == True
        assert config.seed == 42

    def test_custom_config(self):
        """Custom config should override defaults."""
        config = InferenceConfig(
            modality="retina",
            mc_samples=20,
            ood_method="entropy",
            enable_gradcam=False
        )
        assert config.modality == "retina"
        assert config.mc_samples == 20
        assert config.ood_method == "entropy"
        assert config.enable_gradcam == False


# ============== Integration Tests ==============

class TestIntegration:
    """Integration tests combining router, pipeline, and models."""

    def test_chest_end_to_end(self, device, dummy_image_path):
        """Full chest X-Ray inference pipeline."""
        config = InferenceConfig(modality="chest", mc_samples=2, enable_gradcam=True)
        pipeline = InferencePipeline(config)

        pipeline.router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        report = pipeline.run(dummy_image_path, modality="chest")

        assert report.modality == "chest"
        assert "Atelectasis" in report.predictions
        assert report.gradcam_enabled == True
        assert len(report.gradcam_results) > 0

    def test_skin_end_to_end(self, device, dummy_image_path):
        """Full skin lesion inference pipeline."""
        config = InferenceConfig(modality="skin", mc_samples=2, enable_gradcam=True)
        pipeline = InferencePipeline(config)

        pipeline.router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=7, device=device
        )

        report = pipeline.run(dummy_image_path, modality="skin")

        assert report.modality == "skin"
        assert "mel" in report.predictions
        assert "predicted_class" in report.predictions

    def test_retina_end_to_end(self, device, dummy_image_path):
        """Full retinal inference pipeline."""
        config = InferenceConfig(modality="retina", mc_samples=2, enable_gradcam=True)
        pipeline = InferencePipeline(config)

        pipeline.router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=5, device=device
        )

        report = pipeline.run(dummy_image_path, modality="retina")

        assert report.modality == "retina"
        assert "No_DR" in report.predictions
        assert "predicted_grade" in report.predictions

    def test_router_pipeline_consistency(self, device, dummy_image_path):
        """Router and pipeline should produce consistent results."""
        router = ModelRouter(device=device, mc_samples=1, enable_gradcam=True)
        router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        pipeline = InferencePipeline(InferenceConfig(modality="chest", mc_samples=1))
        pipeline.router._load_model = lambda modality, checkpoint_path=None: quick_model(
            modality, pretrained=False, num_classes=8, device=device
        )

        router_result = router.route(dummy_image_path, "chest")
        pipeline_report = pipeline.run(dummy_image_path, modality="chest")

        # Both should have predictions
        assert router_result.is_valid == True
        assert pipeline_report.is_valid if hasattr(pipeline_report, 'is_valid') else True
        assert "Atelectasis" in router_result.predictions
        assert "Atelectasis" in pipeline_report.predictions


if __name__ == "__main__":
    pytest.main([__file__, "-v"])