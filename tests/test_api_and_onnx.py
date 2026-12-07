"""
Unit tests for API and ONNX export functionality.

Tests:
- FastAPI /health endpoint
- Invalid image upload rejection with proper error codes
- Mock ONNX export execution without crashing
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
import onnxruntime as ort
from PIL import Image
import tempfile
import io
import sys
import os
import json
from pathlib import Path
from fastapi.testclient import TestClient

sys.path.insert(0, "src")

from src.inference.onnx_exporter import ONNXExporter, validate_onnx_model
from src.api.main import app

# ============== Fixtures ==============

@pytest.fixture
def client():
    """FastAPI test client."""
    with TestClient(app) as client:
        yield client


@pytest.fixture
def device():
    """Get test device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def dummy_image():
    """Create dummy PIL image."""
    return Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))


@pytest.fixture
def dummy_image_bytes():
    """Create dummy image bytes."""
    img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer.getvalue()


# ============== API Tests ==============

class TestHealthEndpoint:
    """Tests for /health endpoint."""

    def test_health_endpoint_returns_200(self, client):
        """Health endpoint should return 200 OK."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "active_modalities" in data


class TestPredictionEndpoint:
    """Tests for prediction endpoint."""

    def test_invalid_modality_rejected(self, client, dummy_image_bytes):
        """Invalid modality should be rejected."""
        response = client.post(
            "/api/v1/predict/invalid_modality",
            files={"file": ("test.png", dummy_image_bytes, "image/png")},
        )
        assert response.status_code == 400
        assert "Invalid modality" in response.json()["detail"]


# ============== ONNX Exporter Tests ==============

class TestONNXExporter:
    """Tests for ONNX exporter."""

    def test_onnx_export(self):
        """ONNX export should work."""
        model = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(3, 7)
        )
        dummy_input = torch.randn(1, 3, 224, 224)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            ONNXExporter.export_model(model, tmp_path, dummy_input, quantize=False)

            assert os.path.exists(tmp_path)
            assert os.path.getsize(tmp_path) > 0
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def test_onnx_validation(self):
        """ONNX model validation should work."""
        model = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(3, 7)
        )
        dummy_input = torch.randn(1, 3, 224, 224)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            ONNXExporter.export_model(model, tmp_path, dummy_input, quantize=False)
            is_valid = validate_onnx_model(tmp_path)
            assert is_valid is True
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


class TestONNXRuntime:
    """Tests for ONNX Runtime inference."""

    def test_onnx_runtime_inference(self):
        """ONNX Runtime inference should work."""
        model = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(3, 7)
        )
        dummy_input = torch.randn(1, 3, 224, 224)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            ONNXExporter.export_model(model, tmp_path, dummy_input, quantize=False)

            # Run inference via ONNX Runtime
            ort_session = ort.InferenceSession(tmp_path)
            input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
            outputs = ort_session.run(None, {"input": input_data})

            assert len(outputs) == 1
            assert outputs[0].shape == (1, 7)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
