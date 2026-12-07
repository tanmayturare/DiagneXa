"""
Unit tests for the 4 extended clinical domains: Brain MRI, Bone X-Ray, Breast Ultrasound, and Histopathology.

Tests:
- Forward pass and output shapes for all specialist models
- MC Dropout uncertainty output shapes
- Model factory registration (create_model / quick_model)
- Data loader (dataset) instantiation, label parsing, and validation
- Modality verification prompts and router config coverage
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import tempfile
import os
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, "src")

from src.models.brain_model import BrainMRIModel, create_brain_model
from src.models.bone_model import BoneXRayModel, create_bone_model
from src.models.ultrasound_model import BreastUltrasoundModel, create_ultrasound_model
from src.models.pathology_model import PathologyModel, create_pathology_model
from src.models.model_factory import create_model, quick_model, count_parameters
from src.data.loaders.brain_dataset import BrainMRIDataset
from src.data.loaders.bone_dataset import BoneXRayDataset
from src.data.loaders.ultrasound_dataset import BreastUltrasoundDataset
from src.data.loaders.pathology_dataset import PathologyDataset
from src.data.preprocessing.transforms import get_brain_transforms, get_bone_transforms, get_ultrasound_transforms, get_pathology_transforms, get_modality_transforms
from src.routing.modality_verifier import DEFAULT_PROMPTS
from src.routing.router import ModelRouter


# ============== Fixtures ==============

@pytest.fixture
def device():
    """Get test device (CPU-only compatible)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def dummy_input():
    """Create dummy input tensor (B=2, C=3, H=224, W=224)."""
    return torch.randn(2, 3, 224, 224)


@pytest.fixture
def temp_image_dir():
    """Create a temporary directory with dummy grayscale MRI/X-ray style images."""
    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(8):
            arr = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
            Image.fromarray(arr, "RGB").save(os.path.join(tmpdir, f"img_{i:03d}.png"))
        yield tmpdir


@pytest.fixture
def brain_dataframe(temp_image_dir):
    """Create mock brain MRI dataframe (multi-class)."""
    n = 8
    classes = ["Normal", "Tumor", "Stroke"]
    data = {
        "image_path": [f"img_{i:03d}.png" for i in range(n)],
        "patient_id": [f"P{i // 2:03d}" for i in range(n)],
        "dx": np.random.choice(classes, n)
    }
    return pd.DataFrame(data)


@pytest.fixture
def bone_dataframe(temp_image_dir):
    """Create mock bone X-ray dataframe (binary)."""
    n = 8
    classes = ["Normal", "Abnormal"]
    data = {
        "image_path": [f"img_{i:03d}.png" for i in range(n)],
        "patient_id": [f"P{i // 2:03d}" for i in range(n)],
        "dx": np.random.choice(classes, n)
    }
    return pd.DataFrame(data)


@pytest.fixture
def ultrasound_dataframe(temp_image_dir):
    """Create mock breast ultrasound dataframe (multi-class)."""
    n = 8
    classes = ["Normal", "Benign", "Malignant"]
    data = {
        "image_path": [f"img_{i:03d}.png" for i in range(n)],
        "patient_id": [f"P{i // 2:03d}" for i in range(n)],
        "dx": np.random.choice(classes, n)
    }
    return pd.DataFrame(data)


@pytest.fixture
def pathology_dataframe(temp_image_dir):
    """Create mock histopathology dataframe (binary)."""
    n = 8
    classes = ["Normal", "Cancer"]
    data = {
        "image_path": [f"img_{i:03d}.png" for i in range(n)],
        "patient_id": [f"P{i // 2:03d}" for i in range(n)],
        "dx": np.random.choice(classes, n)
    }
    return pd.DataFrame(data)


# ============== Brain Model Tests ==============

class TestBrainModel:
    """Tests for BrainMRIModel."""

    def test_brain_model_instantiation(self, device):
        model = BrainMRIModel(num_classes=3, pretrained=False).to(device)
        assert isinstance(model, BrainMRIModel)
        assert model.get_num_classes() == 3

    def test_brain_model_forward_shape(self, device, dummy_input):
        model = BrainMRIModel(num_classes=3, pretrained=False).to(device)
        model.eval()

        with torch.no_grad():
            output = model(dummy_input.to(device))

        assert output.shape == (2, 3)
        assert output.min() >= 0 and output.max() <= 1
        # Softmax probabilities sum to 1
        assert torch.allclose(output.sum(dim=1), torch.ones(2), atol=1e-4)

    def test_brain_model_binary_sigmoid(self, device, dummy_input):
        """Binary classification (num_classes=1) should use sigmoid."""
        model = BrainMRIModel(num_classes=1, pretrained=False).to(device)
        model.eval()

        with torch.no_grad():
            output = model(dummy_input.to(device))

        assert output.shape == (2, 1)
        assert output.min() >= 0 and output.max() <= 1

    def test_brain_model_freeze_backbone(self, device):
        model = BrainMRIModel(num_classes=3, pretrained=False, freeze_backbone=True).to(device)
        for param in model.backbone.parameters():
            assert not param.requires_grad
        head_trainable = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
        assert head_trainable > 0

    def test_brain_model_predict_with_uncertainty(self, device, dummy_input):
        model = BrainMRIModel(num_classes=3, pretrained=False, dropout_rate=0.5).to(device)
        result = model.predict_with_uncertainty(dummy_input.to(device), n_samples=5)

        assert result["mean_probs"].shape == (2, 3)
        assert result["epistemic_uncertainty"].shape == (2,)
        assert (result["mean_probs"] >= 0).all() and (result["mean_probs"] <= 1).all()

    def test_brain_model_get_target_layer(self, device):
        model = BrainMRIModel(num_classes=3, pretrained=False).to(device)
        target = model.get_target_layer()
        assert isinstance(target, nn.Module)


# ============== Bone Model Tests ==============

class TestBoneModel:
    """Tests for BoneXRayModel."""

    def test_bone_model_instantiation(self, device):
        model = BoneXRayModel(num_classes=2, pretrained=False).to(device)
        assert isinstance(model, BoneXRayModel)
        assert model.get_num_classes() == 2

    def test_bone_model_forward_shape(self, device, dummy_input):
        model = BoneXRayModel(num_classes=2, pretrained=False).to(device)
        model.eval()

        with torch.no_grad():
            output = model(dummy_input.to(device))

        assert output.shape == (2, 2)
        assert output.min() >= 0 and output.max() <= 1
        assert torch.allclose(output.sum(dim=1), torch.ones(2), atol=1e-4)

    def test_bone_model_multi_class(self, device, dummy_input):
        """Multi-class bone abnormalities (e.g. fracture subtypes)."""
        model = BoneXRayModel(num_classes=4, pretrained=False).to(device)
        model.eval()

        with torch.no_grad():
            output = model(dummy_input.to(device))

        assert output.shape == (2, 4)

    def test_bone_model_freeze_backbone(self, device):
        model = BoneXRayModel(num_classes=2, pretrained=False, freeze_backbone=True).to(device)
        for param in model.backbone.parameters():
            assert not param.requires_grad

    def test_bone_model_predict_with_uncertainty(self, device, dummy_input):
        model = BoneXRayModel(num_classes=2, pretrained=False, dropout_rate=0.5).to(device)
        result = model.predict_with_uncertainty(dummy_input.to(device), n_samples=5)

        assert result["mean_probs"].shape == (2, 2)
        assert (result["confidence_score"] >= 0).all() and (result["confidence_score"] <= 1).all()

    def test_bone_model_get_target_layer(self, device):
        model = BoneXRayModel(num_classes=2, pretrained=False).to(device)
        target = model.get_target_layer()
        assert isinstance(target, nn.Module)


# ============== Ultrasound Model Tests ==============

class TestUltrasoundModel:
    """Tests for BreastUltrasoundModel."""

    def test_ultrasound_model_instantiation(self, device):
        model = BreastUltrasoundModel(num_classes=3, pretrained=False).to(device)
        assert isinstance(model, BreastUltrasoundModel)
        assert model.get_num_classes() == 3

    def test_ultrasound_model_forward_shape(self, device, dummy_input):
        model = BreastUltrasoundModel(num_classes=3, pretrained=False).to(device)
        model.eval()

        with torch.no_grad():
            output = model(dummy_input.to(device))

        assert output.shape == (2, 3)
        assert output.min() >= 0 and output.max() <= 1
        assert torch.allclose(output.sum(dim=1), torch.ones(2), atol=1e-4)

    def test_ultrasound_model_binary_sigmoid(self, device, dummy_input):
        """Binary classification (num_classes=1) should use sigmoid."""
        model = BreastUltrasoundModel(num_classes=1, pretrained=False).to(device)
        model.eval()

        with torch.no_grad():
            output = model(dummy_input.to(device))

        assert output.shape == (2, 1)
        assert output.min() >= 0 and output.max() <= 1

    def test_ultrasound_model_freeze_backbone(self, device):
        model = BreastUltrasoundModel(num_classes=3, pretrained=False, freeze_backbone=True).to(device)
        for param in model.backbone.parameters():
            assert not param.requires_grad
        head_trainable = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
        assert head_trainable > 0

    def test_ultrasound_model_predict_with_uncertainty(self, device, dummy_input):
        model = BreastUltrasoundModel(num_classes=3, pretrained=False, dropout_rate=0.5).to(device)
        result = model.predict_with_uncertainty(dummy_input.to(device), n_samples=5)

        assert result["mean_probs"].shape == (2, 3)
        assert result["epistemic_uncertainty"].shape == (2,)
        assert (result["mean_probs"] >= 0).all() and (result["mean_probs"] <= 1).all()

    def test_ultrasound_model_get_target_layer(self, device):
        model = BreastUltrasoundModel(num_classes=3, pretrained=False).to(device)
        target = model.get_target_layer()
        assert isinstance(target, nn.Module)


# ============== Pathology Model Tests ==============

class TestPathologyModel:
    """Tests for PathologyModel."""

    def test_pathology_model_instantiation(self, device):
        model = PathologyModel(num_classes=2, pretrained=False).to(device)
        assert isinstance(model, PathologyModel)
        assert model.get_num_classes() == 2

    def test_pathology_model_forward_shape(self, device, dummy_input):
        model = PathologyModel(num_classes=2, pretrained=False).to(device)
        model.eval()

        with torch.no_grad():
            output = model(dummy_input.to(device))

        assert output.shape == (2, 2)
        assert output.min() >= 0 and output.max() <= 1
        assert torch.allclose(output.sum(dim=1), torch.ones(2), atol=1e-4)

    def test_pathology_model_multi_class(self, device, dummy_input):
        """Multi-class cancer subtypes."""
        model = PathologyModel(num_classes=4, pretrained=False).to(device)
        model.eval()

        with torch.no_grad():
            output = model(dummy_input.to(device))

        assert output.shape == (2, 4)

    def test_pathology_model_freeze_backbone(self, device):
        model = PathologyModel(num_classes=2, pretrained=False, freeze_backbone=True).to(device)
        for param in model.backbone.parameters():
            assert not param.requires_grad

    def test_pathology_model_predict_with_uncertainty(self, device, dummy_input):
        model = PathologyModel(num_classes=2, pretrained=False, dropout_rate=0.5).to(device)
        result = model.predict_with_uncertainty(dummy_input.to(device), n_samples=5)

        assert result["mean_probs"].shape == (2, 2)
        assert (result["confidence_score"] >= 0).all() and (result["confidence_score"] <= 1).all()

    def test_pathology_model_get_target_layer(self, device):
        model = PathologyModel(num_classes=2, pretrained=False).to(device)
        target = model.get_target_layer()
        assert isinstance(target, nn.Module)


# ============== Model Factory Tests ==============

class TestExtendedModelFactory:
    """Tests for factory registration of brain, bone, ultrasound, pathology models."""

    def test_create_brain_model(self, device):
        model = create_model("brain", {"pretrained": False, "num_classes": 3}, device)
        assert isinstance(model, BrainMRIModel)

    def test_create_bone_model(self, device):
        model = create_model("bone", {"pretrained": False, "num_classes": 2}, device)
        assert isinstance(model, BoneXRayModel)

    def test_create_ultrasound_model(self, device):
        model = create_model("ultrasound", {"pretrained": False, "num_classes": 3}, device)
        assert isinstance(model, BreastUltrasoundModel)

    def test_create_pathology_model(self, device):
        model = create_model("pathology", {"pretrained": False, "num_classes": 2}, device)
        assert isinstance(model, PathologyModel)

    def test_quick_model_brain(self, device):
        model = quick_model("brain", pretrained=False, device=device)
        assert isinstance(model, BrainMRIModel)

    def test_quick_model_bone(self, device):
        model = quick_model("bone", pretrained=False, device=device)
        assert isinstance(model, BoneXRayModel)

    def test_quick_model_ultrasound(self, device):
        model = quick_model("ultrasound", pretrained=False, device=device)
        assert isinstance(model, BreastUltrasoundModel)

    def test_quick_model_pathology(self, device):
        model = quick_model("pathology", pretrained=False, device=device)
        assert isinstance(model, PathologyModel)

    def test_factory_funcs(self):
        assert create_brain_model({"pretrained": False}).get_num_classes() == 3
        assert create_bone_model({"pretrained": False}).get_num_classes() == 2
        assert create_ultrasound_model({"pretrained": False}).get_num_classes() == 3
        assert create_pathology_model({"pretrained": False}).get_num_classes() == 2

    def test_count_parameters_brain(self, device):
        model = quick_model("brain", pretrained=False, device=device)
        params = count_parameters(model)
        assert params["total"] == params["trainable"] + params["non_trainable"]


# ============== Transform Tests ==============

class TestExtendedTransforms:
    """Tests for brain, bone, ultrasound, pathology transforms."""

    def test_brain_transforms_train_shape(self):
        transform = get_brain_transforms(train=True, image_size=(224, 224))
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        tensor = transform(image=image)["image"]
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)

    def test_bone_transforms_val_shape(self):
        transform = get_bone_transforms(train=False, image_size=(224, 224))
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        tensor = transform(image=image)["image"]
        assert tensor.shape == (3, 224, 224)

    def test_ultrasound_transforms_train_shape(self):
        transform = get_ultrasound_transforms(train=True, image_size=(224, 224))
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        tensor = transform(image=image)["image"]
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)

    def test_pathology_transforms_val_shape(self):
        transform = get_pathology_transforms(train=False, image_size=(224, 224))
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        tensor = transform(image=image)["image"]
        assert tensor.shape == (3, 224, 224)

    def test_modality_factory_all(self):
        import albumentations as A
        for modality in ["brain", "bone", "ultrasound", "pathology"]:
            assert isinstance(get_modality_transforms(modality), A.Compose)
        # Verify factory dispatch works for training and validation
        get_modality_transforms("brain", train=True)
        get_modality_transforms("bone", train=False)
        get_modality_transforms("ultrasound", train=True)
        get_modality_transforms("pathology", train=False)


# ============== Data Loader Tests ==============

class TestBrainDataset:
    """Tests for BrainMRIDataset."""

    def test_brain_dataset_instantiation(self, brain_dataframe, temp_image_dir):
        dataset = BrainMRIDataset(brain_dataframe, temp_image_dir, train=False)
        assert len(dataset) == 8
        assert dataset.get_num_classes() == 3
        assert dataset.get_class_names() == ["Normal", "Tumor", "Stroke"]

    def test_brain_dataset_getitem_shape(self, brain_dataframe, temp_image_dir):
        dataset = BrainMRIDataset(brain_dataframe, temp_image_dir, train=False)
        sample = dataset[0]

        assert sample["image"].shape == (3, 224, 224)
        assert sample["image"].dtype == torch.float32
        assert isinstance(sample["labels"], torch.Tensor)
        assert sample["labels"].item() in range(3)
        assert "patient_id" in sample
        assert "image_path" in sample

    def test_brain_dataset_class_distribution(self, brain_dataframe, temp_image_dir):
        dataset = BrainMRIDataset(brain_dataframe, temp_image_dir, train=False)
        dist = dataset.get_class_distribution()
        assert sum(dist.values()) == 8
        assert set(dist.keys()) == {"Normal", "Tumor", "Stroke"}

    def test_brain_dataset_class_weights(self, brain_dataframe, temp_image_dir):
        dataset = BrainMRIDataset(brain_dataframe, temp_image_dir, train=False)
        weights = dataset.get_class_weights(method="balanced")
        assert weights.shape == (3,)
        assert (weights >= 0).all()


class TestBoneDataset:
    """Tests for BoneXRayDataset."""

    def test_bone_dataset_instantiation(self, bone_dataframe, temp_image_dir):
        dataset = BoneXRayDataset(bone_dataframe, temp_image_dir, train=False)
        assert len(dataset) == 8
        assert dataset.get_num_classes() == 2
        assert dataset.get_class_names() == ["Normal", "Abnormal"]

    def test_bone_dataset_getitem_shape(self, bone_dataframe, temp_image_dir):
        dataset = BoneXRayDataset(bone_dataframe, temp_image_dir, train=False)
        sample = dataset[0]

        assert sample["image"].shape == (3, 224, 224)
        assert sample["labels"].item() in range(2)
        assert "patient_id" in sample

    def test_bone_dataset_class_weights(self, bone_dataframe, temp_image_dir):
        dataset = BoneXRayDataset(bone_dataframe, temp_image_dir, train=False)
        weights = dataset.get_class_weights(method="sqrt")
        assert weights.shape == (2,)
        assert (weights >= 0).all()


class TestUltrasoundDataset:
    """Tests for BreastUltrasoundDataset."""

    def test_ultrasound_dataset_instantiation(self, ultrasound_dataframe, temp_image_dir):
        dataset = BreastUltrasoundDataset(ultrasound_dataframe, temp_image_dir, train=False)
        assert len(dataset) == 8
        assert dataset.get_num_classes() == 3
        assert dataset.get_class_names() == ["Normal", "Benign", "Malignant"]

    def test_ultrasound_dataset_getitem_shape(self, ultrasound_dataframe, temp_image_dir):
        dataset = BreastUltrasoundDataset(ultrasound_dataframe, temp_image_dir, train=False)
        sample = dataset[0]

        assert sample["image"].shape == (3, 224, 224)
        assert sample["labels"].item() in range(3)
        assert "patient_id" in sample

    def test_ultrasound_dataset_class_weights(self, ultrasound_dataframe, temp_image_dir):
        dataset = BreastUltrasoundDataset(ultrasound_dataframe, temp_image_dir, train=False)
        weights = dataset.get_class_weights(method="balanced")
        assert weights.shape == (3,)
        assert (weights >= 0).all()


class TestPathologyDataset:
    """Tests for PathologyDataset."""

    def test_pathology_dataset_instantiation(self, pathology_dataframe, temp_image_dir):
        dataset = PathologyDataset(pathology_dataframe, temp_image_dir, train=False)
        assert len(dataset) == 8
        assert dataset.get_num_classes() == 2
        assert dataset.get_class_names() == ["Normal", "Cancer"]

    def test_pathology_dataset_getitem_shape(self, pathology_dataframe, temp_image_dir):
        dataset = PathologyDataset(pathology_dataframe, temp_image_dir, train=False)
        sample = dataset[0]

        assert sample["image"].shape == (3, 224, 224)
        assert sample["labels"].item() in range(2)
        assert "patient_id" in sample

    def test_pathology_dataset_class_weights(self, pathology_dataframe, temp_image_dir):
        dataset = PathologyDataset(pathology_dataframe, temp_image_dir, train=False)
        weights = dataset.get_class_weights(method="sqrt")
        assert weights.shape == (2,)
        assert (weights >= 0).all()


# ============== Modality Verification & Router Tests ==============

class TestExtendedModalityVerification:
    """Tests for brain/bone/ultrasound/pathology modality verification integration."""

    def test_default_prompts_include_all_four(self):
        assert "brain" in DEFAULT_PROMPTS
        assert "bone" in DEFAULT_PROMPTS
        assert "ultrasound" in DEFAULT_PROMPTS
        assert "pathology" in DEFAULT_PROMPTS
        assert "MRI" in DEFAULT_PROMPTS["brain"]

    def test_router_config_includes_all_four(self):
        for modality in ["brain", "bone", "ultrasound", "pathology"]:
            assert modality in ModelRouter.MODALITY_CONFIGS

        brain_cfg = ModelRouter.MODALITY_CONFIGS["brain"]
        assert brain_cfg["architecture"] == "efficientnet_b2"
        assert brain_cfg["num_classes"] == 3

        bone_cfg = ModelRouter.MODALITY_CONFIGS["bone"]
        assert bone_cfg["architecture"] == "densenet169"
        assert bone_cfg["num_classes"] == 2

        ultrasound_cfg = ModelRouter.MODALITY_CONFIGS["ultrasound"]
        assert ultrasound_cfg["architecture"] == "efficientnet_b2"
        assert ultrasound_cfg["num_classes"] == 3

        pathology_cfg = ModelRouter.MODALITY_CONFIGS["pathology"]
        assert pathology_cfg["architecture"] == "densenet121"
        assert pathology_cfg["num_classes"] == 2

    def test_router_config_architectures(self):
        # Brain uses EfficientNet-B2; bone uses DenseNet-169; ultrasound uses EfficientNet-B2; pathology uses DenseNet-121
        assert ModelRouter.MODALITY_CONFIGS["brain"]["architecture"] == "efficientnet_b2"
        assert ModelRouter.MODALITY_CONFIGS["bone"]["architecture"] == "densenet169"
        assert ModelRouter.MODALITY_CONFIGS["ultrasound"]["architecture"] == "efficientnet_b2"
        assert ModelRouter.MODALITY_CONFIGS["pathology"]["architecture"] == "densenet121"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
