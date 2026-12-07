"""
Unit tests for Diagnexa specialist models.

Tests:
- Forward pass output shapes for Chest, Skin, Retina
- freeze_backbone() reduces trainable parameters
- predict_with_uncertainty() returns valid metrics
- Loss functions on dummy tensors
"""

import pytest
import torch
import torch.nn as nn
import numpy as np

# Import our modules
import sys
sys.path.insert(0, "src")

from src.models.chest_model import ChestXrayModel
from src.models.skin_model import SkinLesionModel
from src.models.retina_model import RetinaDRModel
from src.models.losses import (
    MultiLabelBCELoss,
    FocalLoss,
    CoralOrdinalLoss,
    OrdinalCrossEntropyLoss,
    coral_predict,
    coral_probabilities,
    get_loss_function
)
from src.models.model_factory import create_model, quick_model, count_parameters


# ============== Fixtures ==============

@pytest.fixture
def device():
    """Get test device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def dummy_input():
    """Create dummy input tensor (B=2, C=3, H=224, W=224)."""
    return torch.randn(2, 3, 224, 224)


@pytest.fixture
def dummy_input_retina():
    """Create dummy input tensor for retina (B=2, C=3, H=256, W=256)."""
    return torch.randn(2, 3, 256, 256)


# ============== Chest Model Tests ==============

class TestChestModel:
    """Tests for ChestXrayModel."""

    def test_chest_model_instantiation(self, device):
        """ChestXrayModel should instantiate correctly."""
        model = ChestXrayModel(num_classes=8, pretrained=False).to(device)
        assert isinstance(model, ChestXrayModel)
        assert model.get_num_classes() == 8

    def test_chest_model_forward_shape(self, device, dummy_input):
        """ChestXrayModel forward pass should return [B, 8] probabilities."""
        model = ChestXrayModel(num_classes=8, pretrained=False).to(device)
        model.eval()

        with torch.no_grad():
            output = model(dummy_input.to(device))

        assert output.shape == (2, 8)
        assert output.min() >= 0 and output.max() <= 1  # Sigmoid output

    def test_chest_model_freeze_backbone(self, device):
        """freeze_backbone() should reduce trainable parameters."""
        model = ChestXrayModel(num_classes=8, pretrained=False, freeze_backbone=True).to(device)

        # Check backbone is frozen
        for param in model.backbone.parameters():
            assert not param.requires_grad

        # Head should still be trainable
        head_trainable = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
        assert head_trainable > 0

    def test_chest_model_unfreeze_backbone(self, device):
        """unfreeze_backbone() should make all parameters trainable."""
        model = ChestXrayModel(num_classes=8, pretrained=False, freeze_backbone=True).to(device)
        model.unfreeze_backbone()

        for param in model.parameters():
            assert param.requires_grad

    def test_chest_model_predict_with_uncertainty(self, device, dummy_input):
        """predict_with_uncertainty() should return valid metrics."""
        model = ChestXrayModel(num_classes=8, pretrained=False, dropout_rate=0.5).to(device)

        result = model.predict_with_uncertainty(dummy_input.to(device), n_samples=5)

        # Check all required keys
        assert "mean_probs" in result
        assert "epistemic_uncertainty" in result
        assert "aleatoric_uncertainty" in result
        assert "confidence_score" in result

        # Check shapes
        assert result["mean_probs"].shape == (2, 8)
        assert result["epistemic_uncertainty"].shape == (2,)
        assert result["aleatoric_uncertainty"].shape == (2,)
        assert result["confidence_score"].shape == (2,)

        # Check ranges
        assert (result["mean_probs"] >= 0).all() and (result["mean_probs"] <= 1).all()
        assert (result["epistemic_uncertainty"] >= 0).all() and (result["epistemic_uncertainty"] <= 1).all()
        assert (result["confidence_score"] >= 0).all() and (result["confidence_score"] <= 1).all()

    def test_chest_model_get_target_layer(self, device):
        """get_target_layer() should return a valid layer."""
        model = ChestXrayModel(num_classes=8, pretrained=False).to(device)
        target_layer = model.get_target_layer()

        assert isinstance(target_layer, nn.Module)


# ============== Skin Model Tests ==============

class TestSkinModel:
    """Tests for SkinLesionModel."""

    def test_skin_model_instantiation(self, device):
        """SkinLesionModel should instantiate correctly."""
        model = SkinLesionModel(num_classes=7, pretrained=False).to(device)
        assert isinstance(model, SkinLesionModel)
        assert model.get_num_classes() == 7

    def test_skin_model_forward_shape(self, device, dummy_input):
        """SkinLesionModel forward pass should return [B, 7] probabilities."""
        model = SkinLesionModel(num_classes=7, pretrained=False).to(device)
        model.eval()

        with torch.no_grad():
            output = model(dummy_input.to(device))

        assert output.shape == (2, 7)
        assert output.min() >= 0 and output.max() <= 1  # Softmax output
        assert torch.allclose(output.sum(dim=1), torch.ones(2), atol=1e-5)  # Sum to 1

    def test_skin_model_freeze_backbone(self, device):
        """freeze_backbone() should freeze EfficientNet parameters."""
        model = SkinLesionModel(num_classes=7, pretrained=False, freeze_backbone=True).to(device)

        for param in model.backbone.parameters():
            assert not param.requires_grad

    def test_skin_model_predict_with_uncertainty(self, device, dummy_input):
        """predict_with_uncertainty() should return valid metrics."""
        model = SkinLesionModel(num_classes=7, pretrained=False, dropout_rate=0.5).to(device)

        result = model.predict_with_uncertainty(dummy_input.to(device), n_samples=5)

        assert result["mean_probs"].shape == (2, 7)
        assert result["epistemic_uncertainty"].shape == (2,)
        assert (result["mean_probs"] >= 0).all() and (result["mean_probs"] <= 1).all()


# ============== Retina Model Tests ==============

class TestRetinaModel:
    """Tests for RetinaDRModel."""

    def test_retina_model_standard_instantiation(self, device):
        """RetinaDRModel standard mode should instantiate correctly."""
        model = RetinaDRModel(num_classes=5, pretrained=False, use_ordinal=False).to(device)
        assert isinstance(model, RetinaDRModel)
        assert model.get_num_classes() == 5
        assert not model.is_ordinal_mode()

    def test_retina_model_ordinal_instantiation(self, device):
        """RetinaDRModel ordinal mode should instantiate correctly."""
        model = RetinaDRModel(num_classes=5, pretrained=False, use_ordinal=True).to(device)
        assert model.is_ordinal_mode()
        # Head should output 4 (num_classes - 1)
        assert model.head[-1].out_features == 4

    def test_retina_model_standard_forward_shape(self, device, dummy_input_retina):
        """Standard RetinaDRModel should return [B, 5] probabilities."""
        model = RetinaDRModel(num_classes=5, pretrained=False, use_ordinal=False).to(device)
        model.eval()

        with torch.no_grad():
            output = model(dummy_input_retina.to(device))

        assert output.shape == (2, 5)
        assert output.min() >= 0 and output.max() <= 1
        assert torch.allclose(output.sum(dim=1), torch.ones(2), atol=1e-5)

    def test_retina_model_ordinal_forward_shape(self, device, dummy_input_retina):
        """Ordinal RetinaDRModel should return [B, 4] cumulative probabilities."""
        model = RetinaDRModel(num_classes=5, pretrained=False, use_ordinal=True).to(device)
        model.eval()

        with torch.no_grad():
            output = model(dummy_input_retina.to(device))

        assert output.shape == (2, 4)  # K-1 cumulative logits
        assert output.min() >= 0 and output.max() <= 1  # Sigmoid output

    def test_retina_model_coral_probabilities(self, device, dummy_input_retina):
        """coral_probabilities() should convert logits to class probs."""
        model = RetinaDRModel(num_classes=5, pretrained=False, use_ordinal=True).to(device)
        model.eval()

        with torch.no_grad():
            features = model.backbone(dummy_input_retina.to(device))
            logits = model.head(features)
            # Use apply_sigmoid=True (default) to convert logits
            class_probs = model.get_coral_probabilities(logits, apply_sigmoid=True)

        assert class_probs.shape == (2, 5)
        assert (class_probs >= 0).all() and (class_probs <= 1).all()
        assert torch.allclose(class_probs.sum(dim=1), torch.ones(2), atol=1e-4)

    def test_retina_model_predict_ordinal(self, device, dummy_input_retina):
        """predict_ordinal() should return dict with predictions."""
        model = RetinaDRModel(num_classes=5, pretrained=False, use_ordinal=True).to(device)

        result = model.predict_ordinal(dummy_input_retina.to(device))

        assert "cumulative_probs" in result
        assert "class_probs" in result
        assert "predicted_class" in result
        assert result["cumulative_probs"].shape == (2, 4)
        assert result["class_probs"].shape == (2, 5)
        assert result["predicted_class"].shape == (2,)
        assert (result["predicted_class"] >= 0).all() and (result["predicted_class"] <= 4).all()


# ============== Loss Function Tests ==============

class TestLossFunctions:
    """Tests for task-specific loss functions."""

    def test_multilabel_bce_loss(self, device):
        """MultiLabelBCELoss should compute loss correctly."""
        loss_fn = MultiLabelBCELoss(pos_weights=torch.ones(8)).to(device)

        logits = torch.randn(4, 8).to(device)
        targets = torch.randint(0, 2, (4, 8)).float().to(device)

        loss = loss_fn(logits, targets)
        assert loss.item() >= 0
        assert loss.ndim == 0  # Scalar

    def test_multilabel_bce_loss_with_weights(self, device):
        """MultiLabelBCELoss should handle class weights."""
        pos_weights = torch.tensor([1.0, 2.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]).to(device)
        loss_fn = MultiLabelBCELoss(pos_weights=pos_weights).to(device)

        logits = torch.randn(4, 8).to(device)
        targets = torch.randint(0, 2, (4, 8)).float().to(device)

        loss = loss_fn(logits, targets)
        assert loss.item() >= 0

    def test_multilabel_bce_loss_ignore_index(self, device):
        """MultiLabelBCELoss should handle ignore_index."""
        loss_fn = MultiLabelBCELoss(ignore_index=-1).to(device)

        logits = torch.randn(4, 8).to(device)
        targets = torch.randint(0, 2, (4, 8)).float().to(device)
        targets[0, 0] = -1  # Ignore first class of first sample

        loss = loss_fn(logits, targets)
        assert loss.item() >= 0

    def test_focal_loss(self, device):
        """FocalLoss should compute loss correctly."""
        loss_fn = FocalLoss(alpha=torch.ones(7), gamma=2.0).to(device)

        logits = torch.randn(4, 7).to(device)
        targets = torch.randint(0, 7, (4,)).to(device)

        loss = loss_fn(logits, targets)
        assert loss.item() >= 0

    def test_focal_loss_with_alpha(self, device):
        """FocalLoss should handle class weights (alpha)."""
        alpha = torch.tensor([1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0]).to(device)
        loss_fn = FocalLoss(alpha=alpha, gamma=2.0).to(device)

        logits = torch.randn(4, 7).to(device)
        targets = torch.randint(0, 7, (4,)).to(device)

        loss = loss_fn(logits, targets)
        assert loss.item() >= 0

    def test_coral_ordinal_loss(self, device):
        """CoralOrdinalLoss should compute loss correctly."""
        loss_fn = CoralOrdinalLoss(num_classes=5).to(device)

        logits = torch.randn(4, 4).to(device)  # K-1 = 4
        targets = torch.randint(0, 5, (4,)).to(device)

        loss = loss_fn(logits, targets)
        assert loss.item() >= 0

    def test_coral_ordinal_loss_with_weights(self, device):
        """CoralOrdinalLoss should handle class and importance weights."""
        class_weights = torch.tensor([1.0, 1.0, 2.0, 1.0]).to(device)
        importance_weights = torch.tensor([1.0, 1.5, 1.0, 1.0]).to(device)
        loss_fn = CoralOrdinalLoss(
            num_classes=5,
            class_weights=class_weights,
            importance_weights=importance_weights
        ).to(device)

        logits = torch.randn(4, 4).to(device)
        targets = torch.randint(0, 5, (4,)).to(device)

        loss = loss_fn(logits, targets)
        assert loss.item() >= 0

    def test_coral_predict(self):
        """coral_predict() should convert logits to class indices."""
        logits = torch.tensor([
            [2.0, 1.5, 1.0, 0.5],    # All > 0.5 -> class 4
            [-1.0, -1.5, -2.0, -2.5], # None > 0.5 -> class 0
            [1.0, 0.5, -1.0, -1.5],   # First two > 0.5 -> class 2
        ])

        preds = coral_predict(logits)
        assert preds.tolist() == [4, 0, 2]

    def test_coral_probabilities(self):
        """coral_probabilities() should sum to 1."""
        logits = torch.tensor([
            [2.0, 1.5, 0.5, -0.5],
            [-1.0, -1.5, -2.0, -2.5],
            [1.0, -0.5, -1.0, -1.5],
        ])

        probs = coral_probabilities(logits)
        assert probs.shape == (3, 5)
        assert torch.allclose(probs.sum(dim=1), torch.ones(3), atol=1e-5)
        assert (probs >= 0).all() and (probs <= 1).all()


# ============== Model Factory Tests ==============

class TestModelFactory:
    """Tests for model factory functions."""

    def test_create_chest_model(self, device):
        """create_model('chest') should return ChestXrayModel."""
        model = create_model("chest", {"pretrained": False, "num_classes": 8}, device)
        assert isinstance(model, ChestXrayModel)

    def test_create_skin_model(self, device):
        """create_model('skin') should return SkinLesionModel."""
        model = create_model("skin", {"pretrained": False, "num_classes": 7}, device)
        assert isinstance(model, SkinLesionModel)

    def test_create_retina_model(self, device):
        """create_model('retina') should return RetinaDRModel."""
        model = create_model("retina", {"pretrained": False, "num_classes": 5}, device)
        assert isinstance(model, RetinaDRModel)

    def test_create_retina_model_ordinal(self, device):
        """create_model('retina', use_ordinal=True) should return ordinal model."""
        model = create_model("retina", {"pretrained": False, "num_classes": 5, "use_ordinal": True}, device)
        assert model.is_ordinal_mode()

    def test_invalid_modality_raises(self, device):
        """Invalid modality should raise ValueError."""
        with pytest.raises(ValueError):
            create_model("invalid", {}, device)

    def test_quick_model(self, device):
        """quick_model() should create model with minimal args."""
        model = quick_model("chest", pretrained=False, device=device)
        assert isinstance(model, ChestXrayModel)

    def test_count_parameters(self, device):
        """count_parameters() should return correct counts."""
        model = quick_model("skin", pretrained=False, device=device)
        params = count_parameters(model)

        assert "total" in params
        assert "trainable" in params
        assert "non_trainable" in params
        assert params["total"] == params["trainable"] + params["non_trainable"]

    def test_get_loss_function_multilabel(self, device):
        """get_loss_function() should return MultiLabelBCELoss for multilabel."""
        loss_fn = get_loss_function("multilabel", 8, device, pos_weights=torch.ones(8))
        assert isinstance(loss_fn, MultiLabelBCELoss)

    def test_get_loss_function_multiclass(self, device):
        """get_loss_function() should return FocalLoss for multiclass."""
        loss_fn = get_loss_function("multiclass", 7, device, alpha=torch.ones(7))
        assert isinstance(loss_fn, FocalLoss)

    def test_get_loss_function_ordinal_coral(self, device):
        """get_loss_function() should return CoralOrdinalLoss for ordinal_coral."""
        loss_fn = get_loss_function("ordinal_coral", 5, device)
        assert isinstance(loss_fn, CoralOrdinalLoss)

    def test_get_loss_function_ordinal(self, device):
        """get_loss_function() should return OrdinalCrossEntropyLoss for ordinal."""
        loss_fn = get_loss_function("ordinal", 5, device)
        assert isinstance(loss_fn, OrdinalCrossEntropyLoss)


# ============== Integration Tests ==============

class TestModelIntegration:
    """Integration tests combining models and losses."""

    def test_chest_model_with_loss(self, device, dummy_input):
        """Chest model + MultiLabelBCELoss should work end-to-end."""
        model = ChestXrayModel(num_classes=8, pretrained=False).to(device)
        loss_fn = MultiLabelBCELoss(pos_weights=torch.ones(8)).to(device)

        model.train()
        output = model(dummy_input.to(device))
        targets = torch.randint(0, 2, (2, 8)).float().to(device)

        loss = loss_fn(output, targets)
        assert loss.item() >= 0

        # Backward pass
        loss.backward()
        assert model.head[-1].weight.grad is not None

    def test_skin_model_with_loss(self, device, dummy_input):
        """Skin model + FocalLoss should work end-to-end."""
        model = SkinLesionModel(num_classes=7, pretrained=False).to(device)
        loss_fn = FocalLoss(alpha=torch.ones(7), gamma=2.0).to(device)

        model.train()
        output = model(dummy_input.to(device))
        targets = torch.randint(0, 7, (2,)).to(device)

        loss = loss_fn(output, targets)
        assert loss.item() >= 0

        loss.backward()
        assert model.head[-1].weight.grad is not None

    def test_retina_standard_with_loss(self, device, dummy_input_retina):
        """Retina standard model + CrossEntropyLoss should work."""
        model = RetinaDRModel(num_classes=5, pretrained=False, use_ordinal=False).to(device)
        loss_fn = nn.CrossEntropyLoss()

        model.train()
        output = model(dummy_input_retina.to(device))
        targets = torch.randint(0, 5, (2,)).to(device)

        loss = loss_fn(output, targets)
        assert loss.item() >= 0

        loss.backward()
        assert model.head[-1].weight.grad is not None

    def test_retina_ordinal_with_loss(self, device, dummy_input_retina):
        """Retina ordinal model + CoralOrdinalLoss should work."""
        model = RetinaDRModel(num_classes=5, pretrained=False, use_ordinal=True).to(device)
        loss_fn = CoralOrdinalLoss(num_classes=5).to(device)

        model.train()
        output = model(dummy_input_retina.to(device))
        targets = torch.randint(0, 5, (2,)).to(device)

        loss = loss_fn(output, targets)
        assert loss.item() >= 0

        loss.backward()
        assert model.head[-1].weight.grad is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])