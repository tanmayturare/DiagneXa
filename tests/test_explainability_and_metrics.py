"""
Unit tests for Explainability Engine, OOD Detection, and Evaluation Metrics.

Tests:
- Grad-CAM heatmap generation and dimensions
- Grad-CAM overlay functionality
- OOD Detector low-confidence flagging
- Multi-label, multi-class, ordinal metrics computation
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import sys
sys.path.insert(0, "src")

from src.explainability.gradcam import (
    GradCAM,
    GradCAMMultiLabel,
    overlay_heatmap,
    save_gradcam_visualization
)
from src.inference.ood_detector import (
    OODDetector,
    OODMethod,
    create_ood_detector
)
from src.evaluation.metrics import (
    compute_multilabel_metrics,
    compute_multiclass_metrics,
    compute_ordinal_metrics,
    compute_chest_metrics,
    compute_skin_metrics,
    compute_retina_metrics,
    get_metrics_calculator,
    evaluate_model
)
from src.models.chest_model import ChestXrayModel
from src.models.skin_model import SkinLesionModel
from src.models.retina_model import RetinaDRModel
from src.models.base_model import BaseSpecialistModel


# ============== Fixtures ==============

@pytest.fixture
def device():
    """Get test device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def chest_model(device):
    """Create ChestXrayModel for testing."""
    model = ChestXrayModel(num_classes=8, pretrained=False, dropout_rate=0.3).to(device)
    model.eval()
    return model


@pytest.fixture
def skin_model(device):
    """Create SkinLesionModel for testing."""
    model = SkinLesionModel(num_classes=7, pretrained=False, dropout_rate=0.4).to(device)
    model.eval()
    return model


@pytest.fixture
def retina_model(device):
    """Create RetinaDRModel for testing."""
    model = RetinaDRModel(num_classes=5, pretrained=False, dropout_rate=0.3).to(device)
    model.eval()
    return model


@pytest.fixture
def dummy_image(device):
    """Create dummy input image."""
    return torch.randn(1, 3, 224, 224).to(device)


@pytest.fixture
def dummy_image_retina(device):
    """Create dummy input image for retina."""
    return torch.randn(1, 3, 256, 256).to(device)


# ============== Grad-CAM Tests ==============

class TestGradCAM:
    """Tests for Grad-CAM explainability."""

    def test_gradcam_initialization(self, chest_model):
        """GradCAM should initialize with model."""
        gradcam = GradCAM(chest_model)
        assert gradcam.model is chest_model
        assert gradcam.target_layer is not None
        gradcam.remove_hooks()

    def test_gradcam_chest_heatmap_shape(self, chest_model, dummy_image):
        """GradCAM should produce heatmap matching input spatial dimensions."""
        gradcam = GradCAM(chest_model)

        result = gradcam(dummy_image, target_class=0)

        assert 'heatmap' in result
        assert result['heatmap'].shape == (224, 224)
        assert result['target_class'] == 0
        assert 'raw_activations' in result

        gradcam.remove_hooks()

    def test_gradcam_skin_heatmap_shape(self, skin_model, dummy_image):
        """GradCAM should work with SkinLesionModel."""
        gradcam = GradCAM(skin_model)

        result = gradcam(dummy_image, target_class=3)

        assert result['heatmap'].shape == (224, 224)
        assert result['target_class'] == 3

        gradcam.remove_hooks()

    def test_gradcam_retina_heatmap_shape(self, retina_model, dummy_image_retina):
        """GradCAM should work with RetinaDRModel."""
        gradcam = GradCAM(retina_model)

        result = gradcam(dummy_image_retina, target_class=2)

        assert result['heatmap'].shape == (256, 256)
        assert result['target_class'] == 2

        gradcam.remove_hooks()

    def test_gradcam_auto_target_class(self, chest_model, dummy_image):
        """GradCAM should auto-select predicted class if not specified."""
        gradcam = GradCAM(chest_model)

        result = gradcam(dummy_image, target_class=None)

        assert 'target_class' in result
        assert 0 <= result['target_class'] < 8

        gradcam.remove_hooks()

    def test_gradcam_with_class_names(self, chest_model, dummy_image):
        """GradCAM should include class names in output."""
        class_names = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
                       "Mass", "Nodule", "Pneumonia", "Pneumothorax"]
        gradcam = GradCAM(chest_model)

        result = gradcam(dummy_image, target_class=1, class_names=class_names)

        assert result['target_class_name'] == "Cardiomegaly"

        gradcam.remove_hooks()

    def test_gradcam_plus_plus(self, chest_model, dummy_image):
        """GradCAM++ should work with use_gradcam_plus=True."""
        gradcam = GradCAM(chest_model, use_gradcam_plus=True)

        result = gradcam(dummy_image, target_class=0)

        assert result['heatmap'].shape == (224, 224)
        gradcam.remove_hooks()

    def test_gradcam_multilabel(self, chest_model, dummy_image):
        """GradCAMMultiLabel should generate heatmaps for multiple classes."""
        gradcam = GradCAMMultiLabel(chest_model)

        heatmaps = gradcam(dummy_image, target_classes=[0, 2, 4])

        assert isinstance(heatmaps, list)
        assert len(heatmaps) == 3
        for hm in heatmaps:
            assert hm['heatmap'].shape == (224, 224)
            assert 'target_class' in hm

    def test_gradcam_heatmap_range(self, chest_model, dummy_image):
        """Heatmap values should be in [0, 1]."""
        gradcam = GradCAM(chest_model)

        result = gradcam(dummy_image, target_class=0)
        heatmap = result['heatmap']

        assert heatmap.min() >= 0
        assert heatmap.max() <= 1

        gradcam.remove_hooks()

    def test_gradcam_context_manager(self, chest_model, dummy_image):
        """GradCAM should work as context manager."""
        with GradCAM(chest_model) as gradcam:
            result = gradcam(dummy_image, target_class=0)
            assert result['heatmap'].shape == (224, 224)


class TestGradCAMOverlay:
    """Tests for heatmap overlay functionality."""

    def test_overlay_heatmap_tensor(self):
        """overlay_heatmap should work with tensor input."""
        image = torch.rand(3, 224, 224)
        heatmap = np.random.rand(224, 224)

        overlay = overlay_heatmap(image, heatmap, alpha=0.5)

        assert overlay.shape == (224, 224, 3)
        assert overlay.min() >= 0
        assert overlay.max() <= 1

    def test_overlay_heatmap_numpy(self):
        """overlay_heatmap should work with numpy array."""
        image = np.random.rand(224, 224, 3)
        heatmap = np.random.rand(224, 224)

        overlay = overlay_heatmap(image, heatmap, alpha=0.5)

        assert overlay.shape == (224, 224, 3)

    def test_overlay_heatmap_pil(self):
        """overlay_heatmap should work with PIL Image."""
        image = Image.fromarray((np.random.rand(224, 224, 3) * 255).astype(np.uint8))
        heatmap = np.random.rand(224, 224)

        overlay = overlay_heatmap(image, heatmap, alpha=0.5)

        assert overlay.shape == (224, 224, 3)

    def test_overlay_heatmap_chw_tensor(self):
        """overlay_heatmap should handle CHW tensor correctly."""
        image = torch.rand(3, 224, 224)
        heatmap = np.random.rand(224, 224)

        overlay = overlay_heatmap(image, heatmap, alpha=0.5)

        assert overlay.shape == (224, 224, 3)

    def test_overlay_alpha_values(self):
        """Overlay should respect alpha parameter."""
        image = torch.ones(3, 224, 224)
        heatmap = np.zeros((224, 224))
        heatmap[100:124, 100:124] = 1.0

        # High alpha = mostly image
        overlay_high = overlay_heatmap(image, heatmap, alpha=0.9)
        # Low alpha = mostly heatmap
        overlay_low = overlay_heatmap(image, heatmap, alpha=0.1)

        # Center region should be different
        center_high = overlay_high[112, 112].mean()
        center_low = overlay_low[112, 112].mean()

        assert center_high > center_low


# ============== OOD Detector Tests ==============

class TestOODDetector:
    """Tests for Out-of-Distribution detection."""

    def test_ood_detector_creation(self, chest_model):
        """OODDetector should initialize correctly."""
        detector = create_ood_detector(chest_model, 'chest', threshold=0.3)
        assert isinstance(detector, OODDetector)
        assert detector.method == OODMethod.MAX_SIGMOID
        assert detector.threshold == 0.3

    def test_ood_detector_max_sigmoid(self, chest_model, dummy_image):
        """OODDetector with MAX_SIGMOID should detect low confidence."""
        detector = OODDetector(
            chest_model,
            method=OODMethod.MAX_SIGMOID,
            threshold=0.9,  # High threshold to trigger OOD
            mc_samples=5
        )

        result = detector.detect(dummy_image)

        assert isinstance(result, dict) or hasattr(result, 'is_ood')
        assert 'is_ood' in result.__dict__ if hasattr(result, '__dict__') else 'is_ood' in result

    def test_ood_detector_max_softmax(self, skin_model, dummy_image):
        """OODDetector with MAX_SOFTMAX should work for multi-class."""
        detector = OODDetector(
            skin_model,
            method=OODMethod.MAX_SOFTMAX,
            threshold=0.9,
            mc_samples=5
        )

        result = detector.detect(dummy_image)
        assert hasattr(result, 'is_ood')

    def test_ood_detector_entropy(self, chest_model, dummy_image):
        """OODDetector with PREDICTIVE_ENTROPY should use MC Dropout."""
        detector = OODDetector(
            chest_model,
            method=OODMethod.PREDICTIVE_ENTROPY,
            threshold=2.0,  # High entropy threshold
            mc_samples=5
        )

        result = detector.detect(dummy_image)
        assert hasattr(result, 'is_ood')
        assert result.details['method'] == 'entropy'

    def test_ood_detector_mutual_info(self, chest_model, dummy_image):
        """OODDetector with MUTUAL_INFORMATION should compute epistemic uncertainty."""
        detector = OODDetector(
            chest_model,
            method=OODMethod.MUTUAL_INFORMATION,
            threshold=0.5,
            mc_samples=5
        )

        result = detector.detect(dummy_image)
        assert hasattr(result, 'is_ood')
        assert result.details['method'] == 'mutual_info'

    def test_ood_detector_batch(self, chest_model):
        """OODDetector should handle batch inputs."""
        detector = OODDetector(
            chest_model,
            method=OODMethod.MAX_SIGMOID,
            threshold=0.5
        )

        batch = torch.randn(4, 3, 224, 224)
        results = detector.detect(batch)

        assert isinstance(results, list)
        assert len(results) == 4

    def test_ood_detector_threshold_update(self, chest_model):
        """OODDetector threshold should be updatable."""
        detector = OODDetector(chest_model, threshold=0.5)
        assert detector.threshold == 0.5

        detector.set_threshold(0.8)
        assert detector.threshold == 0.8

    def test_ood_detector_method_update(self, chest_model):
        """OODDetector method should be updatable."""
        detector = OODDetector(chest_model, method=OODMethod.MAX_SIGMOID)
        assert detector.method == OODMethod.MAX_SIGMOID

        detector.set_method(OODMethod.MAX_SOFTMAX)
        assert detector.method == OODMethod.MAX_SOFTMAX

    def test_ood_detector_energy_score(self, skin_model, dummy_image):
        """OODDetector with ENERGY_SCORE should compute energy."""
        detector = OODDetector(
            skin_model,
            method=OODMethod.ENERGY_SCORE,
            threshold=-10.0,
            mc_samples=1
        )

        result = detector.detect(dummy_image)
        assert hasattr(result, 'is_ood')
        assert result.details['method'] == 'energy'


# ============== Metrics Tests ==============

class TestMultilabelMetrics:
    """Tests for multi-label metrics (Chest X-Ray)."""

    def test_multilabel_metrics_basic(self):
        """compute_multilabel_metrics should compute all metrics."""
        y_true = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [1, 1, 0, 0],
            [0, 0, 1, 1]
        ])
        y_pred = np.array([
            [0.9, 0.1, 0.8, 0.2],
            [0.2, 0.8, 0.3, 0.7],
            [0.7, 0.6, 0.4, 0.1],
            [0.1, 0.3, 0.9, 0.8]
        ])

        metrics = compute_multilabel_metrics(y_true, y_pred, class_names=["A", "B", "C", "D"])

        assert "per_class" in metrics
        assert "macro_auroc" in metrics
        assert "macro_f1" in metrics
        assert "micro_f1" in metrics
        assert len(metrics["per_class"]) == 4

    def test_multilabel_metrics_perfect(self):
        """Perfect predictions should yield 1.0 metrics."""
        y_true = np.array([[1, 0], [0, 1]])
        y_pred = np.array([[0.99, 0.01], [0.01, 0.99]])

        metrics = compute_multilabel_metrics(y_true, y_pred)

        assert metrics["macro_auroc"] > 0.99
        assert metrics["macro_f1"] > 0.99

    def test_multilabel_metrics_edge_cases(self):
        """Metrics should handle edge cases (all zeros, all ones)."""
        y_true = np.array([[0, 0], [0, 0]])
        y_pred = np.array([[0.5, 0.5], [0.5, 0.5]])

        metrics = compute_multilabel_metrics(y_true, y_pred)

        assert "macro_auroc" in metrics
        assert not np.isnan(metrics["macro_auroc"])

    def test_multilabel_metrics_thresholds(self):
        """Custom thresholds should be respected."""
        y_true = np.array([[1, 0], [1, 0]])
        y_pred = np.array([[0.6, 0.4], [0.7, 0.3]])

        # Default threshold 0.5 -> both predicted as class 0
        metrics_default = compute_multilabel_metrics(y_true, y_pred)

        # Threshold 0.65 -> only second sample for class 0
        metrics_custom = compute_multilabel_metrics(y_true, y_pred, thresholds=np.array([0.65, 0.5]))

        assert metrics_custom["per_class"]["class_0"]["threshold"] == 0.65


class TestMulticlassMetrics:
    """Tests for multi-class metrics (Skin Lesion)."""

    def test_multiclass_metrics_basic(self):
        """compute_multiclass_metrics should compute all metrics."""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.7, 0.2],
            [0.1, 0.2, 0.7],
            [0.9, 0.05, 0.05],
            [0.15, 0.75, 0.1],
            [0.05, 0.15, 0.8]
        ])
        class_names = ["mel", "nv", "bcc"]

        metrics = compute_multiclass_metrics(y_true, y_pred, class_names)

        assert "per_class" in metrics
        assert "macro_f1" in metrics
        assert "balanced_accuracy" in metrics
        assert "confusion_matrix" in metrics
        assert len(metrics["per_class"]) == 3

    def test_multiclass_metrics_integer_labels(self):
        """Should work with integer label predictions."""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])  # Perfect predictions

        metrics = compute_multiclass_metrics(y_true, y_pred)

        assert metrics["accuracy"] == 1.0
        assert metrics["macro_f1"] == 1.0

    def test_multiclass_metrics_balanced_accuracy(self):
        """Balanced accuracy should handle class imbalance."""
        y_true = np.array([0, 0, 0, 1, 2])  # Imbalanced
        y_pred = np.array([0, 0, 0, 1, 2])  # Perfect

        metrics = compute_multiclass_metrics(y_true, y_pred)

        assert metrics["balanced_accuracy"] == 1.0


class TestOrdinalMetrics:
    """Tests for ordinal metrics (Retina DR)."""

    def test_ordinal_metrics_basic(self):
        """compute_ordinal_metrics should compute QWK, MAE, etc."""
        y_true = np.array([0, 1, 2, 3, 4, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 3, 4, 0, 1, 2])  # Perfect

        metrics = compute_ordinal_metrics(y_true, y_pred)

        assert "quadratic_weighted_kappa" in metrics
        assert "mean_absolute_error" in metrics
        assert "spearman_correlation" in metrics
        assert metrics["quadratic_weighted_kappa"] == 1.0
        assert metrics["mean_absolute_error"] == 0.0

    def test_ordinal_metrics_off_by_one(self):
        """Off-by-one accuracy should be computed."""
        y_true = np.array([0, 1, 2, 3])
        y_pred = np.array([1, 2, 3, 4])  # All off by 1

        metrics = compute_ordinal_metrics(y_true, y_pred)

        assert metrics["mean_absolute_error"] == 1.0
        # Off-by-one should be high (all within 1)
        for cls_metrics in metrics["per_class"].values():
            if cls_metrics["support"] > 0:
                assert cls_metrics["off_by_one_accuracy"] > 0.5

    def test_ordinal_metrics_with_probabilities(self):
        """Should work with probability inputs."""
        y_true = np.array([0, 1, 2, 3])
        y_pred = np.array([
            [0.9, 0.1, 0, 0, 0],
            [0.1, 0.8, 0.1, 0, 0],
            [0, 0.1, 0.8, 0.1, 0],
            [0, 0, 0.1, 0.9, 0]
        ])

        metrics = compute_ordinal_metrics(y_true, y_pred)

        assert "quadratic_weighted_kappa" in metrics
        assert metrics["accuracy"] == 1.0


class TestModalitySpecificMetrics:
    """Tests for modality-specific wrapper functions."""

    def test_chest_metrics_wrapper(self):
        """compute_chest_metrics should work as wrapper."""
        y_true = np.array([[1, 0, 1], [0, 1, 0]])
        y_pred = np.array([[0.8, 0.2, 0.7], [0.3, 0.6, 0.1]])

        metrics = compute_chest_metrics(y_true, y_pred, class_names=["A", "B", "C"])

        assert "macro_auroc" in metrics
        assert len(metrics["per_class"]) == 3

    def test_skin_metrics_wrapper(self):
        """compute_skin_metrics should work as wrapper."""
        y_true = np.array([0, 1, 2])
        y_pred = np.array([[0.9, 0.1, 0], [0.1, 0.8, 0.1], [0, 0.2, 0.8]])

        metrics = compute_skin_metrics(y_true, y_pred, class_names=["mel", "nv", "bcc"])

        assert "balanced_accuracy" in metrics
        assert len(metrics["per_class"]) == 3

    def test_retina_metrics_wrapper(self):
        """compute_retina_metrics should work as wrapper."""
        y_true = np.array([0, 1, 2, 3])
        y_pred = np.array([0, 1, 2, 3])

        metrics = compute_retina_metrics(y_true, y_pred, class_names=["No_DR", "Mild", "Moderate", "Severe"])

        assert "quadratic_weighted_kappa" in metrics


class TestMetricsFactory:
    """Tests for metrics factory function."""

    def test_get_metrics_calculator(self):
        """get_metrics_calculator should return correct function."""
        for task in ['multilabel', 'multiclass', 'ordinal', 'chest', 'skin', 'retina']:
            fn = get_metrics_calculator(task)
            assert callable(fn)

    def test_invalid_task_raises(self):
        """Invalid task type should raise ValueError."""
        with pytest.raises(ValueError):
            get_metrics_calculator('invalid_task')


# ============== Integration Tests ==============

class TestIntegration:
    """Integration tests combining components."""

    def test_gradcam_with_chest_model(self, chest_model, dummy_image):
        """Grad-CAM should work end-to-end with Chest model."""
        gradcam = GradCAM(chest_model)
        result = gradcam(dummy_image, target_class=0)

        assert result['heatmap'].shape == (224, 224)
        assert 0 <= result['heatmap'].min() <= result['heatmap'].max() <= 1

        gradcam.remove_hooks()

    def test_ood_detector_with_model(self, skin_model, dummy_image):
        """OOD Detector should work with specialist model."""
        detector = create_ood_detector(skin_model, 'skin', threshold=0.5)
        result = detector.detect(dummy_image)

        assert hasattr(result, 'is_ood')
        assert 'confidence' in result.details

    def test_metrics_on_dummy_predictions(self):
        """Metrics should work on realistic dummy data."""
        # Multi-label
        y_true = np.random.randint(0, 2, (100, 8))
        y_pred = np.random.rand(100, 8)

        metrics = compute_multilabel_metrics(y_true, y_pred)
        assert 0 <= metrics["macro_auroc"] <= 1

        # Multi-class
        y_true = np.random.randint(0, 7, 100)
        y_pred = np.random.rand(100, 7)

        metrics = compute_multiclass_metrics(y_true, y_pred)
        assert 0 <= metrics["balanced_accuracy"] <= 1

        # Ordinal
        y_true = np.random.randint(0, 5, 100)
        y_pred = np.random.randint(0, 5, 100)

        metrics = compute_ordinal_metrics(y_true, y_pred)
        assert -1 <= metrics["quadratic_weighted_kappa"] <= 1

    def test_zero_division_handling(self):
        """Metrics should handle zero division gracefully."""
        # All zeros
        y_true = np.zeros((10, 5))
        y_pred = np.zeros((10, 5))

        metrics = compute_multilabel_metrics(y_true, y_pred)

        # Should not crash and return valid values
        assert "macro_f1" in metrics
        assert not np.isnan(metrics["macro_f1"])

        # All same class
        y_true = np.zeros(10, dtype=int)
        y_pred = np.zeros(10, dtype=int)

        metrics = compute_multiclass_metrics(y_true, y_pred)
        assert metrics["accuracy"] == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])