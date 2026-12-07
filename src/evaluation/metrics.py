"""
Comprehensive Evaluation Metrics Engine.

Provides task-specific metrics for each medical imaging modality:
- Chest X-Ray: Multi-label (AUROC, AUPRC, F1, Precision, Recall)
- Skin Lesion: Multi-class (Macro-F1, Balanced Accuracy, Per-class metrics)
- Retina DR: Ordinal (QWK, Macro-F1, Per-grade metrics)
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    cohen_kappa_score,
    matthews_corrcoef,
    classification_report
)
from sklearn.exceptions import UndefinedMetricWarning
from scipy.stats import spearmanr
import warnings

# Suppress sklearn warnings for empty classes
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


class MetricsCalculator:
    """
    Unified metrics calculator for all modalities.
    """

    @staticmethod
    def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
        """Safely divide with default for zero denominator."""
        if denominator == 0:
            return default
        return numerator / denominator

    @staticmethod
    def compute_confusion_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: Optional[List[int]] = None
    ) -> Dict[str, Any]:
        """
        Compute confusion matrix based metrics safely.

        Args:
            y_true: True labels (n_samples,) or (n_samples, n_classes).
            y_pred: Predicted labels (n_samples,) or probabilities (n_samples, n_classes).
            labels: List of label indices.

        Returns:
            Dictionary with confusion matrix and derived metrics.
        """
        # Convert probabilities to predictions if needed
        if y_pred.ndim > 1 and y_pred.shape[1] > 1:
            y_pred = y_pred.argmax(axis=1)

        if y_true.ndim > 1 and y_true.shape[1] > 1:
            y_true = y_true.argmax(axis=1)

        if labels is None:
            labels = list(range(max(y_true.max(), y_pred.max()) + 1))

        cm = confusion_matrix(y_true, y_pred, labels=labels)
        n_classes = len(labels)

        # Per-class metrics
        per_class = {}
        for i, label in enumerate(labels):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            tn = cm.sum() - tp - fp - fn

            precision = MetricsCalculator.safe_divide(tp, tp + fp)
            recall = MetricsCalculator.safe_divide(tp, tp + fn)
            f1 = MetricsCalculator.safe_divide(2 * precision * recall, precision + recall)
            specificity = MetricsCalculator.safe_divide(tn, tn + fp)

            per_class[f"class_{label}"] = {
                "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                "precision": precision, "recall": recall,
                "f1": f1, "specificity": specificity
            }

        return {
            "confusion_matrix": cm.tolist(),
            "labels": labels,
            "per_class": per_class
        }


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Compute comprehensive multi-label classification metrics.

    Args:
        y_true: Ground truth binary labels (n_samples, n_classes).
        y_pred: Predicted probabilities (n_samples, n_classes).
        thresholds: Per-class thresholds (default: 0.5).
        class_names: Optional class names for output.

    Returns:
        Dictionary with all metrics.
    """
    n_samples, n_classes = y_true.shape

    if thresholds is None:
        thresholds = np.full(n_classes, 0.5)

    # Binary predictions
    y_pred_binary = (y_pred >= thresholds).astype(int)

    # Per-class metrics
    per_class = {}
    aurocs = []
    auprcs = []
    f1s = []
    precisions = []
    recalls = []

    for i in range(n_classes):
        name = class_names[i] if class_names and i < len(class_names) else f"class_{i}"

        # Handle edge cases
        if y_true[:, i].sum() == 0:
            # No positive samples
            auroc = 0.5
            auprc = y_true[:, i].mean()  # Baseline
        else:
            try:
                auroc = roc_auc_score(y_true[:, i], y_pred[:, i])
                auprc = average_precision_score(y_true[:, i], y_pred[:, i])
            except ValueError:
                auroc = 0.5
                auprc = y_true[:, i].mean()

        # Binary metrics at threshold
        precision = precision_score(y_true[:, i], y_pred_binary[:, i], zero_division=0)
        recall = recall_score(y_true[:, i], y_pred_binary[:, i], zero_division=0)
        f1 = f1_score(y_true[:, i], y_pred_binary[:, i], zero_division=0)

        per_class[name] = {
            "auroc": float(auroc),
            "auprc": float(auprc),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "threshold": float(thresholds[i]),
            "support": int(y_true[:, i].sum()),
            "prevalence": float(y_true[:, i].mean())
        }

        aurocs.append(auroc)
        auprcs.append(auprc)
        f1s.append(f1)
        precisions.append(precision)
        recalls.append(recall)

    # Aggregate metrics
    metrics = {
        "per_class": per_class,
        "macro_auroc": float(np.mean(aurocs)),
        "macro_auprc": float(np.mean(auprcs)),
        "macro_f1": float(np.mean(f1s)),
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "micro_f1": float(f1_score(y_true.ravel(), y_pred_binary.ravel(), zero_division=0)),
        "micro_precision": float(precision_score(y_true.ravel(), y_pred_binary.ravel(), zero_division=0)),
        "micro_recall": float(recall_score(y_true.ravel(), y_pred_binary.ravel(), zero_division=0)),
        "samples_auc": float(roc_auc_score(y_true, y_pred, average="samples")) if y_true.any() else 0.5
    }

    return metrics


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Compute comprehensive multi-class classification metrics.

    Args:
        y_true: Ground truth labels (n_samples,) or one-hot (n_samples, n_classes).
        y_pred: Predicted probabilities (n_samples, n_classes) or class indices.
        class_names: Optional class names.

    Returns:
        Dictionary with all metrics.
    """
    # Convert to class indices
    if y_true.ndim > 1:
        y_true_idx = y_true.argmax(axis=1)
    else:
        y_true_idx = y_true

    if y_pred.ndim > 1:
        y_pred_probs = y_pred
        y_pred_idx = y_pred.argmax(axis=1)
    else:
        y_pred_idx = y_pred
        # Can't compute AUC without probabilities
        y_pred_probs = None

    n_classes = len(np.unique(y_true_idx))
    labels = list(range(n_classes))

    if class_names is None:
        class_names = [f"class_{i}" for i in labels]

    # Per-class metrics
    per_class = {}
    for i, name in enumerate(class_names):
        if i >= n_classes:
            continue

        mask = (y_true_idx == i)
        support = mask.sum()

        if support > 0:
            precision = precision_score(y_true_idx == i, y_pred_idx == i, zero_division=0)
            recall = recall_score(y_true_idx == i, y_pred_idx == i, zero_division=0)
            f1 = f1_score(y_true_idx == i, y_pred_idx == i, zero_division=0)

            # AUC if probabilities available
            if y_pred_probs is not None:
                try:
                    auroc = roc_auc_score(y_true_idx == i, y_pred_probs[:, i])
                except ValueError:
                    auroc = 0.5
            else:
                auroc = None
        else:
            precision = recall = f1 = 0.0
            auroc = None

        per_class[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "auroc": float(auroc) if auroc is not None else None,
            "support": int(support)
        }

    # Aggregate metrics
    metrics = {
        "per_class": per_class,
        "macro_f1": float(f1_score(y_true_idx, y_pred_idx, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true_idx, y_pred_idx, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true_idx, y_pred_idx, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true_idx, y_pred_idx, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_idx, y_pred_idx)),
        "accuracy": float(accuracy_score(y_true_idx, y_pred_idx)),
        "cohen_kappa": float(cohen_kappa_score(y_true_idx, y_pred_idx)),
        "matthews_corrcoef": float(matthews_corrcoef(y_true_idx, y_pred_idx)),
        "confusion_matrix": confusion_matrix(y_true_idx, y_pred_idx, labels=labels).tolist()
    }

    # Add AUC if available
    if y_pred_probs is not None:
        try:
            metrics["macro_auroc"] = float(roc_auc_score(y_true_idx, y_pred_probs, multi_class="ovr", average="macro"))
            metrics["weighted_auroc"] = float(roc_auc_score(y_true_idx, y_pred_probs, multi_class="ovr", average="weighted"))
        except ValueError:
            metrics["macro_auroc"] = None
            metrics["weighted_auroc"] = None

    return metrics


def compute_ordinal_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Compute comprehensive ordinal classification metrics.

    Args:
        y_true: Ground truth ordinal labels (n_samples,) 0..K-1.
        y_pred: Predicted ordinal labels (n_samples,) or probabilities (n_samples, K).
        class_names: Optional class names.

    Returns:
        Dictionary with all metrics.
    """
    # Convert probabilities to predictions if needed
    if y_pred.ndim > 1:
        y_pred_probs = y_pred
        y_pred_idx = y_pred.argmax(axis=1)
    else:
        y_pred_idx = y_pred
        y_pred_probs = None

    n_classes = len(np.unique(np.concatenate([y_true, y_pred_idx])))
    labels = list(range(n_classes))

    if class_names is None:
        class_names = [f"grade_{i}" for i in labels]

    # Quadratic Weighted Kappa (primary metric for ordinal)
    qwk = cohen_kappa_score(y_true, y_pred_idx, weights="quadratic")

    # Linear Weighted Kappa
    lwk = cohen_kappa_score(y_true, y_pred_idx, weights="linear")

    # Spearman correlation
    spearman = spearmanr(y_true, y_pred_idx).correlation

    # Mean Absolute Error
    mae = np.mean(np.abs(y_true - y_pred_idx))

    # Per-grade metrics
    per_class = {}
    for i, name in enumerate(class_names):
        mask = (y_true == i)
        support = mask.sum()

        if support > 0:
            precision = precision_score(y_true == i, y_pred_idx == i, zero_division=0)
            recall = recall_score(y_true == i, y_pred_idx == i, zero_division=0)
            f1 = f1_score(y_true == i, y_pred_idx == i, zero_division=0)
        else:
            precision = recall = f1 = 0.0

        # Off-by-one accuracy
        off_by_one = np.mean((np.abs(y_true[mask] - y_pred_idx[mask]) <= 1).astype(float)) if support > 0 else 0.0

        per_class[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "off_by_one_accuracy": float(off_by_one),
            "support": int(support)
        }

    metrics = {
        "per_class": per_class,
        "quadratic_weighted_kappa": float(qwk),
        "linear_weighted_kappa": float(lwk),
        "spearman_correlation": float(spearman),
        "mean_absolute_error": float(mae),
        "macro_f1": float(f1_score(y_true, y_pred_idx, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred_idx)),
        "accuracy": float(accuracy_score(y_true, y_pred_idx)),
        "confusion_matrix": confusion_matrix(y_true, y_pred_idx, labels=labels).tolist()
    }

    return metrics


def compute_chest_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    thresholds: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Compute Chest X-Ray multi-label metrics.

    Wrapper for compute_multilabel_metrics with Chest-specific defaults.
    """
    return compute_multilabel_metrics(y_true, y_pred, thresholds, class_names)


def compute_skin_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Compute Skin Lesion multi-class metrics.

    Wrapper for compute_multiclass_metrics with Skin-specific defaults.
    """
    return compute_multiclass_metrics(y_true, y_pred, class_names)


def compute_retina_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Compute Retinal DR ordinal metrics.

    Wrapper for compute_ordinal_metrics with Retina-specific defaults.
    """
    return compute_ordinal_metrics(y_true, y_pred, class_names)


def get_metrics_calculator(task_type: str) -> callable:
    """
    Factory function to get appropriate metrics function.

    Args:
        task_type: 'multilabel', 'multiclass', 'ordinal', 'chest', 'skin', 'retina'.

    Returns:
        Metrics computation function.
    """
    mapping = {
        'multilabel': compute_multilabel_metrics,
        'multiclass': compute_multiclass_metrics,
        'ordinal': compute_ordinal_metrics,
        'chest': compute_chest_metrics,
        'skin': compute_skin_metrics,
        'retina': compute_retina_metrics
    }

    if task_type not in mapping:
        raise ValueError(f"Unknown task_type: {task_type}")

    return mapping[task_type]


def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    task_type: str,
    device: torch.device,
    class_names: Optional[List[str]] = None,
    mc_samples: int = 1
) -> Dict[str, Any]:
    """
    Evaluate model on dataloader and compute metrics.

    Args:
        model: PyTorch model.
        dataloader: Evaluation dataloader.
        task_type: 'multilabel', 'multiclass', 'ordinal'.
        device: Torch device.
        class_names: Optional class names.
        mc_samples: Number of MC Dropout samples (if > 1, uses uncertainty).

    Returns:
        Dictionary with metrics and predictions.
    """
    model.eval()
    all_preds = []
    all_targets = []

    metrics_fn = get_metrics_calculator(task_type)

    with torch.no_grad():
        for batch in dataloader:
            if isinstance(batch, dict):
                images = batch['image'].to(device)
                targets = batch['labels']
            else:
                images, targets = batch
                images = images.to(device)

            if mc_samples > 1:
                # MC Dropout
                mc_result = model.predict_with_uncertainty(images, n_samples=mc_samples)
                preds = mc_result['mean_probs']
            else:
                preds = model(images)

            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy() if isinstance(targets, torch.Tensor) else targets)

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    return metrics_fn(all_targets, all_preds, class_names)


# Legacy compatibility
def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_type: str = "multiclass",
    class_names: Optional[List[str]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Legacy function for backward compatibility.

    Args:
        y_true: Ground truth.
        y_pred: Predictions.
        task_type: 'multilabel', 'multiclass', 'ordinal'.
        class_names: Optional class names.
        **kwargs: Additional arguments.

    Returns:
        Metrics dictionary.
    """
    return get_metrics_calculator(task_type)(y_true, y_pred, class_names, **kwargs)