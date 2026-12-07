"""
Task-specific loss functions for Diagnexa specialist models.

Includes:
- MultiLabelBCELoss: Weighted BCE for Chest X-Ray multi-label
- FocalLoss: For severe class imbalance in Skin Lesions
- CoralOrdinalLoss: CORAL ordinal regression for Retinal DR
"""

from typing import Optional, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MultiLabelBCELoss(nn.Module):
    """
    Binary Cross Entropy Loss for multi-label classification with class weights.

    Supports:
    - Per-class positive weights for handling imbalance
    - Label smoothing
    - Ignore index for missing labels (e.g., CheXpert uncertainty)
    """

    def __init__(
        self,
        pos_weights: Optional[Tensor] = None,
        label_smoothing: float = 0.0,
        ignore_index: Optional[int] = None,
        reduction: str = "mean"
    ):
        """
        Initialize MultiLabelBCELoss.

        Args:
            pos_weights: Tensor of shape (num_classes,) with positive class weights.
            label_smoothing: Label smoothing factor (0.0 to 1.0).
            ignore_index: Label value to ignore (e.g., -1 for CheXpert uncertainty).
            reduction: 'mean', 'sum', or 'none'.
        """
        super().__init__()
        self.register_buffer("pos_weights", pos_weights)
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, inputs: Tensor, targets: Tensor) -> Tensor:
        """
        Compute weighted BCE loss.

        Args:
            inputs: Logits or probabilities of shape (B, num_classes).
            targets: Binary targets of shape (B, num_classes).

        Returns:
            Loss value.
        """
        # Apply sigmoid if inputs are logits (assumed if not in [0, 1])
        if inputs.min() < 0 or inputs.max() > 1:
            inputs = torch.sigmoid(inputs)

        # Clamp for numerical stability
        inputs = inputs.clamp(1e-7, 1 - 1e-7)

        # Handle ignore_index (e.g., -1 for CheXpert uncertainty)
        if self.ignore_index is not None:
            mask = (targets != self.ignore_index).float()
            targets = targets * mask  # Zero out ignored positions
        else:
            mask = torch.ones_like(targets)

        # Apply label smoothing
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        # Compute BCE with pos_weight
        if self.pos_weights is not None:
            pos_weights = self.pos_weights.view(1, -1).to(inputs.device)
            # BCE with logits equivalent: weight * target * log(sigmoid) + (1-target) * log(1-sigmoid)
            loss = -pos_weights * targets * torch.log(inputs) - (1 - targets) * torch.log(1 - inputs)
        else:
            loss = -targets * torch.log(inputs) - (1 - targets) * torch.log(1 - inputs)

        # Apply mask
        loss = loss * mask

        # Reduction
        if self.reduction == "mean":
            # Mean over non-ignored elements
            return loss.sum() / mask.sum().clamp(min=1)
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing severe class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Where p_t is the model's estimated probability for the true class.
    """

    def __init__(
        self,
        alpha: Optional[Tensor] = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
        ignore_index: int = -100,
        reduction: str = "mean"
    ):
        """
        Initialize FocalLoss.

        Args:
            alpha: Per-class weighting tensor of shape (num_classes,).
            gamma: Focusing parameter (default: 2.0).
            label_smoothing: Label smoothing factor.
            ignore_index: Target value to ignore.
            reduction: 'mean', 'sum', or 'none'.
        """
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, inputs: Tensor, targets: Tensor) -> Tensor:
        """
        Compute focal loss.

        Args:
            inputs: Logits of shape (B, num_classes).
            targets: Class indices of shape (B,).

        Returns:
            Loss value.
        """
        num_classes = inputs.shape[1]

        # Apply label smoothing
        if self.label_smoothing > 0:
            # Convert to one-hot with smoothing
            with torch.no_grad():
                targets_onehot = torch.zeros_like(inputs)
                targets_onehot.scatter_(1, targets.unsqueeze(1), 1.0)
                targets_onehot = targets_onehot * (1 - self.label_smoothing) + self.label_smoothing / num_classes

            log_probs = F.log_softmax(inputs, dim=1)
            loss = -(targets_onehot * log_probs).sum(dim=1)

        else:
            # Standard cross entropy
            ce_loss = F.cross_entropy(inputs, targets, ignore_index=self.ignore_index, reduction="none")

            # Get probabilities for true class
            probs = F.softmax(inputs, dim=1)
            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

            # Apply focal weight
            focal_weight = (1 - pt) ** self.gamma

            # Apply alpha weighting
            if self.alpha is not None:
                alpha_t = self.alpha.gather(0, targets)
                focal_weight = focal_weight * alpha_t

            loss = focal_weight * ce_loss

        # Handle ignore_index
        if self.ignore_index >= 0:
            mask = (targets != self.ignore_index).float()
            loss = loss * mask

        # Reduction
        if self.reduction == "mean":
            if self.ignore_index >= 0:
                return loss.sum() / mask.sum().clamp(min=1)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class CoralOrdinalLoss(nn.Module):
    """
    CORAL (Consistent Rank Logits) Ordinal Loss.

    Treats ordinal regression as multiple binary classification tasks:
    P(Y > k) for k = 0, ..., K-2

    Loss = sum_k BCE(P(Y > k), 1_{y > k})
    """

    def __init__(
        self,
        num_classes: int,
        class_weights: Optional[Tensor] = None,
        importance_weights: Optional[Tensor] = None,
        reduction: str = "mean"
    ):
        """
        Initialize CoralOrdinalLoss.

        Args:
            num_classes: Number of ordinal classes (K).
            class_weights: Per-class weights for BCE (length K-1 for thresholds).
            importance_weights: Importance weights for each threshold (length K-1).
            reduction: 'mean', 'sum', or 'none'.
        """
        super().__init__()
        self.num_classes = num_classes
        self.register_buffer("class_weights", class_weights)
        self.register_buffer("importance_weights", importance_weights)
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """
        Compute CORAL ordinal loss.

        Args:
            logits: Cumulative logits of shape (B, num_classes - 1).
            targets: Ordinal labels of shape (B,) with values 0..K-1.

        Returns:
            Loss value.
        """
        batch_size = logits.shape[0]
        device = logits.device

        # Create binary targets for each threshold
        # targets_expanded: (B, K-1) where each column k is 1 if y > k else 0
        thresholds = torch.arange(self.num_classes - 1, device=device).float().view(1, -1)
        targets_expanded = targets.view(-1, 1).float()
        binary_targets = (targets_expanded > thresholds).float()  # (B, K-1)

        # Compute BCE for each threshold
        # Using logits directly with BCEWithLogitsLoss
        if self.class_weights is not None:
            bce_loss = F.binary_cross_entropy_with_logits(
                logits,
                binary_targets,
                weight=self.class_weights.view(1, -1).to(device),
                reduction="none"
            )
        else:
            bce_loss = F.binary_cross_entropy_with_logits(
                logits,
                binary_targets,
                reduction="none"
            )

        # Apply importance weights per threshold
        if self.importance_weights is not None:
            bce_loss = bce_loss * self.importance_weights.view(1, -1).to(device)

        # Average over thresholds
        loss_per_sample = bce_loss.mean(dim=1)  # (B,)

        # Reduction
        if self.reduction == "mean":
            return loss_per_sample.mean()
        elif self.reduction == "sum":
            return loss_per_sample.sum()
        else:
            return loss_per_sample


def coral_predict(logits: Tensor) -> Tensor:
    """
    Convert CORAL cumulative logits to predicted ordinal class.

    Args:
        logits: Cumulative logits of shape (B, num_classes - 1).

    Returns:
        Predicted class indices of shape (B,).
    """
    probs = torch.sigmoid(logits)  # (B, K-1)
    # Predict class as number of thresholds passed
    predicted = (probs > 0.5).sum(dim=1)  # (B,)
    return predicted


def coral_probabilities(logits: Tensor) -> Tensor:
    """
    Convert CORAL cumulative logits to class probabilities.

    Args:
        logits: Cumulative logits of shape (B, num_classes - 1).

    Returns:
        Class probabilities of shape (B, num_classes).
    """
    probs = torch.sigmoid(logits)  # P(Y > k)
    batch_size = probs.shape[0]
    device = probs.device

    # P(Y = k) = P(Y > k-1) - P(Y > k)
    # With P(Y > -1) = 1, P(Y > K-1) = 0
    ones = torch.ones(batch_size, 1, device=device)
    zeros = torch.zeros(batch_size, 1, device=device)

    cum_probs = torch.cat([ones, probs, zeros], dim=1)  # (B, K+1)
    class_probs = cum_probs[:, :-1] - cum_probs[:, 1:]  # (B, K)

    return class_probs


class OrdinalCrossEntropyLoss(nn.Module):
    """
    Standard CrossEntropyLoss for ordinal classification (treating as multi-class).

    Alternative to CORAL when ordinal structure is not strictly needed.
    """

    def __init__(
        self,
        weight: Optional[Tensor] = None,
        label_smoothing: float = 0.0,
        ignore_index: int = -100,
        reduction: str = "mean"
    ):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(
            weight=weight,
            label_smoothing=label_smoothing,
            ignore_index=ignore_index,
            reduction=reduction
        )

    def forward(self, inputs: Tensor, targets: Tensor) -> Tensor:
        return self.criterion(inputs, targets)


def get_loss_function(
    task_type: str,
    num_classes: int,
    device: torch.device,
    **kwargs
) -> nn.Module:
    """
    Factory function to get appropriate loss function.

    Args:
        task_type: 'multilabel', 'multiclass', 'ordinal', 'ordinal_coral'
        num_classes: Number of classes.
        device: Torch device.
        **kwargs: Additional arguments for loss function.

    Returns:
        Loss function module.
    """
    if task_type == "multilabel":
        pos_weights = kwargs.get("pos_weights")
        if pos_weights is not None:
            pos_weights = pos_weights.to(device)
        return MultiLabelBCELoss(
            pos_weights=pos_weights,
            label_smoothing=kwargs.get("label_smoothing", 0.0),
            ignore_index=kwargs.get("ignore_index", None)
        )

    elif task_type == "multiclass":
        alpha = kwargs.get("alpha")
        if alpha is not None:
            alpha = alpha.to(device)
        return FocalLoss(
            alpha=alpha,
            gamma=kwargs.get("gamma", 2.0),
            label_smoothing=kwargs.get("label_smoothing", 0.0)
        )

    elif task_type == "ordinal_coral":
        class_weights = kwargs.get("class_weights")
        if class_weights is not None:
            class_weights = class_weights.to(device)
        importance_weights = kwargs.get("importance_weights")
        if importance_weights is not None:
            importance_weights = importance_weights.to(device)
        return CoralOrdinalLoss(
            num_classes=num_classes,
            class_weights=class_weights,
            importance_weights=importance_weights
        )

    elif task_type == "ordinal":
        weight = kwargs.get("weight")
        if weight is not None:
            weight = weight.to(device)
        return OrdinalCrossEntropyLoss(
            weight=weight,
            label_smoothing=kwargs.get("label_smoothing", 0.0)
        )

    else:
        raise ValueError(f"Unknown task_type: {task_type}")