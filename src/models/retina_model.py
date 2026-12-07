"""
Retinal DR Specialist Model.

Ordinal severity grading (5 levels) using EfficientNet-B0 backbone.
Supports both standard classification and CORAL ordinal regression.
"""

from typing import Dict, Any, Optional, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.models.base_model import BaseSpecialistModel, get_efficientnet_b0_backbone


class RetinaDRModel(BaseSpecialistModel):
    """
    Retinal DR model for ordinal severity grading.

    Architecture:
    - Backbone: EfficientNet-B0 (pretrained on ImageNet)
    - Head: Dropout + Linear (1280 -> num_classes) for standard classification
    - Optional CORAL head: Dropout + Linear (1280 -> num_classes - 1) for ordinal regression

    Output modes:
    - Standard: 5-class softmax probabilities
    - Ordinal (CORAL): 4 cumulative logits -> ordinal probabilities
    """

    def __init__(
        self,
        num_classes: int = 5,
        dropout_rate: float = 0.3,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        class_names: Optional[List[str]] = None,
        use_ordinal: bool = False,
        **kwargs
    ):
        """
        Initialize Retinal DR model.

        Args:
            num_classes: Number of severity levels (default: 5).
            dropout_rate: Dropout rate for MC Dropout (default: 0.3).
            pretrained: Use ImageNet pretrained weights.
            freeze_backbone: Freeze backbone for transfer learning.
            class_names: List of severity level names.
            use_ordinal: Use CORAL ordinal regression head.
            **kwargs: Additional arguments.
        """
        # Default class names for DR severity
        default_classes = [
            "No_DR",
            "Mild",
            "Moderate",
            "Severe",
            "Proliferative_DR"
        ]
        self.class_names = class_names or default_classes
        self.use_ordinal = use_ordinal

        super().__init__(
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            **kwargs
        )

    def _build_backbone(self) -> nn.Module:
        """Build EfficientNet-B0 backbone."""
        return get_efficientnet_b0_backbone(pretrained=self.pretrained)

    def _build_head(self) -> nn.Module:
        """Build classification or ordinal head."""
        if self.use_ordinal:
            # CORAL: num_classes - 1 binary classifiers for cumulative probabilities
            return nn.Sequential(
                nn.Dropout(self.dropout_rate),
                nn.Linear(1280, self.num_classes - 1)
            )
        else:
            # Standard classification
            return nn.Sequential(
                nn.Dropout(self.dropout_rate),
                nn.Linear(1280, self.num_classes)
            )

    def get_target_layer(self) -> nn.Module:
        """
        Return the target layer for Grad-CAM.

        For EfficientNet-B0: features[8] (final MBConv block)
        """
        return self.backbone.features[8]

    def _apply_output_activation(self, logits: Tensor) -> Tensor:
        """Apply appropriate activation based on mode."""
        if self.use_ordinal:
            # CORAL: sigmoid for cumulative probabilities
            return torch.sigmoid(logits)
        else:
            # Standard: softmax
            return F.softmax(logits, dim=1)

    def _get_probabilities(self, logits: Tensor) -> Tensor:
        """Convert logits to probabilities."""
        return self._apply_output_activation(logits)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass returning probabilities.

        Args:
            x: Input tensor (B, 3, H, W).

        Returns:
            If ordinal: cumulative probabilities (B, num_classes - 1)
            If standard: class probabilities (B, num_classes)
        """
        features = self.backbone(x)
        logits = self.head(features)
        return self._apply_output_activation(logits)

    def get_coral_probabilities(self, cumulative_logits: Tensor, apply_sigmoid: bool = True) -> Tensor:
        """
        Convert CORAL cumulative logits to class probabilities.

        Args:
            cumulative_logits: Tensor of shape (B, num_classes - 1) with logits or probabilities.
            apply_sigmoid: If True, apply sigmoid to convert logits to probabilities.

        Returns:
            Class probabilities (B, num_classes).
        """
        # Convert logits to cumulative probabilities
        if apply_sigmoid:
            cum_probs = torch.sigmoid(cumulative_logits)
        else:
            cum_probs = cumulative_logits

        # Class probabilities: P(Y = k) = P(Y > k-1) - P(Y > k)
        # With P(Y > -1) = 1 and P(Y > K-1) = 0
        batch_size = cum_probs.shape[0]
        device = cum_probs.device

        ones = torch.ones(batch_size, 1, device=device)
        zeros = torch.zeros(batch_size, 1, device=device)

        cum_probs = torch.cat([ones, cum_probs, zeros], dim=1)  # (B, K+1)

        class_probs = cum_probs[:, :-1] - cum_probs[:, 1:]  # (B, K)

        # Clamp for numerical stability
        class_probs = class_probs.clamp(0, 1)

        # Renormalize to ensure sum = 1
        class_probs = class_probs / class_probs.sum(dim=1, keepdim=True).clamp(min=1e-8)

        return class_probs

    def predict_ordinal(self, x: Tensor) -> Dict[str, Tensor]:
        """
        Predict ordinal severity with probabilities.

        Args:
            x: Input tensor.

        Returns:
            Dict with:
                - cumulative_probs: (B, num_classes - 1)
                - class_probs: (B, num_classes)
                - predicted_class: (B,) - argmax of class_probs
        """
        self.eval()
        with torch.no_grad():
            cumulative_logits = self.head(self.backbone(x))
            cumulative_probs = torch.sigmoid(cumulative_logits)
            class_probs = self.get_coral_probabilities(cumulative_probs)
            predicted_class = class_probs.argmax(dim=1)

        return {
            "cumulative_probs": cumulative_probs,
            "class_probs": class_probs,
            "predicted_class": predicted_class
        }

    def get_class_names(self) -> List[str]:
        """Return list of severity class names."""
        return self.class_names

    def get_num_classes(self) -> int:
        """Return number of classes."""
        return self.num_classes

    def is_ordinal_mode(self) -> bool:
        """Check if using ordinal (CORAL) mode."""
        return self.use_ordinal


class RetinaDRModelWithFeatures(RetinaDRModel):
    """
    Extended Retina DR model that also returns features for analysis.
    """

    def forward(self, x: Tensor, return_features: bool = False) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Forward pass with optional feature return.

        Args:
            x: Input tensor.
            return_features: If True, also return backbone features.

        Returns:
            Tuple of (probabilities, features) if return_features, else probabilities.
        """
        features = self.backbone(x)
        logits = self.head(features)
        probs = self._apply_output_activation(logits)

        if return_features:
            return probs, features
        return probs


def create_retina_model(config: Dict[str, Any]) -> RetinaDRModel:
    """
    Factory function to create RetinaDRModel from config.

    Args:
        config: Dictionary with model configuration.

    Returns:
        Initialized RetinaDRModel.
    """
    model = RetinaDRModel(
        num_classes=config.get("num_classes", 5),
        dropout_rate=config.get("dropout_rate", 0.3),
        pretrained=config.get("pretrained", True),
        freeze_backbone=config.get("freeze_backbone", False),
        class_names=config.get("class_names", None),
        use_ordinal=config.get("use_ordinal", False)
    )
    return model