"""
Breast Ultrasound Specialist Model.

Multi-class classification for breast ultrasound (Normal, Benign, Malignant)
using EfficientNet-B2 backbone.
Supports MC Dropout uncertainty estimation and Grad-CAM.
"""

from typing import Dict, Any, Optional, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.models.base_model import BaseSpecialistModel, get_efficientnet_b2_backbone


class BreastUltrasoundModel(BaseSpecialistModel):
    """
    Breast Ultrasound model for BIRADS-like classification.

    Architecture:
    - Backbone: EfficientNet-B2 (pretrained on ImageNet)
    - Head: Dropout + Linear (1408 -> num_classes)
    - Output: Softmax probabilities for multi-class classification
    """

    def __init__(
        self,
        num_classes: int = 3,
        dropout_rate: float = 0.3,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        class_names: Optional[List[str]] = None,
        **kwargs
    ):
        """
        Initialize Breast Ultrasound model.

        Args:
            num_classes: Number of ultrasound classes (default: 3).
            dropout_rate: Dropout rate for MC Dropout (default: 0.3).
            pretrained: Use ImageNet pretrained weights.
            freeze_backbone: Freeze backbone for transfer learning.
            class_names: List of ultrasound class names.
            **kwargs: Additional arguments.
        """
        default_classes = [
            "Normal",
            "Benign",
            "Malignant"
        ]
        self.class_names = class_names or default_classes

        super().__init__(
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            **kwargs
        )

    def _build_backbone(self) -> nn.Module:
        """Build EfficientNet-B2 backbone."""
        return get_efficientnet_b2_backbone(pretrained=self.pretrained)

    def _build_head(self) -> nn.Module:
        """Build classification head."""
        # EfficientNet-B2 feature size: 1408
        return nn.Sequential(
            nn.Dropout(self.dropout_rate),
            nn.Linear(1408, self.num_classes)
        )

    def get_target_layer(self) -> nn.Module:
        """
        Return the target layer for Grad-CAM.

        For EfficientNet-B2: features[8] (final MBConv block)
        """
        return self.backbone.features[8]

    def _apply_output_activation(self, logits: Tensor) -> Tensor:
        """Apply softmax for multi-class probabilities."""
        if self.num_classes == 1:
            return torch.sigmoid(logits)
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
            Probabilities tensor (B, num_classes).
        """
        features = self.backbone(x)
        logits = self.head(features)
        return self._apply_output_activation(logits)

    def get_class_names(self) -> List[str]:
        """Return list of class names."""
        return self.class_names

    def get_num_classes(self) -> int:
        """Return number of classes."""
        return self.num_classes


def create_ultrasound_model(config: Dict[str, Any]) -> BreastUltrasoundModel:
    """
    Factory function to create BreastUltrasoundModel from config.

    Args:
        config: Dictionary with model configuration.

    Returns:
        Initialized BreastUltrasoundModel.
    """
    model = BreastUltrasoundModel(
        num_classes=config.get("num_classes", 3),
        dropout_rate=config.get("dropout_rate", 0.3),
        pretrained=config.get("pretrained", True),
        freeze_backbone=config.get("freeze_backbone", False),
        class_names=config.get("class_names", None)
    )
    return model
