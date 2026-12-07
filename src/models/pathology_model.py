"""
Histopathology Specialist Model.

Binary or multi-class tissue classification (e.g., Normal vs. Cancer,
or multi-class cancer subtypes) using DenseNet-121 backbone.
Supports MC Dropout uncertainty estimation and Grad-CAM.
"""

from typing import Dict, Any, Optional, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.models.base_model import BaseSpecialistModel, get_densenet121_backbone


class PathologyModel(BaseSpecialistModel):
    """
    Histopathology model for tissue classification.

    Architecture:
    - Backbone: DenseNet-121 (pretrained on ImageNet)
    - Head: Dropout + Linear (1024 -> num_classes)
    - Output: Softmax (multi-class) or Sigmoid (binary) probabilities
    """

    def __init__(
        self,
        num_classes: int = 2,
        dropout_rate: float = 0.3,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        class_names: Optional[List[str]] = None,
        **kwargs
    ):
        """
        Initialize Histopathology model.

        Args:
            num_classes: Number of tissue classes (default: 2 for binary).
            dropout_rate: Dropout rate for MC Dropout (default: 0.3).
            pretrained: Use ImageNet pretrained weights.
            freeze_backbone: Freeze backbone for transfer learning.
            class_names: List of class names.
            **kwargs: Additional arguments.
        """
        default_classes = ["Normal", "Cancer"]
        self.class_names = class_names or default_classes

        super().__init__(
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            **kwargs
        )

    def _build_backbone(self) -> nn.Module:
        """Build DenseNet-121 backbone."""
        return get_densenet121_backbone(pretrained=self.pretrained)

    def _build_head(self) -> nn.Module:
        """Build classification head."""
        # DenseNet-121 feature size: 1024
        return nn.Sequential(
            nn.Dropout(self.dropout_rate),
            nn.Linear(1024, self.num_classes)
        )

    def get_target_layer(self) -> nn.Module:
        """
        Return the final convolutional layer for Grad-CAM.

        For DenseNet-121: features.denseblock4.denselayer16.conv2
        """
        return self.backbone.features.denseblock4.denselayer16.conv2

    def _apply_output_activation(self, logits: Tensor) -> Tensor:
        """Apply output activation based on class count."""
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


def create_pathology_model(config: Dict[str, Any]) -> PathologyModel:
    """
    Factory function to create PathologyModel from config.

    Args:
        config: Dictionary with model configuration.

    Returns:
        Initialized PathologyModel.
    """
    model = PathologyModel(
        num_classes=config.get("num_classes", 2),
        dropout_rate=config.get("dropout_rate", 0.3),
        pretrained=config.get("pretrained", True),
        freeze_backbone=config.get("freeze_backbone", False),
        class_names=config.get("class_names", None)
    )
    return model
