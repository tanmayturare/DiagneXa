"""
Chest X-Ray Specialist Model.

Multi-label classification for 8 thoracic pathologies using DenseNet-121 backbone.
Supports MC Dropout uncertainty estimation and Grad-CAM.
"""

from typing import Dict, Any, Optional, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.models.base_model import BaseSpecialistModel, get_densenet121_backbone


class ChestXrayModel(BaseSpecialistModel):
    """
    Chest X-Ray model for multi-label pathology classification.

    Architecture:
    - Backbone: DenseNet-121 (pretrained on ImageNet)
    - Head: Dropout + Linear (1024 -> num_classes)
    - Output: Sigmoid probabilities for multi-label classification
    """

    def __init__(
        self,
        num_classes: int = 8,
        dropout_rate: float = 0.3,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        class_names: Optional[List[str]] = None,
        **kwargs
    ):
        """
        Initialize Chest X-Ray model.

        Args:
            num_classes: Number of pathology classes (default: 8).
            dropout_rate: Dropout rate for MC Dropout (default: 0.3).
            pretrained: Use ImageNet pretrained weights.
            freeze_backbone: Freeze backbone for transfer learning.
            class_names: List of pathology names.
            **kwargs: Additional arguments.
        """
        # Default class names for NIH ChestX-ray14 8-class subset
        default_classes = [
            "Atelectasis",
            "Cardiomegaly",
            "Effusion",
            "Infiltration",
            "Mass",
            "Nodule",
            "Pneumonia",
            "Pneumothorax"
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
        """Build DenseNet-121 backbone."""
        return get_densenet121_backbone(pretrained=self.pretrained)

    def _build_head(self) -> nn.Module:
        """Build multi-label classification head."""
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
        """Apply sigmoid for multi-label probabilities."""
        return torch.sigmoid(logits)

    def _get_probabilities(self, logits: Tensor) -> Tensor:
        """Convert logits to probabilities via sigmoid."""
        return torch.sigmoid(logits)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass returning probabilities.

        Args:
            x: Input tensor (B, 3, H, W) - expects 3-channel input.

        Returns:
            Probabilities tensor (B, num_classes) in [0, 1].
        """
        # DenseNet expects (B, C, H, W)
        features = self.backbone(x)
        # Features are (B, 1024) after global avg pool in DenseNet
        logits = self.head(features)
        return self._apply_output_activation(logits)

    def get_class_names(self) -> List[str]:
        """Return list of pathology class names."""
        return self.class_names

    def get_num_classes(self) -> int:
        """Return number of classes."""
        return self.num_classes


class ChestXrayModelWithFeatures(ChestXrayModel):
    """
    Extended Chest X-Ray model that also returns features for analysis.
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


def create_chest_model(config: Dict[str, Any]) -> ChestXrayModel:
    """
    Factory function to create ChestXrayModel from config.

    Args:
        config: Dictionary with model configuration.

    Returns:
        Initialized ChestXrayModel.
    """
    model = ChestXrayModel(
        num_classes=config.get("num_classes", 8),
        dropout_rate=config.get("dropout_rate", 0.3),
        pretrained=config.get("pretrained", True),
        freeze_backbone=config.get("freeze_backbone", False),
        class_names=config.get("class_names", None)
    )
    return model