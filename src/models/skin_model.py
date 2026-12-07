"""
Skin Lesion Specialist Model.

Multi-class classification for 7 skin lesion types using EfficientNet-B0 backbone.
Supports MC Dropout uncertainty estimation and Grad-CAM.
"""

from typing import Dict, Any, Optional, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from src.models.base_model import BaseSpecialistModel, get_efficientnet_b0_backbone


class SkinLesionModel(BaseSpecialistModel):
    """
    Skin Lesion model for multi-class classification.

    Architecture:
    - Backbone: EfficientNet-B0 (pretrained on ImageNet)
    - Head: Dropout + Linear (1280 -> num_classes)
    - Output: Softmax probabilities for multi-class classification
    """

    def __init__(
        self,
        num_classes: int = 7,
        dropout_rate: float = 0.4,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        class_names: Optional[List[str]] = None,
        **kwargs
    ):
        """
        Initialize Skin Lesion model.

        Args:
            num_classes: Number of lesion classes (default: 7).
            dropout_rate: Dropout rate for MC Dropout (default: 0.4).
            pretrained: Use ImageNet pretrained weights.
            freeze_backbone: Freeze backbone for transfer learning.
            class_names: List of lesion type names.
            **kwargs: Additional arguments.
        """
        # Default class names for HAM10000 / ISIC
        default_classes = [
            "mel",      # Melanoma
            "nv",       # Melanocytic nevus
            "bcc",      # Basal cell carcinoma
            "akiec",    # Actinic keratosis
            "bkl",      # Benign keratosis
            "df",       # Dermatofibroma
            "vasc"      # Vascular lesions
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
        """Build EfficientNet-B0 backbone."""
        return get_efficientnet_b0_backbone(pretrained=self.pretrained)

    def _build_head(self) -> nn.Module:
        """Build multi-class classification head."""
        # EfficientNet-B0 feature size: 1280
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
        """Apply softmax for multi-class probabilities."""
        return F.softmax(logits, dim=1)

    def _get_probabilities(self, logits: Tensor) -> Tensor:
        """Convert logits to probabilities via softmax."""
        return F.softmax(logits, dim=1)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass returning probabilities.

        Args:
            x: Input tensor (B, 3, H, W).

        Returns:
            Probabilities tensor (B, num_classes) in [0, 1] summing to 1.
        """
        features = self.backbone(x)
        # Features are (B, 1280) after global avg pool in EfficientNet
        logits = self.head(features)
        return self._apply_output_activation(logits)

    def get_class_names(self) -> List[str]:
        """Return list of lesion class names."""
        return self.class_names

    def get_num_classes(self) -> int:
        """Return number of classes."""
        return self.num_classes


class SkinLesionModelWithFeatures(SkinLesionModel):
    """
    Extended Skin Lesion model that also returns features for analysis.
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


def create_skin_model(config: Dict[str, Any]) -> SkinLesionModel:
    """
    Factory function to create SkinLesionModel from config.

    Args:
        config: Dictionary with model configuration.

    Returns:
        Initialized SkinLesionModel.
    """
    model = SkinLesionModel(
        num_classes=config.get("num_classes", 7),
        dropout_rate=config.get("dropout_rate", 0.4),
        pretrained=config.get("pretrained", True),
        freeze_backbone=config.get("freeze_backbone", False),
        class_names=config.get("class_names", None)
    )
    return model