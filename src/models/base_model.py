"""
Base specialist model with MC Dropout uncertainty estimation.

Provides common functionality for all specialist models including:
- Backbone freezing/unfreezing for memory-efficient transfer learning
- Monte Carlo Dropout for uncertainty estimation
- Grad-CAM target layer identification
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class BaseSpecialistModel(nn.Module, ABC):
    """
    Abstract base class for specialist models.

    Features:
    - Memory-efficient backbone freezing for transfer learning
    - Monte Carlo Dropout uncertainty estimation
    - Grad-CAM compatible target layer identification
    """

    def __init__(
        self,
        num_classes: int,
        dropout_rate: float = 0.3,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        **kwargs
    ):
        """
        Initialize base specialist model.

        Args:
            num_classes: Number of output classes.
            dropout_rate: Dropout rate for MC Dropout head.
            pretrained: Whether to use pretrained backbone.
            freeze_backbone: Whether to freeze backbone initially.
            **kwargs: Additional modality-specific arguments.
        """
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.pretrained = pretrained
        self._backbone_frozen = freeze_backbone

        # Build model architecture
        self.backbone = self._build_backbone()
        self.head = self._build_head()

        if freeze_backbone:
            self.freeze_backbone()

    @abstractmethod
    def _build_backbone(self) -> nn.Module:
        """Build and return the backbone feature extractor."""
        pass

    @abstractmethod
    def _build_head(self) -> nn.Module:
        """Build and return the classification head."""
        pass

    @abstractmethod
    def get_target_layer(self) -> nn.Module:
        """
        Return the target layer for Grad-CAM.

        Returns:
            The final convolutional layer (or feature map) for Grad-CAM hooks.
        """
        pass

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters for memory-efficient transfer learning."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self._backbone_frozen = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        self._backbone_frozen = False

    def freeze_backbone_partial(self, num_unfrozen_blocks: int = 1) -> None:
        """
        Partially unfreeze backbone (last N blocks).

        Args:
            num_unfrozen_blocks: Number of last blocks to unfreeze.
        """
        self.freeze_backbone()

        # Try to unfreeze last blocks based on common architectures
        if hasattr(self.backbone, 'features'):
            # DenseNet style
            blocks = list(self.backbone.features.children())
            for block in blocks[-num_unfrozen_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True
        elif hasattr(self.backbone, 'layer4'):
            # ResNet style
            for param in self.backbone.layer4.parameters():
                param.requires_grad = True
        elif hasattr(self.backbone, 'blocks'):
            # EfficientNet style
            for block in self.backbone.blocks[-num_unfrozen_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True

    def is_backbone_frozen(self) -> bool:
        """Check if backbone is currently frozen."""
        return self._backbone_frozen

    def get_trainable_params_count(self) -> int:
        """Get count of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params_count(self) -> int:
        """Get total parameter count."""
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: Tensor) -> Tensor:
        """
        Standard forward pass.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Logits or probabilities depending on implementation.
        """
        features = self.backbone(x)
        logits = self.head(features)
        return self._apply_output_activation(logits)

    @abstractmethod
    def _apply_output_activation(self, logits: Tensor) -> Tensor:
        """Apply task-specific output activation."""
        pass

    def enable_dropout(self) -> None:
        """Enable dropout layers for MC Dropout inference."""
        for module in self.modules():
            if isinstance(module, nn.Dropout) or isinstance(module, nn.Dropout2d) or isinstance(module, nn.Dropout3d):
                module.train()

    def disable_dropout(self) -> None:
        """Disable dropout layers (standard eval mode)."""
        for module in self.modules():
            if isinstance(module, nn.Dropout) or isinstance(module, nn.Dropout2d) or isinstance(module, nn.Dropout3d):
                module.eval()

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        x: Tensor,
        n_samples: int = 10,
        return_all: bool = False
    ) -> Dict[str, Any]:
        """
        Monte Carlo Dropout uncertainty estimation.

        Runs `n_samples` forward passes with dropout enabled,
        computes predictive mean, variance, and entropy.

        Args:
            x: Input tensor of shape (B, C, H, W).
            n_samples: Number of MC samples (default: 10).
            return_all: If True, return all sample predictions.

        Returns:
            Dictionary containing:
                - mean_probs: Mean probabilities (B, num_classes)
                - epistemic_uncertainty: Predictive entropy (B,)
                - aleatoric_uncertainty: Mean variance across classes (B,)
                - confidence_score: 1 - normalized entropy (B,)
                - all_samples: (B, n_samples, num_classes) if return_all=True
        """
        self.eval()
        self.enable_dropout()

        device = x.device
        batch_size = x.shape[0]

        # Collect all samples
        all_probs = torch.zeros(n_samples, batch_size, self.num_classes, device=device)

        for i in range(n_samples):
            logits = self.forward(x)
            probs = self._get_probabilities(logits)
            all_probs[i] = probs

        self.disable_dropout()

        # Compute statistics
        mean_probs = all_probs.mean(dim=0)  # (B, num_classes)
        prob_variance = all_probs.var(dim=0)  # (B, num_classes)

        # Epistemic uncertainty: predictive entropy
        # H = -sum(p * log(p))
        eps = 1e-8
        mean_probs_clamped = mean_probs.clamp(eps, 1 - eps)
        predictive_entropy = -(mean_probs_clamped * mean_probs_clamped.log()).sum(dim=1)  # (B,)

        # Normalize entropy to [0, 1] - clamp to ensure bounds
        max_entropy = torch.log(torch.tensor(self.num_classes, dtype=torch.float, device=device))
        normalized_entropy = (predictive_entropy / max_entropy).clamp(0, 1)

        # Aleatoric uncertainty: mean variance
        aleatoric = prob_variance.mean(dim=1)  # (B,)

        # Confidence score: 1 - normalized entropy
        confidence_score = 1.0 - normalized_entropy

        result = {
            "mean_probs": mean_probs,
            "epistemic_uncertainty": normalized_entropy,
            "aleatoric_uncertainty": aleatoric,
            "confidence_score": confidence_score,
            "predictive_entropy": predictive_entropy,
            "prob_variance": prob_variance,
        }

        if return_all:
            result["all_samples"] = all_probs.permute(1, 0, 2)  # (B, n_samples, num_classes)

        return result

    @abstractmethod
    def _get_probabilities(self, logits: Tensor) -> Tensor:
        """Convert logits to probabilities (sigmoid for multi-label, softmax for multi-class)."""
        pass


def get_densenet121_backbone(pretrained: bool = True) -> nn.Module:
    """Get DenseNet-121 backbone without classifier."""
    from torchvision.models import densenet121, DenseNet121_Weights

    weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = densenet121(weights=weights)

    # Remove classifier
    model.classifier = nn.Identity()
    return model


def get_efficientnet_b0_backbone(pretrained: bool = True) -> nn.Module:
    """Get EfficientNet-B0 backbone without classifier."""
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    # Remove classifier
    model.classifier = nn.Identity()
    return model


def get_efficientnet_b2_backbone(pretrained: bool = True) -> nn.Module:
    """Get EfficientNet-B2 backbone without classifier."""
    from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights

    weights = EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b2(weights=weights)

    # Remove classifier
    model.classifier = nn.Identity()
    return model


def get_densenet169_backbone(pretrained: bool = True) -> nn.Module:
    """Get DenseNet-169 backbone without classifier."""
    from torchvision.models import densenet169, DenseNet169_Weights

    weights = DenseNet169_Weights.IMAGENET1K_V1 if pretrained else None
    model = densenet169(weights=weights)

    # Remove classifier
    model.classifier = nn.Identity()
    return model


def get_resnet50_backbone(pretrained: bool = True) -> nn.Module:
    """Get ResNet-50 backbone without classifier."""
    from torchvision.models import resnet50, ResNet50_Weights

    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)

    # Remove FC layer
    model.fc = nn.Identity()
    return model