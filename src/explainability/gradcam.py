"""
Grad-CAM and Grad-CAM++ Explainability Engine.

Provides class activation mapping for medical imaging models.
Supports DenseNet-121, EfficientNet-B0, and other architectures.
"""

from typing import Dict, List, Optional, Tuple, Union, Callable
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.cm as cm
import matplotlib.pyplot as plt

from src.models.base_model import BaseSpecialistModel


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).

    Generates heatmaps highlighting regions important for a specific
    class prediction. Works with any CNN architecture that has
    convolutional layers accessible via hooks.
    """

    def __init__(
        self,
        model: BaseSpecialistModel,
        target_layer: Optional[nn.Module] = None,
        use_gradcam_plus: bool = False
    ):
        """
        Initialize Grad-CAM.

        Args:
            model: BaseSpecialistModel instance with get_target_layer() method.
            target_layer: Specific layer to use. If None, uses model.get_target_layer().
            use_gradcam_plus: If True, use Grad-CAM++ (weighted by higher-order gradients).
        """
        self.model = model
        self.use_gradcam_plus = use_gradcam_plus
        self.target_layer = target_layer if target_layer is not None else (model.get_target_layer() if hasattr(model, 'get_target_layer') else None)

        # Storage for hooks
        self._activations = None
        self._gradients = None
        self._hooks = []

        # Register hooks if target layer is present
        if self.target_layer is not None:
            self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward and backward hooks on target layer."""
        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._hooks.append(
            self.target_layer.register_forward_hook(forward_hook)
        )
        self._hooks.append(
            self.target_layer.register_full_backward_hook(backward_hook)
        )

    def remove_hooks(self) -> None:
        """Remove all registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    def __call__(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, any]:
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: Input image tensor (1, C, H, W) or (C, H, W).
            target_class: Target class index. If None, uses predicted class.
            class_names: Optional list of class names for output dict.

        Returns:
            Dictionary with:
                - 'heatmap': Normalized heatmap (H, W) as numpy array
                - 'target_class': Index of explained class
                - 'target_class_name': Name if class_names provided
                - 'raw_activations': Raw activation map before ReLU
        """
        # Ensure input tensor explicitly calls clone().detach().requires_grad_(True)
        input_tensor = input_tensor.clone().detach().requires_grad_(True)

        # Ensure batch dimension
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)

        device = input_tensor.device
        self.model.eval()

        # Forward pass
        self.model.zero_grad()

        output = self.model(input_tensor)

        # Handle multi-label vs multi-class output
        if output.dim() == 2:
            batch_size, num_classes = output.shape
        else:
            raise ValueError("Model output must be 2D (batch, classes)")

        # Select target class
        if target_class is None:
            # Use predicted class (max probability)
            target_class = output.argmax(dim=1).item()

        # Create one-hot for target class
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1.0

        # Backward pass
        output.backward(gradient=one_hot, retain_graph=True)

        # Get activations and gradients
        activations = self._activations  # (1, C, H, W)
        gradients = self._gradients      # (1, C, H, W)

        if activations is None or gradients is None:
            raise RuntimeError("Hooks did not capture activations/gradients. "
                             "Ensure target_layer is correct.")

        # Compute weights
        if self.use_gradcam_plus:
            # Grad-CAM++: weighted by second-order gradients
            weights = self._compute_gradcam_plus_weights(gradients, activations)
        else:
            # Standard Grad-CAM: global average pooling of gradients
            weights = gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination
        cam = (weights * activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)

        # ReLU to keep only positive contributions
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        # Resize to input resolution
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode='bilinear',
            align_corners=False
        )

        # Convert to numpy
        heatmap = cam.squeeze().cpu().numpy()  # (H, W)

        return {
            'heatmap': heatmap,
            'target_class': target_class,
            'target_class_name': class_names[target_class] if class_names and target_class < len(class_names) else str(target_class),
            'raw_activations': cam.squeeze().cpu().numpy()
        }

    def _compute_gradcam_plus_weights(
        self,
        gradients: torch.Tensor,
        activations: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Grad-CAM++ weights using second-order gradients.

        α_k^c = ∂²y^c/∂A_k² / (2*∂²y^c/∂A_k² + Σ_hΣ_w A_k^hw * ∂³y^c/∂A_k³)
        """
        # Global sum of activations
        sum_activations = activations.sum(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Avoid division by zero
        eps = 1e-8

        grad_sq = gradients ** 2
        grad_cu = gradients ** 3

        denom = 2 * grad_sq + sum_activations * grad_cu + eps
        alpha = grad_sq / denom

        # Weighted sum over spatial dimensions
        weights = (alpha * F.relu(gradients)).sum(dim=(2, 3), keepdim=True)

        return weights

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove_hooks()


class GradCAMMultiLabel(GradCAM):
    """
    Grad-CAM for multi-label classification.

    Generates separate heatmaps for each positive label.
    """

    def __call__(
        self,
        input_tensor: torch.Tensor,
        target_classes: Optional[List[int]] = None,
        threshold: float = 0.5,
        class_names: Optional[List[str]] = None
    ) -> List[Dict[str, any]]:
        """
        Generate heatmaps for multiple target classes.

        Args:
            input_tensor: Input image tensor.
            target_classes: List of class indices to explain.
                If None, uses all classes with probability > threshold.
            threshold: Probability threshold for auto-selection.
            class_names: Optional class names.

        Returns:
            List of heatmap dictionaries (one per target class).
        """
        input_tensor = input_tensor.clone().detach().requires_grad_(True)

        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)

        self.model.eval()
        self.model.zero_grad()

        output = self.model(input_tensor)

        # Auto-select classes above threshold
        if target_classes is None:
            probs = torch.sigmoid(output) if output.max() > 1 or output.min() < 0 else output
            target_classes = (probs[0] > threshold).nonzero(as_tuple=True)[0].tolist()

        heatmaps = []

        for cls in target_classes:
            self.model.zero_grad()

            # Create one-hot for this class
            one_hot = torch.zeros_like(output)
            one_hot[0, cls] = 1.0

            output.backward(gradient=one_hot, retain_graph=True)

            # Get activations/gradients
            activations = self._activations
            gradients = self._gradients

            if activations is None or gradients is None:
                continue

            # Compute weights
            if self.use_gradcam_plus:
                weights = self._compute_gradcam_plus_weights(gradients, activations)
            else:
                weights = gradients.mean(dim=(2, 3), keepdim=True)

            cam = (weights * activations).sum(dim=1, keepdim=True)
            cam = F.relu(cam)

            # Normalize
            cam_min, cam_max = cam.min(), cam.max()
            if cam_max > cam_min:
                cam = (cam - cam_min) / (cam_max - cam_min)

            # Resize
            cam = F.interpolate(
                cam,
                size=input_tensor.shape[2:],
                mode='bilinear',
                align_corners=False
            )

            heatmap = cam.squeeze().cpu().numpy()

            heatmaps.append({
                'heatmap': heatmap,
                'target_class': cls,
                'target_class_name': class_names[cls] if class_names and cls < len(class_names) else str(cls)
            })

        return heatmaps


def overlay_heatmap(
    image: Union[torch.Tensor, np.ndarray, Image.Image],
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: str = 'jet',
    image_range: Tuple[float, float] = (0, 1)
) -> np.ndarray:
    """
    Overlay heatmap on original image.

    Args:
        image: Original image (H, W, 3) or (3, H, W) as tensor, array, or PIL.
        heatmap: CAM heatmap (H, W) normalized to [0, 1].
        alpha: Blending factor (0 = heatmap only, 1 = image only).
        colormap: Matplotlib colormap name ('jet', 'hot', 'viridis', etc.).
        image_range: Expected range of input image (min, max).

    Returns:
        Overlaid image as numpy array (H, W, 3) in [0, 1].
    """
    # Convert image to numpy (H, W, 3) in [0, 1]
    if isinstance(image, Image.Image):
        image = np.array(image).astype(np.float32) / 255.0
    elif isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
        if image.shape[0] == 3 and image.shape[2] != 3:
            # CHW -> HWC
            image = np.transpose(image, (1, 2, 0))
    elif isinstance(image, np.ndarray):
        if image.shape[0] == 3 and image.shape[2] != 3:
            image = np.transpose(image, (1, 2, 0))

    # Normalize image to [0, 1]
    img_min, img_max = image_range
    image = (image - img_min) / (img_max - img_min)
    image = np.clip(image, 0, 1)

    # Ensure heatmap matches image size
    if heatmap.shape != image.shape[:2]:
        from skimage.transform import resize
        heatmap = resize(heatmap, image.shape[:2], preserve_range=True)

    # Apply colormap to heatmap
    cmap = plt.get_cmap(colormap)
    heatmap_colored = cmap(heatmap)[:, :, :3]  # (H, W, 3) RGB

    # Blend
    overlay = (1 - alpha) * heatmap_colored + alpha * image
    overlay = np.clip(overlay, 0, 1)

    return overlay


def save_gradcam_visualization(
    image: Union[torch.Tensor, np.ndarray, Image.Image],
    heatmap: np.ndarray,
    output_path: str,
    alpha: float = 0.5,
    colormap: str = 'jet',
    dpi: int = 150
) -> None:
    """
    Save Grad-CAM visualization to file.

    Args:
        image: Original image.
        heatmap: CAM heatmap.
        output_path: Output file path.
        alpha: Blending factor.
        colormap: Colormap name.
        dpi: Output DPI.
    """
    overlay = overlay_heatmap(image, heatmap, alpha, colormap)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Original
    if isinstance(image, torch.Tensor):
        img_np = image.detach().cpu().numpy()
        if img_np.shape[0] == 3:
            img_np = np.transpose(img_np, (1, 2, 0))
    elif isinstance(image, Image.Image):
        img_np = np.array(image) / 255.0
    else:
        img_np = image

    if img_np.max() > 1:
        img_np = img_np / 255.0

    axes[0].imshow(img_np)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # Heatmap only
    axes[1].imshow(heatmap, cmap=colormap)
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')

    # Overlay
    axes[2].imshow(overlay)
    axes[2].set_title(f'Overlay (α={alpha})')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
