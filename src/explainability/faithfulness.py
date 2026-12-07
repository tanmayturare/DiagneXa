"""
Grad-CAM Faithfulness Metrics: Deletion and Insertion AUC.

Implements quantitative evaluation of explanation faithfulness using
Deletion and Insertion AUC curves as described in:
"Sanity Checks for Saliency Maps" (Adebayo et al., 2018) and
"Grad-CAM: Visual Explanations from Deep Networks" (Selvaraju et al., 2017).
"""

from typing import Dict, List, Optional, Tuple, Union, Callable
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from skimage.transform import resize
from scipy import integrate
import warnings

from src.explainability.gradcam import GradCAM, GradCAMMultiLabel
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FaithfulnessEvaluator:
    """
    Evaluates Grad-CAM explanation faithfulness using Deletion and Insertion metrics.

    Deletion Metric: Iteratively removes most important pixels (by Grad-CAM)
    and measures prediction probability drop. Lower AUC = more faithful.

    Insertion Metric: Iteratively adds most important pixels to blank image
    and measures prediction probability recovery. Higher AUC = more faithful.
    """

    def __init__(
        self,
        model: nn.Module,
        gradcam: Union[GradCAM, GradCAMMultiLabel],
        num_steps: int = 10,
        deletion_mode: str = "black",  # "black", "blur", "noise"
        insertion_mode: str = "blur",  # "blur", "noise", "mean"
        target_class: Optional[int] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize FaithfulnessEvaluator.

        Args:
            model: PyTorch model with forward() returning probabilities.
            gradcam: GradCAM or GradCAMMultiLabel instance.
            num_steps: Number of interpolation steps (default 10).
            deletion_mode: How to mask deleted pixels ("black", "blur", "noise").
            insertion_mode: How to fill inserted pixels ("blur", "noise", "mean").
            target_class: Target class index for evaluation (None = predicted class).
            device: Torch device (auto-detect if None).
        """
        self.model = model
        self.gradcam = gradcam
        self.num_steps = num_steps
        self.deletion_mode = deletion_mode
        self.insertion_mode = insertion_mode
        self.target_class = target_class
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)
        self.model.eval()

    def _get_baseline_image(
        self,
        image: np.ndarray,
        mode: str
    ) -> np.ndarray:
        """Generate baseline image for deletion/insertion."""
        if mode == "black":
            return np.zeros_like(image)
        elif mode == "blur":
            # Gaussian blur with large kernel
            from scipy.ndimage import gaussian_filter
            return gaussian_filter(image, sigma=max(image.shape[:2]) // 4)
        elif mode == "noise":
            return np.random.normal(0, 0.1, image.shape).clip(0, 1)
        elif mode == "mean":
            return np.full_like(image, image.mean())
        else:
            return np.zeros_like(image)

    def _apply_mask(
        self,
        original: np.ndarray,
        mask: np.ndarray,
        baseline: np.ndarray,
        is_deletion: bool = True
    ) -> np.ndarray:
        """
        Apply mask to blend original and baseline.

        Args:
            original: Original image (H, W, C) in [0, 1].
            mask: Binary/soft mask (H, W) in [0, 1], 1 = keep original.
            baseline: Baseline image (H, W, C).
            is_deletion: True for deletion (mask=1 keep), False for insertion.

        Returns:
            Blended image.
        """
        if is_deletion:
            # Deletion: mask=1 keeps original, mask=0 replaces with baseline
            mask_3d = mask[..., np.newaxis]
            return original * mask_3d + baseline * (1 - mask_3d)
        else:
            # Insertion: mask=1 inserts original, mask=0 keeps baseline
            mask_3d = mask[..., np.newaxis]
            return baseline * (1 - mask_3d) + original * mask_3d

    def _get_saliency_order(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get Grad-CAM heatmap and pixel importance ordering.

        Returns:
            heatmap: Normalized Grad-CAM heatmap (H, W) in [0, 1].
            order: Flattened indices sorted by importance (descending).
        """
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            pass
        elif isinstance(image, Image.Image):
            pass
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")

        if isinstance(image, (str, Path)):
            pil_image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray((image * 255).astype(np.uint8))
        else:
            pil_image = image

        # Convert PIL image to tensor for GradCAM
        if isinstance(pil_image, Image.Image):
            img_array = np.array(pil_image, dtype=np.float32) / 255.0
            img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        else:
            raise ValueError("Expected PIL Image for GradCAM")

        # Get Grad-CAM heatmap
        with torch.no_grad():
            result = self.gradcam(img_tensor)
            heatmap = result["heatmap"]

        # Normalize to [0, 1]
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

        # Resize to match image if needed
        if isinstance(image, np.ndarray):
            img_h, img_w = image.shape[:2]
        else:
            img_h, img_w = image.size[::-1] if isinstance(image, Image.Image) else image.shape[:2]

        if heatmap.shape != (img_h, img_w):
            heatmap = resize(heatmap, (img_h, img_w), preserve_range=True)

        # Get pixel importance order (flattened indices sorted by heatmap value)
        flat_heatmap = heatmap.flatten()
        order = np.argsort(flat_heatmap)[::-1]  # Descending order

        return heatmap, order

    def evaluate_deletion(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        target_class: Optional[int] = None,
        verbose: bool = False
    ) -> Dict[str, Union[float, List[float], np.ndarray]]:
        """
        Compute Deletion Metric (Area Under Deletion Curve).

        Lower AUC = higher faithfulness (probability drops quickly when
        important pixels are removed).

        Args:
            image: Input image.
            target_class: Target class index (None = predicted class).
            verbose: Print progress.

        Returns:
            Dictionary with 'auc', 'probabilities', 'steps', 'heatmap'.
        """
        # Prepare image
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            pass
        elif isinstance(image, Image.Image):
            pass
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")

        if isinstance(image, Image.Image):
            original = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
        else:
            original = np.array(image, dtype=np.float32)

        if original.max() > 1.0:
            original = original / 255.0

        # Get target class
        if target_class is None:
            # Use predicted class from model
            with torch.no_grad():
                input_tensor = torch.from_numpy(original).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
                probs = self.model(input_tensor)
                target_class = probs.argmax(dim=1).item()

        # Get saliency order
        heatmap, order = self._get_saliency_order(original, target_class)
        h, w, c = original.shape
        n_pixels = h * w
        step_size = n_pixels // self.num_steps

        # Baseline image
        baseline = self._get_baseline_image(original, self.deletion_mode)

        # Track probabilities
        probs = []
        steps = []

        # Initial probability (no deletion)
        with torch.no_grad():
            input_tensor = torch.from_numpy(original).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
            probs_init = self.model(input_tensor)
            if len(probs_init.shape) == 2:
                prob = probs_init[0].max().item() if self.target_class is None else probs_init[0, self.target_class].item()
            else:
                prob = probs_init[0].item()
            probs.append(prob)
            steps.append(0)

        # Iterative deletion
        mask = np.ones((original.shape[0], original.shape[1]), dtype=np.float32)

        for step in range(1, self.num_steps + 1):
            # Remove top-k% pixels
            k = min(step * step_size, len(order))
            pixels_to_remove = order[:k]
            mask.flat[pixels_to_remove] = 0

            # Apply mask
            perturbed = self._apply_mask(original, mask, self._get_baseline_image(original, self.deletion_mode), is_deletion=True)

            # Get probability
            with torch.no_grad():
                input_tensor = torch.from_numpy(perturbed).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
                probs_tensor = self.model(input_tensor)
                if len(probs_tensor.shape) == 2:
                    prob = probs_tensor[0].max().item() if self.target_class is None else probs_tensor[0, self.target_class].item()
                else:
                    prob = probs_tensor[0].item()

            probs.append(prob)
            steps.append(step / self.num_steps)

            if verbose:
                logger.info(f"Deletion step {step}/{self.num_steps}: prob={prob:.4f}")

        # Compute AUC (lower is better for deletion)
        auc = integrate.trapz(probs, steps)

        return {
            "auc": float(auc),
            "probabilities": probs,
            "steps": steps,
            "heatmap": heatmap,
            "target_class": target_class
        }

    def evaluate_insertion(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        target_class: Optional[int] = None,
        verbose: bool = False
    ) -> Dict[str, Union[float, List[float], np.ndarray]]:
        """
        Compute Insertion Metric (Area Under Insertion Curve).

        Higher AUC = higher faithfulness (probability recovers quickly when
        important pixels are added back).

        Args:
            image: Input image.
            target_class: Target class index (None = predicted class).
            verbose: Print progress.

        Returns:
            Dictionary with 'auc', 'probabilities', 'steps', 'heatmap'.
        """
        # Prepare image
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            pass
        elif isinstance(image, Image.Image):
            pass
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")

        if isinstance(image, Image.Image):
            original = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
        else:
            original = np.array(image, dtype=np.float32)

        if original.max() > 1.0:
            original = original / 255.0

        # Get target class
        if target_class is None:
            with torch.no_grad():
                input_tensor = torch.from_numpy(original).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
                probs = self.model(input_tensor)
                target_class = probs.argmax(dim=1).item()

        # Get saliency order
        heatmap, order = self._get_saliency_order(original, target_class)
        h, w, c = original.shape
        n_pixels = h * w
        step_size = n_pixels // self.num_steps

        # Baseline image
        baseline = self._get_baseline_image(original, self.insertion_mode)

        # Track probabilities
        probs = []
        steps = []

        # Initial probability (no insertion - baseline)
        with torch.no_grad():
            input_tensor = torch.from_numpy(baseline).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
            probs_init = self.model(input_tensor)
            prob = probs_init[0].max().item()
            probs.append(prob)
            steps.append(0)

        # Iterative insertion
        mask = np.zeros((original.shape[0], original.shape[1]), dtype=np.float32)

        for step in range(1, self.num_steps + 1):
            # Add top-k% pixels
            k = min(step * (len(order) // self.num_steps), len(order))
            pixels_to_add = order[:k]
            mask.flat[pixels_to_add] = 1

            # Apply mask
            perturbed = self._apply_mask(original, mask, self._get_baseline_image(original, self.insertion_mode), is_deletion=False)

            # Get probability
            with torch.no_grad():
                input_tensor = torch.from_numpy(perturbed).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
                probs_tensor = self.model(input_tensor)
                prob = probs_tensor[0].max().item()

            probs.append(prob)
            steps.append(step / self.num_steps)

        # Compute AUC (higher is better for insertion)
        auc = integrate.trapz(probs, steps)

        return {
            "auc": float(auc),
            "probabilities": probs,
            "steps": steps,
            "heatmap": heatmap,
            "target_class": target_class
        }

    def evaluate_both(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        target_class: Optional[int] = None,
        verbose: bool = False
    ) -> Dict[str, any]:
        """
        Compute both Deletion and Insertion metrics.

        Returns:
            Dictionary with 'deletion' and 'insertion' results.
        """
        deletion = self.evaluate_deletion(image, target_class, verbose)
        insertion = self.evaluate_insertion(image, target_class, verbose)

        # Faithfulness score: insertion AUC - deletion AUC (higher = more faithful)
        faithfulness = insertion["auc"] - deletion["auc"]

        return {
            "deletion": deletion,
            "insertion": insertion,
            "faithfulness_score": float(faithfulness),
            "target_class": deletion["target_class"]
        }


class FaithfulnessEvaluatorBatch:
    """
    Batch evaluation of faithfulness metrics for multiple images.
    """

    def __init__(
        self,
        model: nn.Module,
        gradcam: Union[GradCAM, GradCAMMultiLabel],
        num_steps: int = 10,
        deletion_mode: str = "black",
        insertion_mode: str = "blur",
        device: Optional[torch.device] = None,
    ):
        self.evaluator = FaithfulnessEvaluator(
            model, gradcam, num_steps, "black", "blur", None, device
        )
        self.evaluator.deletion_mode = deletion_mode
        self.evaluator.insertion_mode = insertion_mode

    def evaluate_dataset(
        self,
        images: List[Union[str, Path, np.ndarray, Image.Image]],
        target_classes: Optional[List[int]] = None,
        verbose: bool = False
    ) -> List[Dict]:
        """Evaluate faithfulness for a batch of images."""
        results = []
        for i, image in enumerate(images):
            target = target_classes[i] if target_classes else None
            result = self.evaluator.evaluate_both(image, target, verbose)
            result["image_index"] = i
            results.append(result)
        return results

    def summarize_results(self, results: List[Dict]) -> Dict[str, float]:
        """Compute aggregate statistics."""
        deletion_aucs = [r["deletion"]["auc"] for r in results]
        insertion_aucs = [r["insertion"]["auc"] for r in results]
        faithfulness_scores = [r["faithfulness_score"] for r in results]

        return {
            "mean_deletion_auc": float(np.mean(deletion_aucs)),
            "std_deletion_auc": float(np.std(deletion_aucs)),
            "mean_insertion_auc": float(np.mean(insertion_aucs)),
            "std_insertion_auc": float(np.std(insertion_aucs)),
            "mean_faithfulness": float(np.mean(faithfulness_scores)),
            "std_faithfulness": float(np.std(faithfulness_scores)),
            "n_samples": len(results)
        }