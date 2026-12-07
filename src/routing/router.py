"""
Central Model Routing Engine for Diagnexa 2.0.

Routes inference requests to the appropriate specialist model based on modality,
with safety validation, uncertainty estimation, OOD detection, and explainability.
"""

from typing import Dict, List, Optional, Union, Any, Tuple
from pathlib import Path
import warnings
import base64
import io

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from io import BytesIO
from skimage.transform import resize

from src.data.validation.image_validator import ImageValidator
from src.inference.ood_detector import OODDetector, OODMethod, create_ood_detector
from src.routing.modality_verifier import ZeroShotModalityVerifier
from src.explainability.gradcam import GradCAM, GradCAMMultiLabel, overlay_heatmap
from src.utils.reproducibility import get_device
from src.utils.logger import get_logger
from src.models.model_factory import create_model

logger = get_logger(__name__)


class RoutingResult:
    """Container for routing results."""

    def __init__(
        self,
        modality: str,
        is_valid: bool,
        error_reason: Optional[str] = None,
        predictions: Optional[Dict] = None,
        uncertainty: Optional[Dict] = None,
        ood_result: Optional[Any] = None,
        gradcam: Optional[List[Dict]] = None,
        metadata: Optional[Dict] = None
    ):
        self.modality = modality
        self.is_valid = is_valid
        self.error_reason = error_reason
        self.predictions = predictions or {}
        self.uncertainty = uncertainty or {}
        self.ood_result = ood_result
        self.gradcam = gradcam or []
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert to serializable dictionary."""
        result = {
            "modality": self.modality,
            "is_valid": self.is_valid,
            "error_reason": self.error_reason,
            "predictions": self.predictions,
            "uncertainty": self.uncertainty,
            "gradcam": self.gradcam,
            "metadata": self.metadata
        }
        if self.ood_result:
            result["ood_result"] = {
                "is_ood": self.ood_result.is_ood,
                "score": self.ood_result.score,
                "threshold": self.ood_result.threshold,
                "method": self.ood_result.method,
                "confidence": self.ood_result.confidence,
                "details": self.ood_result.details
            }
        return result


class ModelRouter:
    """
    Central router for multi-modality medical imaging inference.

    Coordinates:
    - Input validation via ImageValidator
    - Specialist model loading and inference
    - Uncertainty estimation (MC Dropout)
    - Out-of-distribution detection
    - Explainability (Grad-CAM/Grad-CAM++)
    - Zero-shot modality verification (BiomedCLIP)
    """

    MODALITY_CONFIGS = {
        "chest": {
            "task_type": "multilabel",
            "num_classes": 8,
            "architecture": "densenet121",
            "class_names": [
                "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
                "Mass", "Nodule", "Pneumonia", "Pneumothorax"
            ],
            "input_size": (224, 224),
            "default_checkpoint": "models/checkpoints/chest_best.pt"
        },
        "skin": {
            "task_type": "multiclass",
            "num_classes": 7,
            "architecture": "efficientnet_b0",
            "class_names": ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"],
            "input_size": (224, 224),
            "default_checkpoint": "models/checkpoints/skin_best.pt"
        },
        "retina": {
            "task_type": "ordinal",
            "num_classes": 5,
            "architecture": "efficientnet_b0",
            "class_names": ["No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR"],
            "input_size": (256, 256),
            "default_checkpoint": "models/checkpoints/retina_best.pt"
        },
        "brain": {
            "task_type": "multiclass",
            "num_classes": 3,
            "architecture": "efficientnet_b2",
            "class_names": ["Normal", "Tumor", "Stroke"],
            "input_size": (224, 224),
            "default_checkpoint": "models/checkpoints/brain_best.pt"
        },
        "bone": {
            "task_type": "multiclass",
            "num_classes": 2,
            "architecture": "densenet169",
            "class_names": ["Normal", "Abnormal"],
            "input_size": (224, 224),
            "default_checkpoint": "models/checkpoints/bone_best.pt"
        },
        "ultrasound": {
            "task_type": "multiclass",
            "num_classes": 3,
            "architecture": "efficientnet_b2",
            "class_names": ["Normal", "Benign", "Malignant"],
            "input_size": (224, 224),
            "default_checkpoint": "models/checkpoints/ultrasound_best.pt"
        },
        "pathology": {
            "task_type": "multiclass",
            "num_classes": 2,
            "architecture": "densenet121",
            "class_names": ["Normal", "Cancer"],
            "input_size": (224, 224),
            "default_checkpoint": "models/checkpoints/pathology_best.pt"
        }
    }

    def _is_default_ood_threshold(self, ood_threshold: Optional[float]) -> float:
        """Get the effective OOD threshold, using modality default if None."""
        if ood_threshold is not None:
            return ood_threshold
        # Default thresholds per modality
        defaults = {"chest": 0.3, "skin": 0.5, "retina": 0.4, "brain": 0.5, "bone": 0.5, "ultrasound": 0.5, "pathology": 0.5}
        return defaults.get(self.current_modality, 0.5)

    def __init__(
        self,
        checkpoint_dir: str = "models/checkpoints",
        device: Optional[torch.device] = None,
        mc_samples: int = 10,
        ood_method: str = "auto",
        ood_threshold: Optional[float] = None,
        enable_gradcam: bool = True,
        gradcam_plus: bool = False,
        verify_modality: bool = True,
        validator_config: Optional[Dict] = None
    ):
        """
        Initialize ModelRouter.

        Args:
            checkpoint_dir: Directory containing model checkpoints.
            device: Target device (auto-detect if None).
            mc_samples: Number of MC Dropout samples for uncertainty.
            ood_method: OOD detection method ("auto", "max_sigmoid", "max_softmax", "entropy", "mutual_info", "energy").
            ood_threshold: Custom OOD threshold (None = modality default).
            enable_gradcam: Whether to generate Grad-CAM heatmaps.
            gradcam_plus: Use Grad-CAM++ instead of standard Grad-CAM.
            verify_modality: Whether to run zero-shot modality verification before inference.
            validator_config: Custom ImageValidator configuration.
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.mc_samples = mc_samples
        self.ood_method = ood_method
        self.ood_threshold = ood_threshold
        self.enable_gradcam = enable_gradcam
        self.gradcam_plus = gradcam_plus
        self.verify_modality = verify_modality

        # Device
        if device is None:
            device_str, _, _ = get_device()
            self.device = torch.device(device_str)
        else:
            self.device = device

        # Image validator
        validator_cfg = validator_config or {}
        self.validator = ImageValidator(**validator_cfg)

        # Initialize modality verifier
        if verify_modality:
            self.modality_verifier = ZeroShotModalityVerifier()
        else:
            self.modality_verifier = None

        # Model cache
        self._models: Dict[str, Tuple[nn.Module, Dict]] = {}
        self._ood_detectors: Dict[str, OODDetector] = {}
        self._gradcam_instances: Dict[str, Union[GradCAM, GradCAMMultiLabel]] = {}

        logger.info(f"ModelRouter initialized on {self.device} with modality verification: {verify_modality}")

    def _get_model_config(self, modality: str) -> Dict:
        """Get configuration for modality."""
        if modality not in self.MODALITY_CONFIGS:
            raise ValueError(f"Unknown modality: {modality}. Supported: {list(self.MODALITY_CONFIGS.keys())}")
        return self.MODALITY_CONFIGS[modality]

    def _load_model(self, modality: str, checkpoint_path: Optional[str] = None) -> nn.Module:
        """Load specialist model for modality."""
        cache_key = f"{modality}_{checkpoint_path or 'default'}"

        if cache_key in self._models:
            return self._models[cache_key][0]

        config = self._get_model_config(modality)

        # Determine checkpoint path
        if checkpoint_path is None:
            checkpoint_path = self.checkpoint_dir / config["default_checkpoint"]
        else:
            checkpoint_path = Path(checkpoint_path)

        # Create model
        model = create_model(
            modality=modality,
            config={
                "num_classes": config["num_classes"],
                "pretrained": False,  # We'll load checkpoint
                "freeze_backbone": False,
                "dropout_rate": 0.4 if modality == "skin" else 0.3,
                "use_ordinal": modality == "retina"  # Can be toggled
            },
            device=self.device
        )

        # Load checkpoint if exists
        if checkpoint_path.exists():
            logger.info(f"Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint)
            logger.info("Checkpoint loaded successfully")
        else:
            logger.warning(f"Checkpoint not found at {checkpoint_path}. Using random weights.")

        model = model.to(self.device)
        model.eval()

        self._models[cache_key] = (model, config)
        return model

    def _get_ood_detector(self, modality: str, model: nn.Module) -> OODDetector:
        """Get or create OOD detector for modality."""
        if modality not in self._ood_detectors:
            # Map OOD method string to enum
            from src.inference.ood_detector import OODMethod
            method_map = {
                "auto": None,  # Will use modality default
                "max_sigmoid": OODMethod.MAX_SIGMOID,
                "max_softmax": OODMethod.MAX_SOFTMAX,
                "entropy": OODMethod.PREDICTIVE_ENTROPY,
                "mutual_info": OODMethod.MUTUAL_INFORMATION,
                "energy": OODMethod.ENERGY_SCORE
            }

            ood_method = method_map.get(self.ood_method.lower() if self.ood_method else "auto", None)
            threshold = self.ood_threshold if self.ood_threshold is not None else self._is_default_ood_threshold(None)

            self._ood_detectors[modality] = create_ood_detector(
                model=model,
                modality=modality,
                threshold=threshold,
                method=ood_method
            )

        return self._ood_detectors[modality]

    def _get_gradcam(self, modality: str, model: nn.Module) -> Union[GradCAM, GradCAMMultiLabel]:
        """Get or create Grad-CAM instance for modality."""
        if modality not in self._gradcam_instances:
            config = self._get_model_config(modality)

            if config["task_type"] == "multilabel":
                self._gradcam_instances[modality] = GradCAMMultiLabel(
                    model, use_gradcam_plus=self.gradcam_plus
                )
            else:
                self._gradcam_instances[modality] = GradCAM(
                    model, use_gradcam_plus=self.gradcam_plus
                )

        return self._gradcam_instances[modality]

    def _preprocess_image(
        self,
        image: Union[str, Path, np.ndarray, Image.Image, torch.Tensor],
        modality: str
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Preprocess image for model input.

        Returns:
            Tuple of (preprocessed_tensor, metadata)
        """
        config = self._get_model_config(modality)
        target_size = config["input_size"]

        metadata = {
            "original_path": str(image) if isinstance(image, (str, Path)) else None,
            "modality": modality,
            "target_size": target_size
        }

        # Load image
        if isinstance(image, (str, Path)):
            image_path = Path(image)
            metadata["original_filename"] = image_path.name
            img = Image.open(image_path).convert("RGB")
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image).convert("RGB")
        elif isinstance(image, Image.Image):
            img = image.convert("RGB")
        elif isinstance(image, torch.Tensor):
            # Assume already preprocessed
            if image.dim() == 3:
                image = image.unsqueeze(0)
            return image.to(self.device), metadata
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")

        metadata["original_size"] = img.size

        # Resize
        img = img.resize(target_size, Image.LANCZOS)

        # Convert to tensor and normalize
        img_array = np.array(img).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)

        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std

        return img_tensor.to(self.device), metadata

    def validate_input(self, image: Union[str, Path, np.ndarray, Image.Image]) -> Dict:
        """
        Validate input image using ImageValidator.

        Returns:
            Validation result dictionary.
        """
        if isinstance(image, (str, Path)):
            return self.validator.validate(str(image))
        elif isinstance(image, np.ndarray):
            # Save temp file for validation
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                Image.fromarray(image).save(tmp.name)
                result = self.validator.validate(tmp.name)
                import os
                os.unlink(tmp.name)
                return result
        elif isinstance(image, Image.Image):
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                image.save(tmp.name)
                result = self.validator.validate(tmp.name)
                import os
                os.unlink(tmp.name)
                return result
        else:
            return {
                "is_valid": False,
                "error_reason": f"Unsupported image type for validation: {type(image)}",
                "metadata": {}
            }

    def route(
        self,
        image: Union[str, Path, np.ndarray, Image.Image, torch.Tensor],
        modality: str,
        checkpoint_path: Optional[str] = None,
        target_classes: Optional[List[int]] = None,
        generate_gradcam: Optional[bool] = None
    ) -> RoutingResult:
        """
        Route image through the complete inference pipeline.

        Args:
            image: Input image (path, array, PIL Image, or preprocessed tensor).
            modality: Target modality ("chest", "skin", "retina").
            checkpoint_path: Optional custom checkpoint path.
            target_classes: Specific classes to explain (for multi-label).
            generate_gradcam: Override default Grad-CAM setting.

        Returns:
            RoutingResult with predictions, uncertainty, OOD, and Grad-CAM.
        """
        # Validate modality
        if modality not in self.MODALITY_CONFIGS:
            return RoutingResult(
                modality=modality,
                is_valid=False,
                error_reason=f"Unsupported modality: {modality}"
            )

        # Set current modality for OOD threshold lookup
        self.current_modality = modality

        # Step 1: Input validation
        validation = self.validator.validate(str(image) if isinstance(image, (str, Path, np.ndarray)) else str(image))
        if not validation["is_valid"]:
            return RoutingResult(
                modality=modality,
                is_valid=False,
                error_reason=f"Input validation failed: {validation.get('error_reason', 'unknown')}"
            )

        # Step 2: Zero-shot modality verification (if enabled)
        if self.verify_modality and self.modality_verifier is not None:
            try:
                # Convert image to PIL if needed for verifier
                img_for_verification = image
                if isinstance(image, (str, Path)):
                    from PIL import Image
                    img_for_verification = Image.open(str(image)).convert("RGB")
                elif isinstance(image, np.ndarray):
                    from PIL import Image
                    img_for_verification = Image.fromarray(image).convert("RGB")
                elif not isinstance(image, Image.Image):
                    img_for_verification = Image.fromarray(image).convert("RGB") if image.dim() == 3 else Image.new("RGB", (224, 224))

                verify_result = self.modality_verifier.verify(img_for_verification)

                # Check if modality is consistent
                if verify_result["predicted_modality"] != modality:
                    if not verify_result["is_consistent"]:
                        return RoutingResult(
                            modality=modality,
                            is_valid=False,
                            error_reason=(
                                f"Modality mismatch: image classified as "
                                f"{verify_result['predicted_modality']} (confidence: "
                                f"{verify_result['confidence']:.2f}), but requested modality is {modality}. "
                                f"This is a safety rejection to prevent incorrect diagnostic routing."
                            )
                        )
                    else:
                        # Modality detected but different - log warning but continue with warning
                        logger.warning(
                            f"Modality verification: image classified as {verify_result['predicted_modality']}, "
                            f"requested {modality}. Continuing with requested modality but user should verify."
                        )
            except Exception as e:
                logger.warning(f"Modality verification error (non-fatal): {e}")

        # Validate input
        validation = self.validator.validate(str(image) if isinstance(image, (str, Path, np.ndarray)) else str(image))
        if not validation["is_valid"]:
            logger.warning(f"Input validation failed: {validation['error_reason']}")
            return RoutingResult(
                modality=modality,
                is_valid=False,
                error_reason=validation["error_reason"],
                metadata={"validation": validation}
            )

        try:
            # Load model
            model = self._load_model(modality, checkpoint_path)
            config = self._get_model_config(modality)

            # Preprocess
            input_tensor, prep_metadata = self._preprocess_image(image, modality)

            # Run inference
            with torch.no_grad():
                # Models return probabilities directly (they apply activation in forward)
                probs = model(input_tensor)

            # Format predictions
            predictions = self._format_predictions(probs, config, target_classes)

            # Uncertainty estimation (MC Dropout)
            uncertainty = {}
            if self.mc_samples > 1:
                uncertainty = model.predict_with_uncertainty(
                    input_tensor, n_samples=self.mc_samples
                )
                # Convert to serializable
                uncertainty = {
                    "mean_probs": uncertainty["mean_probs"].cpu().numpy().tolist(),
                    "epistemic_uncertainty": uncertainty["epistemic_uncertainty"].cpu().numpy().tolist(),
                    "aleatoric_uncertainty": uncertainty["aleatoric_uncertainty"].cpu().numpy().tolist(),
                    "confidence_score": uncertainty["confidence_score"].cpu().numpy().tolist(),
                    "predictive_entropy": uncertainty["predictive_entropy"].cpu().numpy().tolist()
                }

            # OOD Detection
            ood_detector = self._get_ood_detector(modality, model)
            ood_result = ood_detector.detect(input_tensor)

            # Grad-CAM
            gradcam_results = []
            if self.enable_gradcam and (generate_gradcam or generate_gradcam is None):
                gradcam_instance = self._get_gradcam(modality, model)

                if config["task_type"] == "multilabel":
                    # Multi-label: explain target classes or top predictions
                    if target_classes is None:
                        # Use top 3 predictions
                        probs_np = probs[0].cpu().numpy()
                        target_classes = np.argsort(probs_np)[-3:][::-1].tolist()

                    gradcam_results = gradcam_instance(
                        input_tensor,
                        target_classes=target_classes,
                        class_names=config["class_names"]
                    )
                else:
                    # Single target or top prediction
                    target_class = target_classes[0] if target_classes else probs.argmax(dim=1).item()
                    gradcam_result = gradcam_instance(
                        input_tensor,
                        target_class=target_class,
                        class_names=config["class_names"]
                    )
                    gradcam_results = [gradcam_result]

                # Generate heatmap overlays
                for gc in gradcam_results:
                    gc["heatmap_overlay"] = self._generate_heatmap_overlay(
                        image, gc["heatmap"]
                    )

            return RoutingResult(
                modality=modality,
                is_valid=True,
                predictions=predictions,
                uncertainty=uncertainty,
                ood_result=ood_result,
                gradcam=gradcam_results,
                metadata={**prep_metadata, "validation": validation}
            )

        except Exception as e:
            logger.error(f"Routing failed: {e}", exc_info=True)
            return RoutingResult(
                modality=modality,
                is_valid=False,
                error_reason=f"Inference error: {str(e)}"
            )

    def _format_predictions(
        self,
        probs: torch.Tensor,
        config: Dict,
        target_classes: Optional[List[int]] = None
    ) -> Dict:
        """Format predictions into structured dictionary."""
        probs_np = probs[0].detach().cpu().numpy()
        class_names = config["class_names"]

        if config["task_type"] == "multilabel":
            # Multi-label: return all class probabilities
            predictions = {
                class_names[i]: float(probs_np[i])
                for i in range(len(class_names))
            }
            # Add top predictions
            top_indices = np.argsort(probs_np)[::-1]
            predictions["top_predictions"] = [
                {"class": class_names[i], "probability": float(probs_np[i])}
                for i in top_indices[:5]
            ]
        elif config["task_type"] == "multiclass":
            # Multi-class: return all class probabilities + top
            predictions = {
                class_names[i]: float(probs_np[i])
                for i in range(len(class_names))
            }
            top_idx = int(np.argmax(probs_np))
            predictions["predicted_class"] = class_names[top_idx]
            predictions["confidence"] = float(probs_np[top_idx])
        elif config["task_type"] == "ordinal":
            # Ordinal: severity grade + probabilities
            top_idx = int(np.argmax(probs_np))
            predictions = {
                class_names[i]: float(probs_np[i])
                for i in range(len(class_names))
            }
            predictions["predicted_grade"] = top_idx
            predictions["grade_name"] = class_names[top_idx]
            predictions["confidence"] = float(probs_np[top_idx])

        return predictions

    def _generate_heatmap_overlay(
        self,
        original_image: Union[str, Path, np.ndarray, Image.Image],
        heatmap: np.ndarray
    ) -> str:
        """
        Generate heatmap overlay and return as base64 encoded string.

        Returns:
            Base64 encoded PNG string.
        """
        # Load original image
        if isinstance(original_image, (str, Path)):
            img = Image.open(original_image).convert("RGB")
        elif isinstance(original_image, np.ndarray):
            img = Image.fromarray(original_image).convert("RGB")
        elif isinstance(original_image, Image.Image):
            img = original_image.convert("RGB")
        else:
            # Can't generate overlay for tensor
            return ""

        # Resize heatmap to match image
        if heatmap.shape != img.size[::-1]:
            heatmap = resize(heatmap, img.size[::-1], preserve_range=True)

        # Generate overlay
        overlay = overlay_heatmap(img, heatmap, alpha=0.5, colormap="jet")

        # Convert to base64
        overlay_img = Image.fromarray((overlay * 255).astype(np.uint8))
        buffered = BytesIO()
        overlay_img.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        return f"data:image/png;base64,{img_str}"

    def batch_route(
        self,
        images: List[Union[str, Path, np.ndarray, Image.Image]],
        modality: str,
        checkpoint_path: Optional[str] = None
    ) -> List[RoutingResult]:
        """Route multiple images."""
        return [self.route(img, modality, checkpoint_path) for img in images]

    def clear_cache(self) -> None:
        """Clear model and component caches."""
        self._models.clear()
        self._ood_detectors.clear()
        self._gradcam_instances.clear()
        torch.cuda.empty_cache()
        logger.info("Router cache cleared")

    def get_model_info(self, modality: str) -> Dict:
        """Get information about loaded model."""
        if modality not in self.MODALITY_CONFIGS:
            return {"error": "Unknown modality"}

        config = self.MODALITY_CONFIGS[modality]
        cache_key = f"{modality}_default"

        info = {
            "modality": modality,
            "config": config,
            "loaded": cache_key in self._models
        }

        if cache_key in self._models:
            model, config = self._models[cache_key]
            info["parameters"] = sum(p.numel() for p in model.parameters())
            info["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)

        return info