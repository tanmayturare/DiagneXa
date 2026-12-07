"""
End-to-End Inference Pipeline for Diagnexa 2.0.

Coordinates preprocessing, model routing, uncertainty estimation,
OOD detection, explainability, and generates structured research reports.
"""

from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass, field, asdict
from pathlib import Path
import time
import json
import warnings

import torch
import numpy as np
from PIL import Image

from src.routing.router import ModelRouter, RoutingResult
from src.data.validation.image_validator import ImageValidator
from src.utils.reproducibility import set_seed, get_device
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class InferenceConfig:
    """Configuration for inference pipeline."""
    modality: str = "chest"
    checkpoint_path: Optional[str] = None
    mc_samples: int = 10
    ood_method: str = "auto"
    ood_threshold: Optional[float] = None
    enable_gradcam: bool = True
    gradcam_plus: bool = False
    generate_gradcam: bool = True
    target_classes: Optional[List[int]] = None
    validator_config: Optional[Dict] = None
    device: Optional[str] = None
    seed: int = 42


@dataclass
class InferenceReport:
    """Structured inference report for research documentation."""

    # Metadata
    timestamp: str
    modality: str
    image_path: Optional[str]
    image_metadata: Dict
    validation_result: Dict

    # Predictions
    predictions: Dict
    top_predictions: List[Dict]
    confidence: float

    # Uncertainty
    mc_dropout_enabled: bool
    mc_samples: int
    epistemic_uncertainty: Optional[List[float]]
    aleatoric_uncertainty: Optional[List[float]]
    confidence_score: Optional[List[float]]
    predictive_entropy: Optional[List[float]]

    # OOD Detection
    ood_detected: bool
    ood_score: float
    ood_threshold: float
    ood_method: str
    ood_confidence: float
    ood_details: Dict

    # Explainability
    gradcam_enabled: bool
    gradcam_results: List[Dict]
    gradcam_overlays: List[str]

    # System
    device: str
    inference_time_ms: float
    model_info: Dict

    # Academic disclaimer
    disclaimer: str = ("This is a research tool. Results are for academic purposes only "
                       "and should not be used for clinical decision-making without "
                       "independent validation by qualified medical professionals.")

    def to_dict(self) -> Dict:
        """Convert to serializable dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def save(self, path: Union[str, Path]) -> None:
        """Save report to JSON file."""
        Path(path).write_text(self.to_json())


class InferencePipeline:
    """
    End-to-end inference pipeline for Diagnexa specialist models.

    Orchestrates:
    1. Input validation
    2. Model routing
    3. Uncertainty estimation (MC Dropout)
    4. OOD detection
    5. Explainability (Grad-CAM)
    6. Structured report generation
    """

    def __init__(self, config: Optional[InferenceConfig] = None):
        """
        Initialize inference pipeline.

        Args:
            config: Inference configuration.
        """
        self.config = config or InferenceConfig()
        set_seed(self.config.seed)

        # Device
        if self.config.device:
            self.device = torch.device(self.config.device)
        else:
            device_str, _, _ = get_device()
            self.device = torch.device(device_str)

        # Initialize router
        self.router = ModelRouter(
            mc_samples=self.config.mc_samples,
            ood_method=self.config.ood_method,
            ood_threshold=self.config.ood_threshold,
            enable_gradcam=self.config.enable_gradcam,
            gradcam_plus=self.config.gradcam_plus,
            validator_config=self.config.validator_config
        )

        # Image validator for standalone validation
        self.validator = ImageValidator(**(self.config.validator_config or {}))

        logger.info(f"InferencePipeline initialized for modality: {self.config.modality}")

    def run(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        modality: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        target_classes: Optional[List[int]] = None,
        generate_gradcam: Optional[bool] = None
    ) -> InferenceReport:
        """
        Run complete inference pipeline.

        Args:
            image: Input image.
            modality: Override modality.
            checkpoint_path: Custom checkpoint.
            target_classes: Specific classes for Grad-CAM.
            generate_gradcam: Override Grad-CAM setting.

        Returns:
            InferenceReport with all results.
        """
        start_time = time.time()

        # Use provided or default modality
        modality = modality or self.config.modality

        # Validate input
        validation = self.validator.validate(str(image)) if isinstance(image, (str, Path)) else {
            "is_valid": True, "error_reason": None, "metadata": {}
        }

        # Route through model
        routing_result = self.router.route(
            image=image,
            modality=modality,
            checkpoint_path=checkpoint_path,
            target_classes=target_classes,
            generate_gradcam=generate_gradcam
        )

        inference_time = (time.time() - start_time) * 1000  # ms

        # Build report
        report = self._build_report(
            routing_result=routing_result,
            image=image,
            validation=validation,
            modality=modality,
            inference_time_ms=inference_time
        )

        logger.info(f"Inference completed in {inference_time:.1f}ms")
        return report

    def run_batch(
        self,
        images: List[Union[str, Path, np.ndarray, Image.Image]],
        modality: Optional[str] = None,
        checkpoint_path: Optional[str] = None
    ) -> List[InferenceReport]:
        """Run inference on multiple images."""
        return [self.run(img, modality, checkpoint_path) for img in images]

    def _build_report(
        self,
        routing_result: RoutingResult,
        image: Union[str, Path, np.ndarray, Image.Image],
        validation: Dict,
        modality: str,
        inference_time_ms: float
    ) -> InferenceReport:
        """Build structured inference report from routing result."""

        # Get image path
        image_path = str(image) if isinstance(image, (str, Path)) else None

        # Get image metadata
        image_metadata = routing_result.metadata or {}
        if image_metadata.get("original_size"):
            image_metadata["original_size"] = list(image_metadata["original_size"])

        # Extract predictions
        predictions = routing_result.predictions or {}

        # Format top predictions
        if modality in ["chest", "skin"]:
            top_predictions = predictions.get("top_predictions", [])
            confidence = predictions.get("confidence", 0.0)
        elif modality == "retina":
            top_predictions = [{
                "grade": predictions.get("grade_name", "Unknown"),
                "probability": predictions.get("confidence", 0.0)
            }]
            confidence = predictions.get("confidence", 0.0)
        else:
            top_predictions = []
            confidence = 0.0

        # Uncertainty
        mc_dropout_enabled = self.config.mc_samples > 1
        epistemic = routing_result.uncertainty.get("epistemic_uncertainty")
        aleatoric = routing_result.uncertainty.get("aleatoric_uncertainty")
        confidence_score = routing_result.uncertainty.get("confidence_score")
        predictive_entropy = routing_result.uncertainty.get("predictive_entropy")

        # OOD
        ood_result = routing_result.ood_result
        if ood_result:
            ood_detected = ood_result.is_ood
            ood_score = ood_result.score
            ood_threshold = ood_result.threshold
            ood_method = ood_result.method
            ood_confidence = ood_result.confidence
            ood_details = ood_result.details
        else:
            ood_detected = False
            ood_score = 0.0
            ood_threshold = 0.0
            ood_method = "none"
            ood_confidence = 0.0
            ood_details = {}

        # Grad-CAM
        gradcam_results = routing_result.gradcam or []
        gradcam_overlays = [gc.get("heatmap_overlay", "") for gc in gradcam_results]

        # Device info
        device_str, device_name, vram = get_device()

        # Model info
        model_info = self.router.get_model_info(modality)

        return InferenceReport(
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            modality=modality,
            image_path=image_path,
            image_metadata=image_metadata,
            validation_result=validation,
            predictions=predictions,
            top_predictions=top_predictions,
            confidence=confidence,
            mc_dropout_enabled=self.config.mc_samples > 1,
            mc_samples=self.config.mc_samples,
            epistemic_uncertainty=epistemic,
            aleatoric_uncertainty=aleatoric,
            confidence_score=confidence_score,
            predictive_entropy=predictive_entropy,
            ood_detected=ood_detected,
            ood_score=ood_score,
            ood_threshold=ood_threshold,
            ood_method=ood_method,
            ood_confidence=ood_confidence,
            ood_details=ood_details,
            gradcam_enabled=self.config.enable_gradcam,
            gradcam_results=gradcam_results,
            gradcam_overlays=gradcam_overlays,
            device=device_name,
            inference_time_ms=inference_time_ms,
            model_info=model_info
        )

    def save_report(self, report: InferenceReport, output_path: Union[str, Path]) -> None:
        """Save inference report to file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        report.save(output_path)
        logger.info(f"Report saved to {output_path}")


def create_pipeline(
    modality: str,
    **kwargs
) -> InferencePipeline:
    """
    Factory function to create inference pipeline.

    Args:
        modality: 'chest', 'skin', or 'retina'.
        **kwargs: Additional InferenceConfig arguments.

    Returns:
        Configured InferencePipeline.
    """
    config = InferenceConfig(modality=modality, **kwargs)
    return InferencePipeline(config)


def run_clinical_analysis(
    image_path: Union[str, Path],
    modality: str,
    output_dir: Optional[Union[str, Path]] = None,
    **kwargs
) -> InferenceReport:
    """
    Convenience function for clinical research analysis.

    Args:
        image_path: Path to medical image.
        modality: 'chest', 'skin', or 'retina'.
        output_dir: Optional directory to save report.
        **kwargs: Additional pipeline configuration.

    Returns:
        InferenceReport with full analysis.
    """
    pipeline = create_pipeline(modality, **kwargs)
    report = pipeline.run(image_path)

    if output_dir:
        output_path = Path(output_dir) / f"report_{modality}_{Path(image_path).stem}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        pipeline.save_report(report, output_path)

    return report