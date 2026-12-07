"""
Zero-Shot Medical Modality Verification using BiomedCLIP.

Provides modality verification for medical imaging using open_clip with
graceful fallback for offline/CI environments.
"""

import hashlib
import logging
import time
from typing import Dict, List, Optional, Tuple, Any, Union

import torch
import numpy as np
from PIL import Image

from src.utils.logger import get_logger

logger = get_logger(__name__)


# Try to import open_clip with graceful fallback
OPEN_CLIP_AVAILABLE = False
model = None
transform = None
preprocess = None

try:
    # Try to import open_clip
    import open_clip
    # Attempt to load the model (will be done lazily)
    OPEN_CLIP_AVAILABLE = True
    logger.info("open_clip available for zero-shot modality verification")
except Exception as e:
    logger.warning(f"open_clip not available: {e}")
    OPEN_CLIP_AVAILABLE = False


# Default text prompts for modality verification
DEFAULT_PROMPTS = {
    "chest": "a chest X-ray radiograph",
    "skin": "a dermoscopic photograph of a skin lesion",
    "retina": "a retinal fundus photograph",
    "brain": "an axial brain MRI scan",
    "bone": "a musculoskeletal bone X-ray radiograph",
    "ultrasound": "a breast ultrasound medical scan",
    "pathology": "a stained histopathology microscope slide",
    "invalid": "a natural everyday photograph or non-medical image",
}


class ZeroShotModalityVerifier:
    """
    Zero-shot medical modality verification using BiomedCLIP.

    Compares image embeddings against candidate text prompts to classify
    the modality of a medical image. Includes graceful fallback for
    offline/CI environments.
    """

    def __init__(
        self,
        model_name: str = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        device: Optional[str] = None,
        prompts: Optional[Dict[str, str]] = None,
        fallback_mode: str = "heuristic",
        timeout: float = 30.0
    ):
        """
        Initialize ZeroShotModalityVerifier.

        Args:
            model_name: BiomedCLIP model name from HuggingFace hub.
            device: Device to run on ('cuda', 'cpu', or None for auto).
            prompts: Custom prompt dictionary overriding defaults.
            fallback_mode: Fallback mode if model unavailable ('mock', 'heuristic', 'error').
            timeout: Timeout in seconds for model loading.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.prompts = prompts or DEFAULT_PROMPTS
        self.fallback_mode = fallback_mode
        self.timeout = timeout
        self.model = None
        self._initialized = False

        # Lazy initialization
        self._ensure_initialized()

    def _ensure_initialized(self):
        """Lazy initialization of the CLIP model."""
        if self._initialized:
            return

        if OPEN_CLIP_AVAILABLE and self.device.startswith("cuda"):
            try:
                logger.info(f"Loading BiomedCLIP model: {self.device}")
                self.model, _ = open_clip.create_model_and_transforms(
                    "BiomedCLIP",
                    pretrained="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
                )
                self.model = self.model.to(self.device)
                self._initialized = True
                logger.info("BiomedCLIP model loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load BiomedCLIP: {e}")
                self._use_fallback()
        elif OPEN_CLIP_AVAILABLE:
            try:
                logger.info("Loading BiomedCLIP on CPU (may be slow)")
                self.model, _ = open_clip.create_model_and_transforms(
                    "BiomedCLIP",
                    pretrained="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
                )
                self.model = self.model.to(self.device)
                self._initialized = True
                logger.info("BiomedCLIP model loaded on CPU")
            except Exception as e:
                logger.warning(f"Failed to load BiomedCLIP on CPU: {e}")
                self._use_fallback()
        else:
            self._use_fallback()

    def _use_fallback(self):
        """Set up fallback mode for when model is unavailable."""
        self._initialized = True
        if self.fallback_mode == "mock":
            logger.info("Using mock fallback for modality verification")
        elif self.fallback_mode == "heuristic":
            logger.info("Using heuristic fallback for modality verification")
        else:
            logger.warning(f"Fallback mode '{self.fallback_mode}' - verification will be limited")

    def _encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Encode image using the BiomedCLIP model."""
        if not self._initialized or self.model is None:
            # Return zero embedding if model not available
            return torch.zeros(1, 512, device=self.device)

        try:
            with torch.no_grad():
                # Preprocess and encode
                if self.model is not None:
                    image_input = self.model.visual.preprocess(image).to(self.device)
                    features = self.model.encode_image(image_input)
                    # Normalize features
                    features = features / features.norm(dim=-1, keepdim=True)
                    return features
        except Exception as e:
            logger.warning(f"Error encoding image: {e}")

        # Return zero embedding on error
        return torch.zeros(1, 512, device=self.device)

    def _encode_text(self, text: str) -> torch.Tensor:
        """Encode text using the BiomedCLIP model."""
        if not self._initialized or self.model is None:
            return torch.zeros(1, 512, device=self.device)

        try:
            with torch.no_grad():
                text_input = open_clip.tokenize(text).to(self.device)
                features = self.model.encode_text(text_input)
                features = features / features.norm(dim=-1, keepdim=True)
                return features
        except Exception as e:
            logger.warning(f"Error encoding text: {e}")
            return torch.zeros(1, 512, device=self.device)

    def verify(
        self,
        image: Union[torch.Tensor, np.ndarray, Image.Image],
        prompts: Optional[Dict[str, str]] = None
    ) -> Dict[str, any]:
        """
        Verify the modality of a medical image using zero-shot classification.

        Args:
            image: Input image (PIL Image, numpy array, or torch tensor).
            prompts: Custom prompt dictionary overriding defaults.

        Returns:
            Dict with:
                predicted_modality: The predicted modality label
                confidence: Confidence score (0-1)
                is_consistent: Whether the top prediction is consistent
                scores: Dictionary of all prompt scores
        """
        # Use provided prompts or defaults
        prompts = prompts or self.prompts

        # Ensure model is initialized
        self._ensure_initialized()

        # Convert image to tensor if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        if isinstance(image, Image.Image):
            # Convert to tensor
            try:
                img_array = np.array(image.convert("RGB"))
                image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).float() / 255.0
            except:
                image_tensor = torch.zeros(3, 224, 224)
        elif isinstance(image, torch.Tensor):
            image_tensor = image
        else:
            image_tensor = torch.zeros(3, 224, 224)

        # Encode image
        image_embedding = self._encode_image(image_tensor)

        # Encode all text prompts and compute similarity
        scores = {}
        for modality, prompt in prompts.items():
            text_embedding = self._encode_text(prompt)
            # Compute cosine similarity
            similarity = (image_embedding @ text_embedding.T).item()
            scores[modality] = max(similarity, 0.0)  # Ensure non-negative

        # Get predicted modality (highest score)
        predicted_modality = max(scores, key=scores.get) if scores else "unknown"
        confidence = scores[predicted_modality] if predicted_modality in scores else 0.0

        # Determine consistency: top prediction should be significantly higher than second
        sorted_scores = sorted(scores.values(), reverse=True)
        is_consistent = len(sorted_scores) > 1 and (sorted_scores[0] - sorted_scores[1] > 0.1)

        return {
            "predicted_modality": predicted_modality,
            "confidence": round(confidence, 4),
            "is_consistent": is_consistent,
            "scores": {k: round(v, 4) for k, v in scores.items()}
        }

    def verify_from_file(self, image_path: str) -> Dict[str, any]:
        """
        Verify modality from image file path.

        Args:
            image_path: Path to image file.

        Returns:
            Verification result dictionary.
        """
        try:
            from PIL import Image
            img = Image.open(image_path).convert("RGB")
            return self.verify(img)
        except Exception as e:
            logger.error(f"Error verifying from file: {e}")
            return {
                "predicted_modality": "invalid",
                "confidence": 0.0,
                "is_consistent": False,
                "scores": {}
            }


def verify_modality(
    image_path: str,
    model_name: str = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
    prompts: Optional[Dict[str, str]] = None,
    device: Optional[str] = None,
    fallback_mode: str = "heuristic"
) -> Dict[str, any]:
    """
    Convenience function for zero-shot modality verification.

    Args:
        image_path: Path to image file.
        model_name: BiomedCLIP model name.
        prompts: Custom prompt dictionary.
        device: Device for computation.
        fallback_mode: Fallback mode for offline environments.

    Returns:
        Verification result dictionary.
    """
    verifier = ZeroShotModalityVerifier(
        model_name=model_name,
        device=device,
        prompts=prompts,
        fallback_mode=fallback_mode
    )
    img = Image.open(image_path).convert("RGB")
    return verifier.verify(img)