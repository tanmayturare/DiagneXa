"""
Out-of-Distribution (OOD) Detection Module.

Provides methods to detect out-of-distribution, ambiguous, or corrupted inputs
using predictive uncertainty, maximum probability, and other metrics.
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass
from enum import Enum

from src.models.base_model import BaseSpecialistModel


class OODMethod(Enum):
    """Methods for OOD detection."""
    MAX_SOFTMAX = "max_softmax"          # Maximum softmax probability
    MAX_SIGMOID = "max_sigmoid"          # Maximum sigmoid probability
    PREDICTIVE_ENTROPY = "entropy"       # Predictive entropy
    MUTUAL_INFORMATION = "mutual_info"   # Mutual information (epistemic)
    ENERGY_SCORE = "energy"              # Energy-based score
    MAHALANOBIS = "mahalanobis"          # Mahalanobis distance (requires fit)


@dataclass
class OODResult:
    """Result of OOD detection."""
    is_ood: bool
    score: float
    threshold: float
    method: str
    confidence: float
    details: Dict[str, Any]


class OODDetector:
    """
    Out-of-Distribution detector for medical imaging models.

    Uses multiple detection strategies:
    - Maximum probability (softmax/sigmoid)
    - Predictive entropy (from MC Dropout or single forward)
    - Mutual information (epistemic uncertainty)
    - Energy score
    - Feature-space distance (Mahalanobis - requires training data)

    Allows configurable thresholds per method.
    """

    def __init__(
        self,
        model: BaseSpecialistModel,
        method: Union[OODMethod, str] = OODMethod.MAX_SOFTMAX,
        threshold: float = 0.5,
        mc_samples: int = 10,
        device: Optional[torch.device] = None
    ):
        """
        Initialize OOD detector.

        Args:
            model: BaseSpecialistModel with predict_with_uncertainty method.
            method: Detection method.
            threshold: Confidence threshold (below = OOD).
            mc_samples: Number of MC Dropout samples for uncertainty methods.
            device: Torch device.
        """
        if isinstance(method, str):
            method = OODMethod(method)

        self.model = model
        self.method = method
        self.threshold = threshold
        self.mc_samples = mc_samples
        self.device = device or next(model.parameters()).device

        # For Mahalanobis
        self._feature_mean = None
        self._feature_cov_inv = None
        self._fitted = False

    def set_threshold(self, threshold: float) -> None:
        """Update detection threshold."""
        self.threshold = threshold

    def set_method(self, method: Union[OODMethod, str]) -> None:
        """Update detection method."""
        if isinstance(method, str):
            method = OODMethod(method)
        self.method = method

    def _get_mc_predictions(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Get MC Dropout predictions with uncertainty."""
        return self.model.predict_with_uncertainty(
            x,
            n_samples=self.mc_samples,
            return_all=True
        )

    def _compute_max_prob(self, probs: torch.Tensor) -> torch.Tensor:
        """Compute maximum probability across classes."""
        if probs.dim() == 2:
            return probs.max(dim=1)[0]
        return probs.max(dim=-1)[0]

    def _compute_entropy(self, probs: torch.Tensor) -> torch.Tensor:
        """Compute predictive entropy: -sum(p * log(p))."""
        eps = 1e-8
        probs = probs.clamp(eps, 1 - eps)
        return -(probs * probs.log()).sum(dim=-1)

    def _compute_mutual_info(self, all_probs: torch.Tensor) -> torch.Tensor:
        """
        Compute mutual information (epistemic uncertainty).

        MI = H[E[p]] - E[H[p]]
        """
        # all_probs: (B, n_samples, num_classes)
        mean_probs = all_probs.mean(dim=1)  # (B, C)
        eps = 1e-8

        # Entropy of mean
        entropy_mean = -(mean_probs.clamp(eps, 1-eps) * mean_probs.clamp(eps, 1-eps).log()).sum(dim=-1)

        # Mean of entropy
        entropy_samples = -(all_probs.clamp(eps, 1-eps) * all_probs.clamp(eps, 1-eps).log()).sum(dim=-1)
        mean_entropy = entropy_samples.mean(dim=1)

        # Mutual information
        mi = entropy_mean - mean_entropy
        return mi.clamp(min=0)

    def _compute_energy(self, logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """Compute energy score: -T * log(sum(exp(logits/T)))."""
        # logits: (B, C)
        energy = -temperature * torch.logsumexp(logits / temperature, dim=-1)
        return energy

    def _get_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Get raw logits from model."""
        self.model.eval()
        with torch.no_grad():
            # Try to get logits directly if model supports it
            features = self.model.backbone(x)
            logits = self.model.head(features)
        return logits

    def detect(
        self,
        x: torch.Tensor,
        return_details: bool = True
    ) -> Union[OODResult, List[OODResult]]:
        """
        Detect OOD for input batch.

        Args:
            x: Input tensor (B, C, H, W) or single (C, H, W).
            return_details: If True, return detailed OODResult objects.

        Returns:
            Single OODResult for single input (batch_size=1), list for batch (batch_size>1).
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)
            single_input = True
        else:
            single_input = (x.shape[0] == 1)

        batch_size = x.shape[0]
        x = x.to(self.device)

        results = []

        for i in range(batch_size):
            sample = x[i:i+1]
            result = self._detect_single(sample)
            results.append(result)

        if single_input:
            return results[0]
        return results

    def _detect_single(self, x: torch.Tensor) -> OODResult:
        """Detect OOD for single sample."""
        self.model.eval()

        with torch.no_grad():
            if self.method in [OODMethod.PREDICTIVE_ENTROPY, OODMethod.MUTUAL_INFORMATION]:
                # Use MC Dropout
                mc_result = self._get_mc_predictions(x)
                mean_probs = mc_result['mean_probs']  # (1, C)
                all_probs = mc_result.get('all_samples')  # (1, n_samples, C)

                if self.method == OODMethod.PREDICTIVE_ENTROPY:
                    # Predictive entropy from mean probs
                    score = self._compute_entropy(mean_probs).item()
                    confidence = 1.0 - score / np.log(mean_probs.shape[-1])
                    # Low entropy = high confidence = not OOD
                    is_ood = score > self.threshold  # threshold on entropy

                else:  # MUTUAL_INFORMATION
                    score = self._compute_mutual_info(all_probs).item()
                    confidence = 1.0 - score / np.log(mean_probs.shape[-1])
                    is_ood = score > self.threshold

            elif self.method == OODMethod.MAX_SOFTMAX:
                logits = self._get_logits(x)
                probs = torch.softmax(logits, dim=-1)
                max_prob = self._compute_max_prob(probs).item()
                score = max_prob
                confidence = max_prob
                is_ood = max_prob < self.threshold

            elif self.method == OODMethod.MAX_SIGMOID:
                logits = self._get_logits(x)
                probs = torch.sigmoid(logits)
                max_prob = self._compute_max_prob(probs).item()
                score = max_prob
                confidence = max_prob
                is_ood = max_prob < self.threshold

            elif self.method == OODMethod.ENERGY_SCORE:
                logits = self._get_logits(x)
                energy = self._compute_energy(logits).item()
                # Lower energy = higher confidence = not OOD
                score = energy
                confidence = -energy  # Higher is better
                is_ood = energy > self.threshold

            else:
                raise ValueError(f"Method {self.method} not implemented for single sample")

        # Normalize confidence to [0, 1]
        confidence = float(np.clip(confidence, 0, 1))

        details = {
            'method': self.method.value,
            'threshold': self.threshold,
            'score': float(score),
            'confidence': confidence
        }

        return OODResult(
            is_ood=is_ood,
            score=float(score),
            threshold=self.threshold,
            method=self.method.value,
            confidence=confidence,
            details=details
        )

    def fit_mahalanobis(
        self,
        train_loader: torch.utils.data.DataLoader,
        num_classes: int,
        max_samples: Optional[int] = None
    ) -> None:
        """
        Fit Mahalanobis distance on training features.

        Computes class-conditional Gaussian distributions for features.

        Args:
            train_loader: DataLoader with training samples.
            num_classes: Number of classes.
            max_samples: Max samples to use (None = all).
        """
        self.model.eval()
        features_by_class = {i: [] for i in range(num_classes)}

        with torch.no_grad():
            count = 0
            for batch in train_loader:
                if isinstance(batch, dict):
                    images = batch['image']
                    labels = batch['labels']
                else:
                    images, labels = batch

                images = images.to(self.device)
                features = self.model.backbone(images)

                for feat, label in zip(features, labels):
                    if label.dim() > 0:
                        label = label.argmax().item() if label.numel() > 1 else label.item()
                    if 0 <= label < num_classes:
                        features_by_class[label].append(feat.cpu().numpy())

                count += images.shape[0]
                if max_samples and count >= max_samples:
                    break

        # Compute class means and shared covariance
        class_means = []
        all_features = []

        for c in range(num_classes):
            feats = np.array(features_by_class[c])
            if len(feats) > 0:
                mean = feats.mean(axis=0)
                class_means.append(mean)
                all_features.append(feats)
            else:
                class_means.append(np.zeros(features.shape[1]))

        class_means = np.array(class_means)  # (C, D)
        all_features = np.vstack(all_features) if all_features else np.zeros((1, features.shape[1]))

        # Shared covariance (regularized)
        cov = np.cov(all_features.T)
        cov += 1e-4 * np.eye(cov.shape[0])  # Regularization

        # Inverse covariance
        try:
            cov_inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            cov_inv = np.linalg.pinv(cov)

        self._feature_mean = class_means
        self._feature_cov_inv = cov_inv
        self._fitted = True

    def detect_mahalanobis(self, x: torch.Tensor) -> OODResult:
        """
        Detect OOD using Mahalanobis distance.

        Requires fit_mahalanobis() to be called first.
        """
        if not self._fitted:
            raise RuntimeError("Must call fit_mahalanobis() first")

        self.model.eval()
        with torch.no_grad():
            features = self.model.backbone(x.to(self.device)).cpu().numpy()  # (B, D)

        batch_size = features.shape[0]
        min_distances = []

        for i in range(batch_size):
            feat = features[i]
            distances = []
            for c in range(len(self._feature_mean)):
                diff = feat - self._feature_mean[c]
                # Mahalanobis distance: (x - μ)^T Σ^{-1} (x - μ)
                dist = diff @ self._feature_cov_inv @ diff.T
                distances.append(dist)
            min_distances.append(min(distances))

        min_dist = min(min_distances) if batch_size == 1 else min_distances
        is_ood = min_dist > self.threshold

        return OODResult(
            is_ood=is_ood,
            score=float(min_dist if batch_size == 1 else np.mean(min_distances)),
            threshold=self.threshold,
            method=OODMethod.MAHALANOBIS.value,
            confidence=1.0 / (1.0 + float(min_dist) if batch_size == 1 else 1.0 + np.mean(min_distances)),
            details={'min_distances': min_distances, 'threshold': self.threshold}
        )

    def get_optimal_threshold(
        self,
        in_dist_loader: torch.utils.data.DataLoader,
        out_dist_loader: torch.utils.data.DataLoader,
        metric: str = "f1"
    ) -> float:
        """
        Find optimal threshold using validation data.

        Args:
            in_dist_loader: In-distribution data (labeled as 0).
            out_dist_loader: Out-of-distribution data (labeled as 1).
            metric: Optimization metric ('f1', 'accuracy', 'auroc').

        Returns:
            Optimal threshold value.
        """
        # Collect scores
        in_scores = []
        out_scores = []

        self.model.eval()
        with torch.no_grad():
            for batch in in_dist_loader:
                if isinstance(batch, dict):
                    x = batch['image']
                else:
                    x = batch[0] if isinstance(batch, (tuple, list)) else batch
                x = x.to(self.device)
                result = self.detect(x, return_details=True)
                in_scores.append(result.score)

            for batch in out_dist_loader:
                if isinstance(batch, dict):
                    x = batch['image']
                else:
                    x = batch[0] if isinstance(batch, (tuple, list)) else batch
                x = x.to(self.device)
                result = self.detect(x, return_details=True)
                out_scores.append(result.score)

        in_scores = np.array(in_scores)
        out_scores = np.array(out_scores)

        # Find optimal threshold
        all_scores = np.concatenate([in_scores, out_scores])
        all_labels = np.concatenate([np.zeros_like(in_scores), np.ones_like(out_scores)])

        # Sort by score
        sorted_idx = np.argsort(all_scores)
        all_scores = all_scores[sorted_idx]
        all_labels = all_labels[sorted_idx]

        best_threshold = self.threshold
        best_score = -1

        for i in range(len(all_scores) - 1):
            threshold = (all_scores[i] + all_scores[i + 1]) / 2
            preds = (all_scores > threshold).astype(int)
            tp = np.sum((preds == 1) & (all_labels == 1))
            fp = np.sum((preds == 1) & (all_labels == 0))
            fn = np.sum((preds == 0) & (all_labels == 1))
            tn = np.sum((preds == 0) & (all_labels == 0))

            if metric == "f1":
                precision = tp / (tp + fp + 1e-8)
                recall = tp / (tp + fn + 1e-8)
                score = 2 * precision * recall / (precision + recall + 1e-8)
            elif metric == "accuracy":
                score = (tp + tn) / (tp + fp + fn + tn + 1e-8)
            else:
                score = tp / (tp + fn + 1e-8)

            if score > best_score:
                best_score = score
                best_threshold = threshold

        self.threshold = best_threshold
        return best_threshold


def create_ood_detector(
    model: BaseSpecialistModel,
    modality: str,
    threshold: Optional[float] = None,
    method: Optional[Union[OODMethod, str]] = None,
    **kwargs
) -> OODDetector:
    """
    Factory function to create OOD detector with modality-specific defaults.

    Args:
        model: Specialist model.
        modality: 'chest', 'skin', or 'retina'.
        threshold: Override default threshold.
        method: OOD detection method. If None or "auto", uses modality default.
        **kwargs: Additional arguments.

    Returns:
        Configured OODDetector.
    """
    defaults = {
        'chest': {'method': OODMethod.MAX_SIGMOID, 'threshold': 0.3},
        'skin': {'method': OODMethod.MAX_SOFTMAX, 'threshold': 0.5},
        'retina': {'method': OODMethod.MAX_SOFTMAX, 'threshold': 0.4}
    }

    config = defaults.get(modality, defaults['chest']).copy()

    # Handle method parameter - if None or "auto", use modality default
    if method is None or (isinstance(method, str) and method.lower() == "auto"):
        # Use default method from modality config
        pass
    elif isinstance(method, str):
        # Convert string to enum
        method_map = {
            "max_sigmoid": OODMethod.MAX_SIGMOID,
            "max_softmax": OODMethod.MAX_SOFTMAX,
            "entropy": OODMethod.PREDICTIVE_ENTROPY,
            "mutual_info": OODMethod.MUTUAL_INFORMATION,
            "energy": OODMethod.ENERGY_SCORE,
            "mahalanobis": OODMethod.MAHALANOBIS
        }
        if method.lower() in method_map:
            config['method'] = method_map[method.lower()]
        else:
            raise ValueError(f"Unknown OOD method: {method}")
    elif isinstance(method, OODMethod):
        config['method'] = method

    if threshold is not None:
        config['threshold'] = threshold

    config.update(kwargs)

    return OODDetector(model, **config)