"""
Subgroup Fairness & Demographic Slice Evaluation.

Implements demographic slice evaluation for medical AI models,
computing sliced metrics per demographic subgroup and flagging
disparities exceeding configurable thresholds.
"""

from typing import Dict, List, Optional, Tuple, Any, Union, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import numpy as np
import pandas as pd
from collections import defaultdict
from scipy import stats

from src.evaluation.metrics import (
    compute_multilabel_metrics,
    compute_multiclass_metrics,
    compute_ordinal_metrics,
    get_metrics_calculator,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DisparityThreshold(Enum):
    """Disparity threshold levels."""
    LOW = 0.05      # 5% - standard regulatory threshold
    MEDIUM = 0.10   # 10% - elevated concern
    HIGH = 0.20     # 20% - critical disparity


@dataclass
class SubgroupMetrics:
    """Metrics for a single subgroup."""
    subgroup_name: str
    subgroup_value: Any
    n_samples: int
    metrics: Dict[str, float]
    confidence_intervals: Dict[str, Tuple[float, float]] = field(default_factory=dict)


@dataclass
class DisparityFlag:
    """Represents a detected disparity."""
    metric_name: str
    subgroup_a: str
    subgroup_b: str
    value_a: float
    value_b: float
    absolute_gap: float
    relative_gap: float
    severity: DisparityThreshold
    p_value: Optional[float] = None


class SubgroupAuditor:
    """
    Audits model predictions across demographic subgroups for fairness.

    Computes sliced metrics per demographic attribute and flags
    disparities exceeding configurable thresholds.
    """

    def __init__(
        self,
        disparity_threshold: float = 0.05,  # 5% absolute gap
        relative_threshold: float = 0.20,   # 20% relative gap
        min_samples_per_group: int = 30,
        task_type: str = "multiclass",  # "multilabel", "multiclass", "ordinal"
        class_names: Optional[List[str]] = None,
        confidence_level: float = 0.95,
    ):
        """
        Initialize SubgroupAuditor.

        Args:
            disparity_threshold: Minimum absolute gap to flag (default 5%).
            relative_threshold: Minimum relative gap to flag (default 20%).
            min_samples_per_group: Minimum samples per subgroup for analysis.
            task_type: Type of classification task.
            class_names: List of class names for labeling.
            confidence_level: Confidence level for CI (default 95%).
        """
        self.disparity_threshold = disparity_threshold
        self.relative_threshold = relative_threshold
        self.min_samples_per_group = min_samples_per_group
        self.task_type = task_type
        self.class_names = class_names
        self.confidence_level = confidence_level

        self.metrics_fn = get_metrics_calculator(task_type)

    def audit(
        self,
        y_true: Union[np.ndarray, List],
        y_pred: Union[np.ndarray, List],
        subgroups: Dict[str, Union[np.ndarray, List]],
        target_class: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Audit model fairness across subgroups.

        Args:
            y_true: Ground truth labels.
            y_pred: Predicted probabilities or labels.
            subgroups: Dict mapping subgroup name to array of group assignments.
            target_class: For multilabel, specific class to evaluate.

        Returns:
            Dictionary with subgroup metrics, disparity flags, and summary.
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # Convert subgroups to arrays
        subgroup_arrays = {}
        for name, values in subgroups.items():
            subgroup_arrays[name] = np.array(values)

        # Validate subgroups
        for name, arr in subgroup_arrays.items():
            if len(arr) != len(y_true):
                raise ValueError(f"Subgroup '{name}' length mismatch: {len(arr)} vs {len(y_true)}")

        # Get unique values per subgroup
        subgroup_values = {}
        for name, arr in subgroup_arrays.items():
            unique_vals = np.unique(arr)
            subgroup_values[name] = unique_vals

        # Compute metrics per subgroup
        subgroup_results = {}
        all_metrics = defaultdict(list)

        for subgroup_name, assignments in subgroup_arrays.items():
            subgroup_results[subgroup_name] = {}
            for value in subgroup_values[subgroup_name]:
                mask = (assignments == value)
                if mask.sum() < self.min_samples_per_group:
                    logger.warning(
                        f"Subgroup {subgroup_name}={value} has only {mask.sum()} samples "
                        f"(minimum {self.min_samples_per_group}). Skipping."
                    )
                    continue

                y_true_sub = y_true[mask]
                y_pred_sub = y_pred[mask]

                # Compute metrics for this subgroup
                metrics = self._compute_subgroup_metrics(
                    y_true_sub, y_pred_sub, target_class=None
                )

                subgroup_results[subgroup_name][str(value)] = {
                    "n_samples": int(mask.sum()),
                    "metrics": metrics,
                }

                # Collect for disparity detection (only scalar metrics)
                for metric_name, metric_value in metrics.items():
                    # Only collect scalar metrics (skip nested dicts like per-class metrics)
                    if isinstance(metric_value, (int, float, np.number)) and not isinstance(metric_value, bool):
                        all_metrics[metric_name].append({
                            "subgroup": f"{subgroup_name}={value}",
                            "value": float(metric_value),
                            "n_samples": int(mask.sum())
                        })

        # Detect disparities
        disparity_flags = self._detect_disparities(all_metrics)

        # Overall metrics (for reference)
        overall_metrics = self._compute_overall_metrics(y_true, y_pred)

        return {
            "subgroup_metrics": subgroup_results,
            "overall_metrics": overall_metrics,
            "disparity_flags": disparity_flags,
            "summary": self._generate_summary(disparity_flags, subgroup_results),
        }

    def _compute_subgroup_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_class: Optional[int] = None,
    ) -> Dict[str, float]:
        """Compute metrics for a single subgroup."""
        return self.metrics_fn(y_true, y_pred)

    def _compute_overall_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, float]:
        """Compute overall metrics for reference."""
        return self.metrics_fn(y_true, y_pred)

    def _detect_disparities(
        self,
        all_metrics: Dict[str, List[Dict]]
    ) -> List[DisparityFlag]:
        """
        Detect disparities between subgroups.

        Compares all pairs of subgroups for each metric.
        """
        flags = []

        for metric_name, subgroup_data in all_metrics.items():
            # Compare all pairs
            for i, a in enumerate(subgroup_data):
                for b in subgroup_data[i+1:]:
                    val_a = a["value"]
                    val_b = b["value"]

                    # Skip if not numeric
                    if not isinstance(val_a, (int, float, np.number)) or not isinstance(val_b, (int, float, np.number)):
                        continue

                    # Skip if either is NaN
                    if isinstance(val_a, float) and np.isnan(val_a) or isinstance(val_b, float) and np.isnan(val_b):
                        continue

                    # Absolute gap
                    abs_gap = abs(val_a - val_b)

                    # Relative gap
                    denom = max(abs(val_a), abs(val_b), 1e-8)
                    rel_gap = abs_gap / denom

                    # Determine severity
                    if abs_gap >= 0.20 or rel_gap >= 0.50:
                        severity = DisparityThreshold.HIGH
                    elif abs_gap >= 0.10 or rel_gap >= 0.20:
                        severity = DisparityThreshold.MEDIUM
                    elif abs_gap >= self.disparity_threshold or rel_gap >= self.relative_threshold:
                        severity = DisparityThreshold.LOW
                    else:
                        continue  # Below threshold

                    # Statistical significance test (if samples available)
                    p_value = None  # Would need sample data for proper test

                    flag = DisparityFlag(
                        metric_name=metric_name,
                        subgroup_a=a["subgroup"],
                        subgroup_b=b["subgroup"],
                        value_a=val_a,
                        value_b=val_b,
                        absolute_gap=abs_gap,
                        relative_gap=rel_gap,
                        severity=severity,
                        p_value=None,
                    )
                    flags.append(flag)

        return flags

    def _generate_summary(
        self,
        flags: List[DisparityFlag],
        subgroup_results: Dict
    ) -> Dict[str, Any]:
        """Generate human-readable summary."""
        if not flags:
            return {
                "status": "PASS",
                "message": "No significant disparities detected.",
                "total_flags": 0,
            }

        severity_counts = {level: 0 for level in DisparityThreshold}
        for flag in flags:
            severity_counts[flag.severity] += 1

        # Find most severe
        worst_metric = max(
            [f for f in flags],
            key=lambda f: f.absolute_gap
        )

        return {
            "status": "FAIL",
            "message": f"Found {len(flags)} disparity flags.",
            "total_flags": len(flags),
            "severity_breakdown": {k.name: v for k, v in severity_counts.items()},
            "worst_disparity": {
                "metric": worst_metric.metric_name,
                "groups": f"{worst_metric.subgroup_a} vs {worst_metric.subgroup_b}",
                "absolute_gap": worst_metric.absolute_gap,
                "relative_gap": worst_metric.relative_gap,
                "severity": worst_metric.severity.name,
            },
            "flagged_metrics": list(set(f.metric_name for f in flags)),
        }

    def get_subgroup_comparison(
        self,
        audit_result: Dict,
        metric_name: str,
        subgroup_name: str,
    ) -> pd.DataFrame:
        """
        Extract comparison table for a specific metric and subgroup.

        Returns DataFrame suitable for reporting/plotting.
        """
        rows = []
        for value, data in audit_result["subgroup_metrics"].get(subgroup_name, {}).items():
            metrics = data.get("metrics", {})
            if metric_name in metrics:
                rows.append({
                    "subgroup_value": str(value),
                    "n_samples": data["n_samples"],
                    "metric_value": metrics[metric_name],
                })

        return pd.DataFrame(rows)

    def export_results(
        self,
        audit_result: Dict,
        output_path: Union[str, Path],
        format: str = "json"
    ) -> None:
        """
        Export audit results to file.

        Args:
            audit_result: Result from audit().
            output_path: Output file path.
            format: "json" or "csv" or "markdown".
        """
        import json
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "json":
            # Convert numpy types to native
            def convert(obj):
                if isinstance(obj, (np.integer, np.floating)):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {k: convert(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert(v) for v in obj]
                return obj

            serializable = {k: convert(v) for k, v in audit_result.items()}
            with open(output_path, "w") as f:
                json.dump(serializable, f, indent=2)

        elif format == "markdown":
            md = self._generate_markdown_report()
            with open(output_path, "w") as f:
                f.write(md)

        else:
            raise ValueError(f"Unsupported format: {format}")


def create_fairness_auditor(
    task_type: str = "multiclass",
    disparity_threshold: float = 0.05,
    **kwargs
) -> SubgroupAuditor:
    """Factory function for SubgroupAuditor."""
    return SubgroupAuditor(
        disparity_threshold=disparity_threshold,
        task_type=task_type,
        **kwargs
    )