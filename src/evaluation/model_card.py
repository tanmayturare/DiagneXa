"""
Automated Regulatory Model Card Generator.

Generates standardized Model Cards for medical AI models following
FDA/MAUDE guidance, EU AI Act requirements, and Model Cards for Model Reporting
(Mitchell et al., 2019) template.

Generates both JSON (for programmatic use) and Markdown (for human review).
"""

import json
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass, field, asdict
from typing import get_type_hints
import warnings

import numpy as np
import torch

from src.evaluation.metrics import get_metrics_calculator
from src.evaluation.fairness import SubgroupAuditor, DisparityFlag
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _to_serializable(obj: Any) -> Any:
    """
    Recursively convert numpy types, torch tensors, and other non-serializable
    types to native Python types for JSON serialization.
    """
    if isinstance(obj, (np.integer, np.int8, np.int16, np.int32, np.int64,
                        np.uint8, np.uint16, np.uint32, np.uint64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float16, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, torch.Tensor):
        return obj.detach().cpu().item() if obj.numel() == 1 else obj.detach().cpu().tolist()
    elif isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    elif hasattr(obj, '__dict__') and not isinstance(obj, (str, bytes, int, float, bool)):
        # Handle dataclass-like objects
        return _to_serializable(asdict(obj) if hasattr(obj, '__dataclass_fields__') else obj.__dict__)
    elif obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    else:
        # Fallback for any other type
        return str(obj)


@dataclass
class ModelCardMetadata:
    """Metadata section of the Model Card."""
    model_name: str = ""
    model_version: str = ""
    modality: str = ""
    architecture: str = ""
    framework: str = "PyTorch"
    framework_version: str = ""
    license: str = "MIT"
    date_created: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    author: str = ""
    organization: str = ""
    contact_email: str = ""
    doi: str = ""
    model_card_version: str = "1.0"
    language: str = "en"


@dataclass
class IntendedUse:
    """Intended use section."""
    clinical_purpose: str
    intended_users: List[str]
    target_population: str
    clinical_setting: List[str]  # e.g., ["hospital", "clinic", "telemedicine"]
    out_of_scope: List[str]
    warnings: List[str]


@dataclass
class DatasetInfo:
    """Dataset information."""
    name: str
    version: str
    size: int
    split: Dict[str, int]  # train/val/test
    source: str
    acquisition_date: str
    demographics: Dict[str, Any]
    preprocessing: List[str]
    augmentation: List[str]
    doi: str = ""
    access_restrictions: str = ""


@dataclass
class TrainingConfig:
    """Training configuration."""
    loss_function: str
    optimizer: str
    learning_rate: float
    weight_decay: float
    batch_size: int
    epochs: int
    scheduler: str
    early_stopping: Dict[str, Any]
    mixed_precision: bool
    gradient_clip: float
    seed: int
    hardware: str
    training_time_hours: float = 0.0


@dataclass
class EvaluationMetrics:
    """Evaluation metrics structure."""
    overall: Dict[str, float] = field(default_factory=dict)
    per_class: Dict[str, Dict[str, float]] = field(default_factory=dict)
    per_subgroup: Dict[str, Dict[str, float]] = field(default_factory=dict)
    calibration: Dict[str, float] = field(default_factory=dict)
    uncertainty: Dict[str, float] = field(default_factory=dict)
    explainability: Dict[str, float] = field(default_factory=dict)
    confidence_intervals: Dict[str, Tuple[float, float]] = field(default_factory=dict)


@dataclass
class Limitations:
    """Model limitations and known issues."""
    known_limitations: List[str]
    out_of_distribution_performance: str
    subgroup_disparities: List[str]
    calibration_issues: List[str]
    interpretability_limitations: List[str]
    deployment_constraints: List[str]


@dataclass
class EthicalConsiderations:
    """Ethical considerations."""
    bias_mitigation: List[str]
    privacy_measures: List[str]
    fairness_assessment: str
    consent_process: str
    data_governance: str
    human_oversight: str


class ModelCard:
    """Complete Model Card structure."""

    def __init__(self):
        self.metadata = ModelCardMetadata(
            model_name="",
            model_version="",
            modality="",
            architecture="",
        )
        self.intended_use = IntendedUse(
            clinical_purpose="",
            intended_users=[],
            target_population="",
            clinical_setting=[],
            out_of_scope=[],
            warnings=[]
        )
        self.datasets = []
        self.training = TrainingConfig(
            loss_function="", optimizer="", learning_rate=0.0,
            weight_decay=0.0, batch_size=0, epochs=0,
            scheduler="", early_stopping={}, mixed_precision=False,
            gradient_clip=0.0, seed=42, hardware="", training_time_hours=0.0
        )
        self.evaluation = EvaluationMetrics()
        self.fairness_audit: Optional[Dict] = None
        self.faithfulness: Dict = {}
        self.limitations = Limitations(
            known_limitations=[], out_of_distribution_performance="",
            subgroup_disparities=[], calibration_issues=[],
            interpretability_limitations=[], deployment_constraints=[]
        )
        self.ethical = EthicalConsiderations(
            bias_mitigation=[], privacy_measures=[], fairness_assessment="",
            consent_process="", data_governance="", human_oversight=""
        )
        self.references = []

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "metadata": _to_serializable(asdict(self.metadata)),
            "intended_use": _to_serializable(asdict(self.intended_use)),
            "datasets": [_to_serializable(asdict(d)) for d in self.datasets],
            "training": _to_serializable(asdict(self.training)),
            "evaluation": _to_serializable(asdict(self.evaluation)),
            "fairness_audit": _to_serializable(self.fairness_audit),
            "faithfulness": _to_serializable(self.faithfulness),
            "limitations": _to_serializable(asdict(self.limitations)),
            "ethical_considerations": _to_serializable(asdict(self.ethical)),
            "references": _to_serializable(self.references),
        }

    def to_json(self, indent: int = 2) -> str:
        """Export as JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def save_json(self, path: Union[str, Path]) -> None:
        """Save as JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(self.to_json())

    def to_markdown(self) -> str:
        """Generate Markdown Model Card."""
        md = []

        # Header
        md.append(f"# Model Card: {self.metadata.model_name} v{self.metadata.model_version}")
        md.append(f"\n*Generated: {self.metadata.date_created}*")
        md.append(f"*Version: {self.metadata.model_card_version}*\n")

        # Metadata
        md.append("## Model Details")
        md.append(f"- **Model Name**: {self.metadata.model_name}")
        md.append(f"- **Version**: {self.metadata.model_version}")
        md.append(f"- **Modality**: {self.metadata.modality}")
        md.append(f"- **Architecture**: {self.metadata.architecture}")
        md.append(f"- **Framework**: {self.metadata.framework} {self.metadata.framework_version}")
        md.append(f"- **Date Created**: {self.metadata.date_created}")
        md.append(f"- **Author**: {self.metadata.author}")
        md.append(f"- **Organization**: {self.metadata.organization}")
        md.append(f"- **Contact**: {self.metadata.contact_email}")
        if self.metadata.doi:
            md.append(f"- **DOI**: {self.metadata.doi}")
        md.append(f"- **License**: {self.metadata.license}\n")

        # Intended Use
        md.append("## Intended Use")
        md.append(f"**Clinical Purpose**: {self.intended_use.clinical_purpose}")
        md.append(f"**Intended Users**: {', '.join(self.intended_use.intended_users)}")
        md.append(f"**Target Population**: {self.intended_use.target_population}")
        md.append(f"**Clinical Settings**: {', '.join(self.intended_use.clinical_setting)}")
        md.append(f"**Out of Scope**: {', '.join(self.intended_use.out_of_scope)}")
        md.append(f"**Warnings**: {', '.join(self.intended_use.warnings)}\n")

        # Datasets
        md.append("## Dataset")
        for ds in self.datasets:
            md.append(f"\n### {ds.name} v{ds.version}")
            md.append(f"- **Size**: {ds.size:,} samples")
            md.append(f"- **Split**: {ds.split}")
            md.append(f"- **Source**: {ds.source}")
            md.append(f"- **Acquisition Date**: {ds.acquisition_date}")
            md.append(f"- **Preprocessing**: {', '.join(ds.preprocessing)}")
            md.append(f"- **Augmentation**: {', '.join(ds.augmentation)}")
            if ds.doi:
                md.append(f"- **DOI**: {ds.doi}")
            if ds.demographics:
                md.append(f"- **Demographics**: {json.dumps(_to_serializable(ds.demographics), indent=2)}")
            if ds.access_restrictions:
                md.append(f"- **Access Restrictions**: {ds.access_restrictions}\n")

        # Training
        md.append("## Training")
        md.append(f"- **Loss Function**: {self.training.loss_function}")
        md.append(f"- **Optimizer**: {self.training.optimizer}")
        md.append(f"- **Learning Rate**: {float(self.training.learning_rate):.6f}")
        md.append(f"- **Weight Decay**: {float(self.training.weight_decay):.6f}")
        md.append(f"- **Batch Size**: {self.training.batch_size}")
        md.append(f"- **Epochs**: {self.training.epochs}")
        md.append(f"- **Scheduler**: {self.training.scheduler}")
        md.append(f"- **Early Stopping**: {json.dumps(_to_serializable(self.training.early_stopping))}")
        md.append(f"- **Mixed Precision**: {self.training.mixed_precision}")
        md.append(f"- **Gradient Clip**: {float(self.training.gradient_clip):.4f}")
        md.append(f"- **Seed**: {self.training.seed}")
        md.append(f"- **Hardware**: {self.training.hardware}")
        md.append(f"- **Training Time**: {float(self.training.training_time_hours):.1f} hours\n")

        # Evaluation
        md.append("## Evaluation")
        md.append("\n### Overall Metrics")
        for k, v in self.evaluation.overall.items():
            try:
                md.append(f"- **{k}**: {float(v):.4f}")
            except (TypeError, ValueError):
                md.append(f"- **{k}**: {v}")

        if self.evaluation.per_class:
            md.append("\n### Per-Class Metrics")
            for class_name, metrics in self.evaluation.per_class.items():
                md.append(f"\n#### {class_name}")
                for k, v in metrics.items():
                    try:
                        md.append(f"- **{k}**: {float(v):.4f}")
                    except (TypeError, ValueError):
                        md.append(f"- **{k}**: {v}")

        if self.evaluation.per_subgroup:
            md.append("\n### Subgroup Analysis")
            for subgroup, metrics in self.evaluation.per_subgroup.items():
                md.append(f"\n#### {subgroup}")
                for k, v in metrics.items():
                    try:
                        md.append(f"- **{k}**: {float(v):.4f}")
                    except (TypeError, ValueError):
                        md.append(f"- **{k}**: {v}")

        if self.evaluation.calibration:
            md.append("\n### Calibration")
            for k, v in self.evaluation.calibration.items():
                try:
                    md.append(f"- **{k}**: {float(v):.4f}")
                except (TypeError, ValueError):
                    md.append(f"- **{k}**: {v}")

        if self.evaluation.uncertainty:
            md.append("\n### Uncertainty Estimation")
            for k, v in self.evaluation.uncertainty.items():
                try:
                    md.append(f"- **{k}**: {float(v):.4f}")
                except (TypeError, ValueError):
                    md.append(f"- **{k}**: {v}")

        if self.evaluation.explainability:
            md.append("\n### Explainability")
            for k, v in self.evaluation.explainability.items():
                try:
                    md.append(f"- **{k}**: {float(v):.4f}")
                except (TypeError, ValueError):
                    md.append(f"- **{k}**: {v}")

        if self.evaluation.confidence_intervals:
            md.append("\n### Confidence Intervals (95%)")
            for k, (low, high) in self.evaluation.confidence_intervals.items():
                try:
                    md.append(f"- **{k}**: [{float(low):.4f}, {float(high):.4f}]\n")
                except (TypeError, ValueError):
                    md.append(f"- **{k}**: [{low}, {high}]\n")

        # Fairness Audit
        if self.fairness_audit:
            md.append("## Fairness Audit")
            summary = self.fairness_audit.get("summary", {})
            md.append(f"- **Status**: {summary.get('status', 'UNKNOWN')}")
            md.append(f"- **Total Flags**: {summary.get('total_flags', 0)}")
            if "severity_breakdown" in summary:
                for level, count in summary["severity_breakdown"].items():
                    md.append(f"  - **{level}**: {count}")

            if "worst_disparity" in summary:
                worst = summary["worst_disparity"]
                md.append(f"\n**Worst Disparity**:")
                md.append(f"- **Metric**: {worst['metric']}")
                md.append(f"- **Groups**: {worst['groups']}")
                md.append(f"- **Absolute Gap**: {float(worst['absolute_gap']):.4f}")
                md.append(f"- **Relative Gap**: {float(worst['relative_gap']):.4f}")
                md.append(f"- **Severity**: {worst['severity']}")

        # Faithfulness
        if self.faithfulness:
            md.append("## Faithfulness Evaluation")
            if "faithfulness_score" in self.faithfulness:
                md.append(f"- **Faithfulness Score**: {float(self.faithfulness['faithfulness_score']):.4f}")
            if "deletion" in self.faithfulness:
                del_auc = self.faithfulness['deletion'].get('auc', 'N/A')
                md.append(f"\n### Deletion AUC: {float(del_auc):.4f}" if isinstance(del_auc, (int, float)) else f"\n### Deletion AUC: {del_auc}")
            if "insertion" in self.faithfulness:
                ins_auc = self.faithfulness['insertion'].get('auc', 'N/A')
                md.append(f"\n### Insertion AUC: {float(ins_auc):.4f}" if isinstance(ins_auc, (int, float)) else f"\n### Insertion AUC: {ins_auc}")

        # Limitations
        md.append("## Limitations")
        for lim in self.limitations.known_limitations:
            md.append(f"- {lim}")
        if self.limitations.out_of_distribution_performance:
            md.append(f"\n**OOD Performance**: {self.limitations.out_of_distribution_performance}")
        if self.limitations.subgroup_disparities:
            md.append("\n**Subgroup Disparities**:")
            for d in self.limitations.subgroup_disparities:
                md.append(f"- {d}")
        if self.limitations.calibration_issues:
            md.append("\n**Calibration Issues**:")
            for c in self.limitations.calibration_issues:
                md.append(f"- {c}")
        if self.limitations.interpretability_limitations:
            md.append("\n**Interpretability Limitations**:")
            for i in self.limitations.interpretability_limitations:
                md.append(f"- {i}")
        if self.limitations.deployment_constraints:
            md.append("\n**Deployment Constraints**:")
            for c in self.limitations.deployment_constraints:
                md.append(f"- {c}")

        # Ethical Considerations
        md.append("## Ethical Considerations")
        if self.ethical.bias_mitigation:
            md.append("\n### Bias Mitigation")
            for b in self.ethical.bias_mitigation:
                md.append(f"- {b}")
        if self.ethical.privacy_measures:
            md.append("\n### Privacy Measures")
            for p in self.ethical.privacy_measures:
                md.append(f"- {p}")
        if self.ethical.fairness_assessment:
            md.append(f"\n### Fairness Assessment: {self.ethical.fairness_assessment}")
        if self.ethical.consent_process:
            md.append(f"\n### Consent Process: {self.ethical.consent_process}")
        if self.ethical.data_governance:
            md.append(f"\n### Data Governance: {self.ethical.data_governance}")
        if self.ethical.human_oversight:
            md.append(f"\n### Human Oversight: {self.ethical.human_oversight}")

        # References
        if self.references:
            md.append("\n## References")
            for i, ref in enumerate(self.references, 1):
                md.append(f"{i}. {ref}")

        # Footer
        md.append(f"\n---\n*Model Card generated on {datetime.utcnow().isoformat()}Z*")
        md.append(f"*Model Card Version: {self.metadata.model_card_version}*")

        return "\n".join(md)


class ModelCardGenerator:
    """
    Automated Model Card generator for medical AI models.

    Compiles evaluation metrics, training hyperparameters, dataset distributions,
    fairness audits, faithfulness scores, and ethical considerations into
    standardized regulatory Model Cards (JSON + Markdown).
    """

    def __init__(self, output_dir: str = "reports/model_cards"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        model_name: str,
        model_version: str,
        modality: str,
        architecture: str,
        class_names: List[str],
        task_type: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        subgroups: Optional[Dict[str, np.ndarray]] = None,
        dataset_info: Optional[Dict] = None,
        intended_use: Optional[Dict] = None,
        training_config: Optional[Dict] = None,
        evaluation_results: Optional[Dict] = None,
        fairness_audit: Optional[Dict] = None,
        faithfulness_results: Optional[Dict] = None,
        limitations: Optional[Dict] = None,
        ethical: Optional[Dict] = None,
        metadata: Optional[Dict] = None,
        references: Optional[List[str]] = None,
    ) -> ModelCard:
        """
        Generate a complete Model Card.

        Args:
            model_name: Model name.
            model_version: Model version string.
            modality: "chest", "skin", or "retina".
            architecture: Model architecture name.
            class_names: List of class names.
            task_type: "multilabel", "multiclass", or "ordinal".
            y_true: Ground truth labels.
            y_pred: Predicted probabilities or labels.
            subgroups: Optional subgroup assignments for fairness audit.
            training_config: Training configuration dict.
            dataset_info: Dataset information.
            intended_use: Intended use specification.
            dataset_info: Dataset metadata.
            training_config: Training hyperparameters.
            evaluation_results: Pre-computed evaluation results.
            fairness_audit: Pre-computed fairness audit results.
            faithfulness_results: Faithfulness evaluation results.
            limitations: Known limitations dict.
            ethical: Ethical considerations dict.
            metadata: Additional metadata.
            references: List of reference citations.

        Returns:
            ModelCard instance ready for export.
        """
        # Create model card
        card = ModelCard()

        # Metadata
        card.metadata = ModelCardMetadata(
            model_name=model_name,
            model_version=model_version,
            modality=modality,
            architecture=architecture,
            framework="PyTorch",
            framework_version=torch.__version__,
            **(metadata or {})
        )

        # Intended Use
        iu = intended_use or {}
        card.intended_use = IntendedUse(
            clinical_purpose=iu.get("clinical_purpose", ""),
            intended_users=iu.get("intended_users", []),
            target_population=iu.get("target_population", ""),
            clinical_setting=iu.get("clinical_setting", []),
            out_of_scope=iu.get("out_of_scope", []),
            warnings=iu.get("warnings", []),
        )

        # Datasets
        if dataset_info:
            card.datasets.append(DatasetInfo(
                name=dataset_info.get("name", "Unknown"),
                version=dataset_info.get("version", "1.0"),
                size=dataset_info.get("size", 0),
                split=dataset_info.get("split", {}),
                source=dataset_info.get("source", ""),
                acquisition_date=dataset_info.get("acquisition_date", datetime.utcnow().isoformat()),
                demographics=dataset_info.get("demographics", {}),
                preprocessing=dataset_info.get("preprocessing", []),
                augmentation=dataset_info.get("augmentation", []),
                doi=dataset_info.get("doi", ""),
                access_restrictions=dataset_info.get("access_restrictions", ""),
            ))

        # Training Config
        tc = training_config or {}
        tc_defaults = {
            "loss_function": "CrossEntropyLoss",
            "optimizer": "AdamW",
            "learning_rate": 1e-4,
            "weight_decay": 1e-5,
            "batch_size": 32,
            "epochs": 50,
            "scheduler": "cosine",
            "early_stopping": {"patience": 10, "mode": "max"},
            "mixed_precision": True,
            "gradient_clip": 1.0,
            "seed": 42,
            "hardware": "NVIDIA GPU",
            "training_time_hours": 0.0,
        }
        tc_final = {**tc_defaults, **tc}
        card.training = TrainingConfig(**tc_final)

        # Evaluation
        if evaluation_results:
            card.evaluation = EvaluationMetrics(**_to_serializable(evaluation_results))
        else:
            # Compute from y_true, y_pred
            metrics_fn = get_metrics_calculator("multilabel" if y_true.ndim > 1 else "multiclass" if y_pred.ndim > 1 else "ordinal")
            card.evaluation = EvaluationMetrics(
                overall=_to_serializable(metrics_fn(y_true, y_pred)),
                per_class={},
                per_subgroup={},
            )

        # Fairness Audit
        if fairness_audit:
            card.fairness_audit = _to_serializable(fairness_audit)
        elif subgroups is not None:
            auditor = SubgroupAuditor(task_type="multiclass" if y_true.ndim == 1 else "multilabel")
            audit_result = auditor.audit(y_true, y_pred, subgroups)
            card.fairness_audit = _to_serializable(audit_result)

        # Faithfulness
        if faithfulness_results:
            card.faithfulness = _to_serializable(faithfulness_results)

        # Limitations
        lim = limitations or {}
        card.limitations = Limitations(
            known_limitations=lim.get("known_limitations", []),
            out_of_distribution_performance=lim.get("out_of_distribution_performance", ""),
            subgroup_disparities=lim.get("subgroup_disparities", []),
            calibration_issues=lim.get("calibration_issues", []),
            interpretability_limitations=lim.get("interpretability_limitations", []),
            deployment_constraints=lim.get("deployment_constraints", []),
        )

        # Ethical
        eth = ethical or {}
        card.ethical = EthicalConsiderations(
            bias_mitigation=eth.get("bias_mitigation", []),
            privacy_measures=eth.get("privacy_measures", []),
            fairness_assessment=eth.get("fairness_assessment", ""),
            consent_process=eth.get("consent_process", ""),
            data_governance=eth.get("data_governance", ""),
            human_oversight=eth.get("human_oversight", ""),
        )

        # References
        card.references = references or []

        return card

    def save_all_formats(
        self,
        card: ModelCard,
        base_filename: Optional[str] = None,
    ) -> Tuple[Path, Path]:
        """
        Save Model Card in both JSON and Markdown formats.

        Args:
            card: ModelCard instance.
            base_filename: Base filename (without extension).

        Returns:
            Tuple of (json_path, markdown_path).
        """
        if base_filename is None:
            timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            base_filename = f"model_card_{card.metadata.model_name}_{card.metadata.model_version}_{timestamp}"

        json_path = self.output_dir / f"{base_filename}.json"
        md_path = self.output_dir / f"{base_filename}.md"

        card.save_json(json_path)

        md_content = card.to_markdown()
        with open(self.output_dir / f"{base_filename}.md", "w") as f:
            f.write(md_content)

        logger.info(f"Model Card saved: {json_path} and {md_path}")
        return json_path, md_path

    def generate_from_pipeline(
        self,
        pipeline_results: Dict[str, Any],
    ) -> ModelCard:
        """
        Generate Model Card from pipeline results dictionary.

        Args:
            pipeline_results: Dictionary containing all pipeline outputs.
        """
        return self.generate(
            model_name=pipeline_results.get("model_name", "Diagnexa"),
            model_version=pipeline_results.get("model_version", "1.0"),
            modality=pipeline_results.get("modality", "unknown"),
            architecture=pipeline_results.get("architecture", "unknown"),
            class_names=pipeline_results.get("class_names", []),
            task_type=pipeline_results.get("task_type", "multiclass"),
            y_true=pipeline_results.get("y_true"),
            y_pred=pipeline_results.get("y_pred"),
            subgroups=pipeline_results.get("subgroups"),
            training_config=pipeline_results.get("training_config"),
            dataset_info=pipeline_results.get("dataset_info"),
            intended_use=pipeline_results.get("intended_use"),
            evaluation_results=pipeline_results.get("evaluation_results"),
            fairness_audit=pipeline_results.get("fairness_audit"),
            faithfulness_results=pipeline_results.get("faithfulness"),
            limitations=pipeline_results.get("limitations"),
            ethical=pipeline_results.get("ethical"),
            metadata=pipeline_results.get("metadata"),
            references=pipeline_results.get("references"),
        )


def create_model_card(
    model_name: str,
    model_version: str,
    modality: str,
    architecture: str,
    **kwargs
) -> Tuple[ModelCard, Path, Path]:
    """
    Convenience function to create and save a Model Card in one call.

    Returns:
        Tuple of (ModelCard, json_path, markdown_path).
    """
    generator = ModelCardGenerator()
    card = generator.generate(
        model_name=model_name,
        model_version=model_version,
        modality=modality,
        architecture=architecture,
        **kwargs
    )
    json_path, md_path = generator.save_all_formats(card)
    return card, generator.output_dir / f"{model_name}_{model_version}.json", generator.output_dir / f"{model_name}_{model_version}.md"