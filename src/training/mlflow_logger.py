"""
MLflow Integration for Diagnexa Training.

Provides a robust wrapper around MLflow for experiment tracking with
graceful fallbacks if MLflow is unavailable or server is unreachable.
"""

from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import time
import os
import logging
from contextlib import contextmanager

import torch

from src.utils.logger import get_logger
from src.utils.reproducibility import get_device

logger = get_logger(__name__)


# Try to import MLflow
try:
    import mlflow
    import mlflow.pytorch
    from mlflow.tracking import MlflowClient
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    mlflow = None
    MlflowClient = None


class MLflowTracker:
    """
    MLflow experiment tracking wrapper with graceful degradation.

    Features:
    - Automatic experiment creation
    - Parameter, metric, and artifact logging
    - Model checkpoint logging
    - Graceful fallback when MLflow unavailable
    - Support for nested runs (e.g., cross-validation folds)
    """

    def __init__(
        self,
        experiment_name: str = "diagnexa",
        tracking_uri: Optional[str] = None,
        run_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
        fallback_dir: str = "mlruns"
    ):
        """
        Initialize MLflow tracker.

        Args:
            experiment_name: MLflow experiment name.
            tracking_uri: MLflow tracking server URI (file://, http://, databricks://).
                If None, uses local file store.
            run_name: Name for this run.
            tags: Dictionary of tags to set on the run.
            fallback_dir: Local directory for fallback logging if MLflow unavailable.
        """
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri or f"file://{Path(fallback_dir).absolute()}"
        self.run_name = run_name or f"run_{int(time.time())}"
        self.tags = tags or {}
        self.fallback_dir = Path(fallback_dir)

        self.active = False
        self.run_id = None
        self.experiment_id = None
        self._fallback_logs: Dict[str, Any] = {}

        # Initialize MLflow if available
        if MLFLOW_AVAILABLE:
            self._init_mlflow()
        else:
            logger.warning("MLflow not available. Using fallback logging.")
            self._init_fallback()

    def _init_mlflow(self) -> None:
        """Initialize MLflow tracking."""
        try:
            mlflow.set_tracking_uri(self.tracking_uri)

            # Create or get experiment
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                self.experiment_id = mlflow.create_experiment(self.experiment_name)
            else:
                self.experiment_id = experiment.experiment_id

            # Start run
            mlflow.start_run(
                experiment_id=self.experiment_id,
                run_name=self.run_name
            )

            self.active = True
            self.run_id = mlflow.active_run().info.run_id

            # Set tags
            self.set_tags(self.tags)

            logger.info(f"MLflow run started: {self.run_id} (experiment: {self.experiment_name})")

        except Exception as e:
            logger.warning(f"Failed to initialize MLflow: {e}. Using fallback.")
            self.active = False
            self._init_fallback()

    def _init_fallback(self) -> None:
        """Initialize fallback logging to local files."""
        self.fallback_dir.mkdir(parents=True, exist_ok=True)
        self._fallback_logs = {
            "params": {},
            "metrics": {},
            "artifacts": [],
            "tags": self.tags
        }
        logger.info(f"Fallback logging initialized at {self.fallback_dir}")

    def log_params(self, params: Dict[str, Any]) -> None:
        """
        Log hyperparameters.

        Args:
            params: Dictionary of parameter names and values.
        """
        if self.active and MLFLOW_AVAILABLE:
            try:
                mlflow.log_params(params)
            except Exception as e:
                logger.warning(f"Failed to log params to MLflow: {e}")
                self._fallback_log_params(params)
        else:
            self._fallback_log_params(params)

    def _fallback_log_params(self, params: Dict[str, Any]) -> None:
        self._fallback_logs["params"].update(params)

    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None
    ) -> None:
        """
        Log metrics.

        Args:
            metrics: Dictionary of metric names and values.
            step: Training step/epoch number.
        """
        if self.active and MLFLOW_AVAILABLE:
            try:
                mlflow.log_metrics(metrics, step=step)
            except Exception as e:
                logger.warning(f"Failed to log metrics to MLflow: {e}")
                self._fallback_log_metrics(metrics, step)
        else:
            self._fallback_log_metrics(metrics, step)

    def _fallback_log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        if "metrics_history" not in self._fallback_logs:
            self._fallback_logs["metrics_history"] = []

        entry = {"step": step, "metrics": metrics, "timestamp": time.time()}
        self._fallback_logs["metrics_history"].append(entry)

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Log single metric."""
        self.log_metrics({key: value}, step)

    def log_artifact(self, local_path: Union[str, Path], artifact_path: Optional[str] = None) -> None:
        """
        Log artifact (file or directory).

        Args:
            local_path: Path to file or directory to log.
            artifact_path: Optional subdirectory within run artifacts.
        """
        if self.active and MLFLOW_AVAILABLE:
            try:
                mlflow.log_artifact(str(local_path), artifact_path)
            except Exception as e:
                logger.warning(f"Failed to log artifact to MLflow: {e}")
        else:
            self._fallback_logs["artifacts"].append({
                "path": str(local_path),
                "artifact_path": artifact_path
            })

    def log_artifacts(self, local_dir: Union[str, Path], artifact_path: Optional[str] = None) -> None:
        """Log all files in a directory as artifacts."""
        local_dir = Path(local_dir)
        if local_dir.is_dir():
            for file in local_dir.rglob("*"):
                if file.is_file():
                    rel_path = file.relative_to(local_dir)
                    self.log_artifact(file, artifact_path / rel_path if artifact_path else rel_path)

    def log_model(
        self,
        model: torch.nn.Module,
        artifact_path: str = "model",
        **kwargs
    ) -> None:
        """
        Log PyTorch model.

        Args:
            model: PyTorch model.
            artifact_path: Path within run artifacts.
            **kwargs: Additional arguments for mlflow.pytorch.log_model.
        """
        if self.active and MLFLOW_AVAILABLE:
            try:
                mlflow.pytorch.log_model(model, artifact_path, **kwargs)
            except Exception as e:
                logger.warning(f"Failed to log model to MLflow: {e}")
        else:
            # Save model locally as fallback
            fallback_model_path = self.fallback_dir / f"model_{self.run_id}.pt"
            torch.save(model.state_dict(), fallback_model_path)
            self._fallback_logs["artifacts"].append({
                "path": str(fallback_model_path),
                "artifact_path": artifact_path
            })

    def log_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        epoch: int,
        metric_value: float,
        metric_name: str = "val_loss"
    ) -> None:
        """
        Log model checkpoint with metadata.

        Args:
            checkpoint_path: Path to checkpoint file.
            epoch: Training epoch.
            metric_value: Validation metric value.
            metric_name: Name of the validation metric.
        """
        self.log_artifact(checkpoint_path, "checkpoints")

        # Log checkpoint metadata as metrics
        self.log_metrics({
            f"checkpoint_epoch": float(epoch),
            f"checkpoint_{metric_name}": metric_value
        }, step=epoch)

    def set_tags(self, tags: Dict[str, str]) -> None:
        """Set run tags."""
        if self.active and MLFLOW_AVAILABLE:
            try:
                mlflow.set_tags(tags)
            except Exception as e:
                logger.warning(f"Failed to set tags: {e}")

        self._fallback_logs["tags"].update(tags)

    def set_tag(self, key: str, value: str) -> None:
        """Set single tag."""
        self.set_tags({key: value})

    @contextmanager
    def nested_run(self, run_name: str, tags: Optional[Dict[str, str]] = None):
        """
        Context manager for nested runs (e.g., cross-validation folds).

        Usage:
            with tracker.nested_run("fold_1") as nested:
                nested.log_params(...)
                nested.log_metrics(...)
        """
        if self.active and MLFLOW_AVAILABLE:
            try:
                # Start nested run
                nested_run = mlflow.start_run(run_name=run_name, nested=True)
                if tags:
                    mlflow.set_tags(tags)

                # Create nested tracker
                nested_tracker = MLflowTracker(
                    experiment_name=self.experiment_name,
                    tracking_uri=self.tracking_uri,
                    run_name=run_name,
                    tags=tags
                )
                nested_tracker.active = True
                nested_tracker.run_id = nested_run.info.run_id
                nested_tracker.experiment_id = self.experiment_id

                try:
                    yield nested_tracker
                finally:
                    mlflow.end_run()
            except Exception as e:
                logger.warning(f"Nested run failed: {e}")
                # Fallback to simple context
                yield self
        else:
            # Fallback: just yield self with modified name
            original_name = self.run_name
            self.run_name = run_name
            if tags:
                self.set_tags(tags)
            try:
                yield self
            finally:
                self.run_name = original_name

    def end_run(self) -> None:
        """End the MLflow run."""
        if self.active and MLFLOW_AVAILABLE:
            try:
                mlflow.end_run()
            except Exception as e:
                logger.warning(f"Failed to end MLflow run: {e}")
        self.active = False

        # Save fallback logs
        if self._fallback_logs:
            import json
            fallback_path = self.fallback_dir / f"fallback_run_{self.run_id or int(time.time())}.json"
            try:
                with open(fallback_path, "w") as f:
                    json.dump(self._fallback_logs, f, indent=2, default=str)
                logger.info(f"Fallback logs saved to {fallback_path}")
            except Exception as e:
                logger.warning(f"Failed to save fallback logs: {e}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_run()
        return False

    def get_run_info(self) -> Dict[str, Any]:
        """Get current run information."""
        return {
            "run_id": self.run_id,
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "active": self.active,
            "tracking_uri": self.tracking_uri
        }


class MLflowCallback:
    """
    Callback for integrating MLflow logging into training loop.

    Usage:
        callback = MLflowCallback(tracker)
        trainer.train(epochs=50, callbacks=[callback])
    """

    def __init__(self, tracker: MLflowTracker, log_frequency: int = 1):
        self.tracker = tracker
        self.log_frequency = log_frequency

    def on_epoch_end(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        learning_rate: float,
        model: Optional[torch.nn.Module] = None
    ) -> None:
        """Called at end of each epoch."""
        # Log losses
        self.tracker.log_metrics({
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": learning_rate
        }, step=epoch)

        # Log training metrics
        if train_metrics:
            self.tracker.log_metrics(
                {f"train_{k}": v for k, v in train_metrics.items()},
                step=epoch
            )

        # Log validation metrics
        if val_metrics:
            self.tracker.log_metrics(
                {f"val_{k}": v for k, v in val_metrics.items()},
                step=epoch
            )

    def on_train_end(
        self,
        history: List[Any],
        model: Optional[torch.nn.Module] = None
    ) -> None:
        """Called at end of training."""
        if model is not None:
            self.tracker.log_model(model, "final_model")

        # Log best epoch info
        if history:
            best_epoch = min(history, key=lambda h: h.val_loss)
            self.tracker.log_metrics({
                "best_epoch": float(best_epoch.epoch),
                "best_val_loss": best_epoch.val_loss
            })


def create_tracker(
    modality: str,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> MLflowTracker:
    """
    Factory function to create MLflowTracker with modality-specific defaults.

    Args:
        modality: 'chest', 'skin', or 'retina'.
        config: Optional configuration overrides.
        **kwargs: Additional arguments for MLflowTracker.

    Returns:
        Configured MLflowTracker.
    """
    defaults = {
        "chest": {"experiment_name": "diagnexa_chest"},
        "skin": {"experiment_name": "diagnexa_skin"},
        "retina": {"experiment_name": "diagnexa_retina"}
    }

    exp_name = defaults.get(modality, {}).get("experiment_name", "diagnexa")

    if config:
        exp_name = config.get("experiment_name", exp_name)

    return MLflowTracker(experiment_name=exp_name, **kwargs)


def get_mlflow_client() -> Optional[MlflowClient]:
    """Get MLflow client for advanced operations."""
    if not MLFLOW_AVAILABLE:
        return None
    try:
        return MlflowClient()
    except Exception as e:
        logger.warning(f"Failed to create MLflow client: {e}")
        return None


# Utility functions for common logging patterns
def log_experiment_config(tracker: MLflowTracker, config: Dict[str, Any]) -> None:
    """Log full experiment configuration."""
    # Flatten nested config
    def flatten(d: Dict, parent_key: str = "", sep: str = ".") -> Dict:
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(flatten(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)

    flat_config = flatten(config)
    tracker.log_params(flat_config)


def log_system_info(tracker: MLflowTracker) -> None:
    """Log system and environment information."""
    import platform
    import sys

    info = {
        "system": platform.system(),
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }

    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / 1e9

    tracker.log_params(info)


def auto_log_git_info(tracker: MLflowTracker) -> None:
    """Attempt to log git commit and branch info."""
    import subprocess

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        tracker.set_tag("git_commit", commit)
    except Exception:
        pass

    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        tracker.set_tag("git_branch", branch)
    except Exception:
        pass