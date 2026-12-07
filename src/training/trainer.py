"""
Model Training Orchestration Engine.

Provides a unified training loop for all Diagnexa specialist models
with mixed-precision, gradient clipping, LR scheduling, checkpointing,
and early stopping.
"""

from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from dataclasses import dataclass, field
from pathlib import Path
import time
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from src.utils.reproducibility import set_seed, get_device
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for training loop."""
    epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0
    mixed_precision: bool = True
    early_stopping_patience: int = 10
    early_stopping_metric: str = "val_loss"  # or "val_auroc", "val_f1", "val_qwk"
    early_stopping_mode: str = "min"  # "min" or "max"
    scheduler: str = "cosine"  # "cosine", "plateau", "step", "none"
    scheduler_params: Dict = field(default_factory=dict)
    save_best_only: bool = True
    checkpoint_dir: str = "models/checkpoints"
    log_interval: int = 50
    seed: int = 42


@dataclass
class EpochResult:
    """Result of a single training/validation epoch."""
    epoch: int
    train_loss: float
    val_loss: float
    train_metrics: Dict[str, float]
    val_metrics: Dict[str, float]
    learning_rate: float
    epoch_time: float


class EarlyStopping:
    """Early stopping callback."""

    def __init__(
        self,
        patience: int = 10,
        mode: str = "min",
        min_delta: float = 1e-4,
        restore_best_weights: bool = True
    ):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.counter = 0
        self.best_weights = None

    def __call__(self, score: float, model: nn.Module) -> bool:
        """
        Check if training should stop.

        Args:
            score: Current validation metric value.
            model: Model to save weights from.

        Returns:
            True if training should stop.
        """
        if self.best_score is None:
            self.best_score = score
            self.best_weights = copy.deepcopy(model.state_dict())
            return False

        if self.mode == "min":
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
            self.best_weights = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1

        return self.counter >= self.patience

    def restore(self, model: nn.Module) -> None:
        """Restore best weights to model."""
        if self.best_weights is not None and self.restore_best_weights:
            model.load_state_dict(self.best_weights)


class ModelTrainer:
    """
    Unified training orchestrator for Diagnexa specialist models.

    Supports:
    - Multi-label (Chest X-Ray), Multi-class (Skin), Ordinal (Retina)
    - Mixed-precision training (FP16) for memory efficiency
    - Gradient clipping, LR scheduling, checkpointing, early stopping
    - Flexible loss functions and metrics
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        config: Optional[TrainingConfig] = None,
        device: Optional[torch.device] = None,
        metrics_fn: Optional[Callable] = None,
        task_type: str = "multiclass"
    ):
        """
        Initialize trainer.

        Args:
            model: Specialist model to train.
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
            criterion: Loss function.
            optimizer: Optimizer.
            config: Training configuration.
            device: Target device (auto-detect if None).
            metrics_fn: Function to compute metrics (y_true, y_pred) -> dict.
            task_type: 'multilabel', 'multiclass', 'ordinal'.
        """
        self.config = config or TrainingConfig()
        self.task_type = task_type

        # Set seed for reproducibility
        set_seed(self.config.seed)

        # Device setup
        if device is None:
            device_str, _, _ = get_device()
            self.device = torch.device(device_str)
        else:
            self.device = device

        # Model and data
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Training components
        self.criterion = criterion
        self.optimizer = optimizer
        self.metrics_fn = metrics_fn

        # Mixed precision
        self.use_amp = self.config.mixed_precision and self.device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)

        # Scheduler
        self.scheduler = self._build_scheduler()

        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=self.config.early_stopping_patience,
            mode=self.config.early_stopping_mode,
            restore_best_weights=True
        )

        # Checkpoint directory
        self.checkpoint_dir = Path(self.config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Training history
        self.history: List[EpochResult] = []
        self.best_val_score = None
        self.best_epoch = 0

        logger.info(f"ModelTrainer initialized on {self.device}")
        logger.info(f"Mixed precision: {self.use_amp}")
        logger.info(f"Task type: {task_type}")

    def _build_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Build learning rate scheduler."""
        scheduler_type = self.config.scheduler.lower()
        params = self.config.scheduler_params

        if scheduler_type == "cosine":
            T_max = params.get("T_max", self.config.epochs)
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=T_max, eta_min=params.get("eta_min", 1e-6)
            )
        elif scheduler_type == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=self.config.early_stopping_mode,
                patience=params.get("patience", 5),
                factor=params.get("factor", 0.5),
                min_lr=params.get("min_lr", 1e-6)
            )
        elif scheduler_type == "step":
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=params.get("step_size", 10),
                gamma=params.get("gamma", 0.1)
            )
        elif scheduler_type == "onecycle":
            return optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.config.learning_rate,
                epochs=self.config.epochs,
                steps_per_epoch=len(self.train_loader)
            )
        return None

    def train_epoch(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        """
        Run one training epoch.

        Returns:
            Tuple of (average_loss, metrics_dict).
        """
        self.model.train()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        start_time = time.time()

        for batch_idx, batch in enumerate(self.train_loader):
            # Parse batch
            if isinstance(batch, dict):
                images = batch['image'].to(self.device, non_blocking=True)
                targets = batch['labels'].to(self.device, non_blocking=True)
            else:
                images, targets = batch
                images = images.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            # Mixed precision forward pass
            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, targets)

                self.scaler.scale(loss).backward()

                # Gradient clipping
                if self.config.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.gradient_clip
                    )

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                loss.backward()

                if self.config.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.gradient_clip
                    )

                self.optimizer.step()

            total_loss += loss.item()

            # Collect predictions for metrics
            if self.task_type == "multilabel":
                preds = outputs.detach().sigmoid().cpu()
            elif self.task_type == "multiclass":
                preds = outputs.detach().softmax(dim=1).cpu()
            elif self.task_type == "ordinal":
                # For ordinal, use softmax on logits if not already probs
                if outputs.max() > 1 or outputs.min() < 0:
                    preds = outputs.detach().softmax(dim=1).cpu()
                else:
                    preds = outputs.detach().cpu()
            else:
                preds = outputs.detach().cpu()

            all_preds.append(preds)
            all_targets.append(targets.detach().cpu())

            # Log progress
            if batch_idx % self.config.log_interval == 0:
                logger.debug(
                    f"Epoch {epoch} | Batch {batch_idx}/{len(self.train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        avg_loss = total_loss / len(self.train_loader)

        # Compute training metrics
        train_metrics = {}
        if self.metrics_fn and len(all_preds) > 0:
            all_preds = torch.cat(all_preds, dim=0).numpy()
            all_targets = torch.cat(all_targets, dim=0).numpy()
            train_metrics = self.metrics_fn(all_targets, all_preds)

        epoch_time = time.time() - start_time
        logger.info(
            f"Epoch {epoch} Train | Loss: {avg_loss:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

        return avg_loss, train_metrics

    @torch.no_grad()
    def validate_epoch(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        """
        Run one validation epoch.

        Returns:
            Tuple of (average_loss, metrics_dict).
        """
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []

        start_time = time.time()

        for batch in self.val_loader:
            if isinstance(batch, dict):
                images = batch['image'].to(self.device, non_blocking=True)
                targets = batch['labels'].to(self.device, non_blocking=True)
            else:
                images, targets = batch
                images = images.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, targets)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)

            total_loss += loss.item()

            # Collect predictions
            if self.task_type == "multilabel":
                preds = outputs.sigmoid().cpu()
            elif self.task_type == "multiclass":
                preds = outputs.softmax(dim=1).cpu()
            elif self.task_type == "ordinal":
                if outputs.max() > 1 or outputs.min() < 0:
                    preds = outputs.softmax(dim=1).cpu()
                else:
                    preds = outputs.cpu()
            else:
                preds = outputs.cpu()

            all_preds.append(preds)
            all_targets.append(targets.cpu())

        avg_loss = total_loss / len(self.val_loader)

        # Compute validation metrics
        val_metrics = {}
        if self.metrics_fn and len(all_preds) > 0:
            all_preds = torch.cat(all_preds, dim=0).numpy()
            all_targets = torch.cat(all_targets, dim=0).numpy()
            val_metrics = self.metrics_fn(all_targets, all_preds)

        epoch_time = time.time() - start_time
        logger.info(
            f"Epoch {epoch} Val | Loss: {avg_loss:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

        return avg_loss, val_metrics

    def _get_val_metric(self, metrics: Dict[str, float]) -> float:
        """Extract the validation metric used for early stopping/scheduler."""
        metric_name = self.config.early_stopping_metric

        if metric_name == "val_loss":
            # Will be passed separately
            return None

        # Try exact match first
        if metric_name in metrics:
            return metrics[metric_name]

        # Try with prefixes
        for prefix in ["", "val_", "macro_", "weighted_", "quadratic_"]:
            key = f"{prefix}{metric_name.replace('val_', '').replace('macro_', '').replace('weighted_', '').replace('quadratic_', '')}"
            if key in metrics:
                return metrics[key]

        # Common fallbacks
        fallbacks = {
            "auroc": ["macro_auroc", "macro_auroc", "weighted_auroc", "auroc"],
            "f1": ["macro_f1", "macro_f1", "weighted_f1", "f1"],
            "qwk": ["quadratic_weighted_kappa", "qwk"],
            "accuracy": ["accuracy", "balanced_accuracy", "acc"],
            "kappa": ["cohen_kappa", "quadratic_weighted_kappa"]
        }

        metric_base = metric_name.replace("val_", "").replace("macro_", "")
        if metric_base in fallbacks:
            for key in fallbacks[metric_base]:
                if key in metrics:
                    return metrics[key]

        # Default to first metric
        if metrics:
            return list(metrics.values())[0]

        return 0.0

    def save_checkpoint(
        self,
        epoch: int,
        val_metrics: Dict[str, float],
        is_best: bool = False,
        extra: Optional[Dict] = None
    ) -> str:
        """
        Save model checkpoint.

        Returns:
            Path to saved checkpoint.
        """
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "scaler_state_dict": self.scaler.state_dict() if self.use_amp else None,
            "val_metrics": val_metrics,
            "config": self.config.__dict__,
            "task_type": self.task_type,
            "history": [vars(h) for h in self.history]
        }

        if extra:
            checkpoint.update(extra)

        # Save latest
        latest_path = self.checkpoint_dir / "latest.pt"
        torch.save(checkpoint, latest_path)

        # Save best
        if is_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Best model saved at epoch {epoch} to {best_path}")
            return str(best_path)

        # Save epoch-specific if not save_best_only
        if not self.config.save_best_only:
            epoch_path = self.checkpoint_dir / f"epoch_{epoch:03d}.pt"
            torch.save(checkpoint, epoch_path)

        return str(latest_path)

    def load_checkpoint(self, path: str, load_optimizer: bool = True) -> Dict:
        """
        Load checkpoint.

        Returns:
            Checkpoint dictionary with metadata.
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])

        if load_optimizer and "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.scheduler and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        if self.use_amp and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        logger.info(f"Checkpoint loaded from {path}")
        return checkpoint

    def train(self) -> List[EpochResult]:
        """
        Run full training loop.

        Returns:
            List of EpochResult objects.
        """
        logger.info(f"Starting training for {self.config.epochs} epochs")
        start_time = time.time()

        for epoch in range(1, self.config.epochs + 1):
            epoch_start = time.time()

            # Training
            train_loss, train_metrics = self.train_epoch(epoch)

            # Validation
            val_loss, val_metrics = self.validate_epoch(epoch)

            # Learning rate
            current_lr = self.optimizer.param_groups[0]['lr']

            # Scheduler step
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    val_metric = self._get_val_metric(val_metrics)
                    if val_metric is not None:
                        self.scheduler.step(val_metric)
                    else:
                        self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # Determine validation metric for early stopping
            val_metric = self._get_val_metric(val_metrics)
            if val_metric is None:
                val_metric = val_loss

            # Check if best
            is_best = False
            if self.best_val_score is None:
                is_best = True
            elif self.config.early_stopping_mode == "min":
                is_best = val_metric < self.best_val_score
            else:
                is_best = val_metric > self.best_val_score

            if is_best:
                self.best_val_score = val_metric
                self.best_epoch = epoch

            # Save checkpoint
            self.save_checkpoint(epoch, val_metrics, is_best=is_best)

            # Record history
            epoch_time = time.time() - epoch_start
            result = EpochResult(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                learning_rate=current_lr,
                epoch_time=epoch_time
            )
            self.history.append(result)

            # Log epoch summary
            logger.info(
                f"Epoch {epoch:3d}/{self.config.epochs} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Metric: {val_metric:.4f} | LR: {current_lr:.2e} | "
                f"Time: {epoch_time:.1f}s {'★' if is_best else ''}"
            )

            # Early stopping
            if self.early_stopping(val_metric, self.model):
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break

        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.1f}s")
        logger.info(f"Best epoch: {self.best_epoch} | Best val metric: {self.best_val_score:.4f}")

        # Restore best weights
        self.early_stopping.restore(self.model)

        return self.history


def create_trainer(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    task_type: str,
    config: Optional[TrainingConfig] = None,
    **kwargs
) -> ModelTrainer:
    """
    Factory function to create ModelTrainer with task-specific defaults.

    Args:
        model: Specialist model.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        task_type: 'multilabel', 'multiclass', 'ordinal'.
        config: Training configuration.
        **kwargs: Additional arguments (criterion, optimizer, metrics_fn, device).

    Returns:
        Configured ModelTrainer.
    """
    # Default configurations per task
    from src.models.losses import MultiLabelBCELoss, FocalLoss

    defaults = {
        "multilabel": {
            "criterion": MultiLabelBCELoss(),
            "early_stopping_metric": "macro_auroc",
            "early_stopping_mode": "max"
        },
        "multiclass": {
            "criterion": FocalLoss(),
            "early_stopping_metric": "macro_f1",
            "early_stopping_mode": "max"
        },
        "ordinal": {
            "criterion": nn.CrossEntropyLoss(),
            "early_stopping_metric": "quadratic_weighted_kappa",
            "early_stopping_mode": "max"
        }
    }

    task_config = defaults.get(task_type, defaults["multiclass"])

    # Merge configs
    if config is None:
        config = TrainingConfig()

    # Apply task defaults to config (override only if config has default values)
    # Default values from TrainingConfig
    DEFAULTS = {
        "epochs": 50,
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "gradient_clip": 1.0,
        "mixed_precision": True,
        "early_stopping_patience": 10,
        "early_stopping_metric": "val_loss",
        "early_stopping_mode": "min",
        "scheduler": "cosine",
        "scheduler_params": {},
        "save_best_only": True,
        "checkpoint_dir": "models/checkpoints",
        "log_interval": 50,
        "seed": 42
    }

    # Apply task defaults (override only default values)
    for key, value in task_config.items():
        if getattr(config, key, None) == DEFAULTS.get(key, None):
            setattr(config, key, value)

    return ModelTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=kwargs.get("criterion", task_config["criterion"]),
        optimizer=kwargs.get("optimizer"),
        config=config,
        device=kwargs.get("device"),
        metrics_fn=kwargs.get("metrics_fn"),
        task_type=task_type
    )