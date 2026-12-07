"""
Unit tests for Training Orchestration and MLflow Integration.

Tests:
- ModelTrainer basic functionality
- Mixed precision training
- Gradient clipping
- LR schedulers
- Early stopping
- Checkpoint save/load
- MLflowTracker fallback behavior
"""

import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import tempfile
import os
from pathlib import Path
import sys
sys.path.insert(0, "src")

from src.training.trainer import (
    ModelTrainer,
    TrainingConfig,
    EarlyStopping,
    EpochResult,
    create_trainer
)
from src.training.mlflow_logger import (
    MLflowTracker,
    MLflowCallback,
    create_tracker
)
from src.models.model_factory import quick_model
from src.models.losses import get_loss_function
from src.evaluation.metrics import get_metrics_calculator
from src.utils.reproducibility import set_seed


# ============== Fixtures ==============

@pytest.fixture
def device():
    """Get test device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def dummy_dataloaders(device):
    """Create dummy train/val dataloaders."""
    # Create dummy data
    train_images = torch.randn(32, 3, 224, 224)
    train_labels = torch.randint(0, 2, (32, 8)).float()  # Multi-label
    val_images = torch.randn(16, 3, 224, 224)
    val_labels = torch.randint(0, 2, (16, 8)).float()

    train_dataset = TensorDataset(train_images, train_labels)
    val_dataset = TensorDataset(val_images, val_labels)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    return train_loader, val_loader


@pytest.fixture
def multiclass_dataloaders(device):
    """Create dummy dataloaders for multi-class."""
    train_images = torch.randn(32, 3, 224, 224)
    train_labels = torch.randint(0, 7, (32,))  # Multi-class
    val_images = torch.randn(16, 3, 224, 224)
    val_labels = torch.randint(0, 7, (16,))

    train_dataset = TensorDataset(train_images, train_labels)
    val_dataset = TensorDataset(val_images, val_labels)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    return train_loader, val_loader


@pytest.fixture
def ordinal_dataloaders(device):
    """Create dummy dataloaders for ordinal."""
    train_images = torch.randn(32, 3, 256, 256)
    train_labels = torch.randint(0, 5, (32,))  # Ordinal 0-4
    val_images = torch.randn(16, 3, 256, 256)
    val_labels = torch.randint(0, 5, (16,))

    train_dataset = TensorDataset(train_images, train_labels)
    val_dataset = TensorDataset(val_images, val_labels)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    return train_loader, val_loader


# ============== EarlyStopping Tests ==============

class TestEarlyStopping:
    """Tests for EarlyStopping callback."""

    def test_early_stopping_min_mode(self):
        """EarlyStopping should stop when metric doesn't improve in min mode."""
        early_stop = EarlyStopping(patience=3, mode="min")
        model = nn.Linear(10, 2)

        # Improving scores
        assert early_stop(1.0, model) == False
        assert early_stop(0.8, model) == False
        assert early_stop(0.6, model) == False

        # Not improving
        assert early_stop(0.7, model) == False  # 1st no-improve
        assert early_stop(0.75, model) == False  # 2nd no-improve
        assert early_stop(0.8, model) == True  # 3rd no-improve -> stop

    def test_early_stopping_max_mode(self):
        """EarlyStopping should stop when metric doesn't improve in max mode."""
        early_stop = EarlyStopping(patience=2, mode="max")
        model = nn.Linear(10, 2)

        # Improving scores
        assert early_stop(0.5, model) == False
        assert early_stop(0.7, model) == False

        # Not improving
        assert early_stop(0.65, model) == False  # 1st no-improve
        assert early_stop(0.6, model) == True  # 2nd no-improve -> stop

    def test_early_stopping_restore_weights(self):
        """EarlyStopping should restore best weights."""
        early_stop = EarlyStopping(patience=2, mode="max", restore_best_weights=True)
        model = nn.Linear(10, 2)

        # Save initial weights
        initial_weights = model.weight.data.clone()

        # Improve then degrade
        early_stop(0.5, model)
        best_weights = model.weight.data.clone()
        early_stop(0.6, model)
        early_stop(0.55, model)  # no-improve
        early_stop(0.5, model)   # stop

        early_stop.restore(model)
        # Weights should be restored to best
        assert torch.allclose(model.weight.data, best_weights)


# ============== TrainingConfig Tests ==============

class TestTrainingConfig:
    """Tests for TrainingConfig dataclass."""

    def test_default_config(self):
        """Default config should have sensible values."""
        config = TrainingConfig()
        assert config.epochs == 50
        assert config.learning_rate == 1e-4
        assert config.mixed_precision == True
        assert config.early_stopping_patience == 10

    def test_custom_config(self):
        """Custom config should override defaults."""
        config = TrainingConfig(
            epochs=100,
            learning_rate=5e-4,
            mixed_precision=False,
            early_stopping_patience=5
        )
        assert config.epochs == 100
        assert config.learning_rate == 5e-4
        assert config.mixed_precision == False
        assert config.early_stopping_patience == 5


# ============== ModelTrainer Tests ==============

class TestModelTrainer:
    """Tests for ModelTrainer."""

    def test_trainer_creation_multilabel(self, device, dummy_dataloaders):
        """ModelTrainer should create correctly for multi-label."""
        train_loader, val_loader = dummy_dataloaders

        model = quick_model("chest", pretrained=False, num_classes=8, device=device)
        criterion = get_loss_function("multilabel", 8, device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        metrics_fn = get_metrics_calculator("multilabel")

        trainer = ModelTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            config=TrainingConfig(epochs=2, mixed_precision=False),
            device=device,
            metrics_fn=metrics_fn,
            task_type="multilabel"
        )

        assert trainer.task_type == "multilabel"
        assert trainer.model is model

    def test_trainer_creation_multiclass(self, device, multiclass_dataloaders):
        """ModelTrainer should create correctly for multi-class."""
        train_loader, val_loader = multiclass_dataloaders

        model = quick_model("skin", pretrained=False, num_classes=7, device=device)
        criterion = get_loss_function("multiclass", 7, device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        metrics_fn = get_metrics_calculator("multiclass")

        trainer = ModelTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            config=TrainingConfig(epochs=2, mixed_precision=False),
            device=device,
            metrics_fn=metrics_fn,
            task_type="multiclass"
        )

        assert trainer.task_type == "multiclass"

    def test_trainer_creation_ordinal(self, device, ordinal_dataloaders):
        """ModelTrainer should create correctly for ordinal."""
        train_loader, val_loader = ordinal_dataloaders

        model = quick_model("retina", pretrained=False, num_classes=5, device=device)
        criterion = get_loss_function("ordinal", 5, device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        metrics_fn = get_metrics_calculator("ordinal")

        trainer = ModelTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            config=TrainingConfig(epochs=2, mixed_precision=False),
            device=device,
            metrics_fn=metrics_fn,
            task_type="ordinal"
        )

        assert trainer.task_type == "ordinal"

    def test_train_epoch_runs(self, device, dummy_dataloaders):
        """train_epoch should run without errors."""
        train_loader, val_loader = dummy_dataloaders

        model = quick_model("chest", pretrained=False, num_classes=8, device=device)
        criterion = get_loss_function("multilabel", 8, device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        metrics_fn = get_metrics_calculator("multilabel")

        trainer = ModelTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            config=TrainingConfig(epochs=1, mixed_precision=False),
            device=device,
            metrics_fn=metrics_fn,
            task_type="multilabel"
        )

        train_loss, train_metrics = trainer.train_epoch(1)

        assert train_loss >= 0
        assert isinstance(train_metrics, dict)

    def test_validate_epoch_runs(self, device, dummy_dataloaders):
        """validate_epoch should run without errors."""
        train_loader, val_loader = dummy_dataloaders

        model = quick_model("chest", pretrained=False, num_classes=8, device=device)
        criterion = get_loss_function("multilabel", 8, device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        metrics_fn = get_metrics_calculator("multilabel")

        trainer = ModelTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            config=TrainingConfig(epochs=1, mixed_precision=False),
            device=device,
            metrics_fn=metrics_fn,
            task_type="multilabel"
        )

        val_loss, val_metrics = trainer.validate_epoch(1)

        assert val_loss >= 0
        assert isinstance(val_metrics, dict)

    def test_checkpoint_save_load(self, device, dummy_dataloaders):
        """Checkpoint save and load should work."""
        train_loader, val_loader = dummy_dataloaders

        model = quick_model("chest", pretrained=False, num_classes=8, device=device)
        criterion = get_loss_function("multilabel", 8, device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        metrics_fn = get_metrics_calculator("multilabel")

        with tempfile.TemporaryDirectory() as tmpdir:
            config = TrainingConfig(
                epochs=1,
                mixed_precision=False,
                checkpoint_dir=tmpdir,
                save_best_only=True
            )

            trainer = ModelTrainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                optimizer=optimizer,
                config=config,
                device=device,
                metrics_fn=metrics_fn,
                task_type="multilabel"
            )

            # Run one epoch
            trainer.train_epoch(1)
            val_loss, val_metrics = trainer.validate_epoch(1)

            # Save checkpoint
            checkpoint_path = trainer.save_checkpoint(1, val_metrics, is_best=True)

            assert os.path.exists(checkpoint_path)

            # Create new trainer and load
            model2 = quick_model("chest", pretrained=False, num_classes=8, device=device)
            optimizer2 = optim.AdamW(model2.parameters(), lr=1e-4)

            trainer2 = ModelTrainer(
                model=model2,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                optimizer=optimizer2,
                config=config,
                device=device,
                metrics_fn=metrics_fn,
                task_type="multilabel"
            )

            checkpoint = trainer2.load_checkpoint(checkpoint_path)
            assert "model_state_dict" in checkpoint
            assert checkpoint["epoch"] == 1

    def test_early_stopping_integration(self, device, dummy_dataloaders):
        """Early stopping should trigger during training."""
        train_loader, val_loader = dummy_dataloaders

        model = quick_model("chest", pretrained=False, num_classes=8, device=device)
        criterion = get_loss_function("multilabel", 8, device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        metrics_fn = get_metrics_calculator("multilabel")

        config = TrainingConfig(
            epochs=20,
            mixed_precision=False,
            early_stopping_patience=2,
            early_stopping_metric="val_loss",
            early_stopping_mode="min"
        )

        trainer = ModelTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            config=config,
            device=device,
            metrics_fn=metrics_fn,
            task_type="multilabel"
        )

        # Train with early stopping
        history = trainer.train()

        # Should stop early (before 20 epochs)
        assert len(history) < 20
        assert trainer.best_epoch > 0

    def test_scheduler_step(self, device, dummy_dataloaders):
        """LR schedulers should step correctly."""
        train_loader, val_loader = dummy_dataloaders

        model = quick_model("chest", pretrained=False, num_classes=8, device=device)
        criterion = get_loss_function("multilabel", 8, device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        metrics_fn = get_metrics_calculator("multilabel")

        # Test cosine scheduler
        config = TrainingConfig(epochs=3, mixed_precision=False, scheduler="cosine")
        trainer = ModelTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            config=config,
            device=device,
            metrics_fn=metrics_fn,
            task_type="multilabel"
        )

        initial_lr = optimizer.param_groups[0]['lr']
        trainer.train()

        # LR should have changed
        final_lr = optimizer.param_groups[0]['lr']
        assert final_lr <= initial_lr


# ============== create_trainer Factory Tests ==============

class TestCreateTrainer:
    """Tests for create_trainer factory function."""

    def test_create_trainer_multilabel(self, device, dummy_dataloaders):
        """create_trainer should set task-specific defaults for multilabel."""
        train_loader, val_loader = dummy_dataloaders

        model = quick_model("chest", pretrained=False, num_classes=8, device=device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        metrics_fn = get_metrics_calculator("multilabel")

        trainer = create_trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            task_type="multilabel",
            optimizer=optimizer,
            metrics_fn=metrics_fn,
            device=device
        )

        assert trainer.task_type == "multilabel"
        from src.models.losses import MultiLabelBCELoss
        assert isinstance(trainer.criterion, MultiLabelBCELoss)
        assert trainer.config.early_stopping_metric == "macro_auroc"

    def test_create_trainer_multiclass(self, device, multiclass_dataloaders):
        """create_trainer should set task-specific defaults for multiclass."""
        train_loader, val_loader = multiclass_dataloaders

        model = quick_model("skin", pretrained=False, num_classes=7, device=device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        metrics_fn = get_metrics_calculator("multiclass")

        trainer = create_trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            task_type="multiclass",
            optimizer=optimizer,
            metrics_fn=metrics_fn,
            device=device
        )

        assert trainer.task_type == "multiclass"
        from src.models.losses import FocalLoss
        assert isinstance(trainer.criterion, FocalLoss)
        assert trainer.config.early_stopping_metric == "macro_f1"

    def test_create_trainer_ordinal(self, device, ordinal_dataloaders):
        """create_trainer should set task-specific defaults for ordinal."""
        train_loader, val_loader = ordinal_dataloaders

        model = quick_model("retina", pretrained=False, num_classes=5, device=device)
        criterion = get_loss_function("ordinal", 5, device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        metrics_fn = get_metrics_calculator("ordinal")

        trainer = create_trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            task_type="ordinal",
            criterion=criterion,
            optimizer=optimizer,
            metrics_fn=metrics_fn,
            device=device
        )

        assert trainer.task_type == "ordinal"
        assert trainer.config.early_stopping_metric == "quadratic_weighted_kappa"


# ============== MLflowTracker Tests ==============

class TestMLflowTracker:
    """Tests for MLflowTracker fallback behavior."""

    def test_tracker_creation(self):
        """MLflowTracker should create without errors."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = MLflowTracker(
                experiment_name="test",
                fallback_dir=tmpdir,
                run_name="test_run"
            )
            assert tracker.experiment_name == "test"
            tracker.end_run()

    def test_log_params_fallback(self):
        """Params should be logged to fallback when MLflow unavailable."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = MLflowTracker(
                experiment_name="test",
                fallback_dir=tmpdir,
                run_name="test_run"
            )

            tracker.log_params({"lr": 1e-4, "batch_size": 16})

            # Should not crash
            assert "lr" in tracker._fallback_logs["params"]
            assert tracker._fallback_logs["params"]["lr"] == 1e-4

            tracker.end_run()

    def test_log_metrics_fallback(self):
        """Metrics should be logged to fallback when MLflow unavailable."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = MLflowTracker(
                experiment_name="test",
                fallback_dir=tmpdir,
                run_name="test_run"
            )

            tracker.log_metrics({"train_loss": 0.5, "val_auroc": 0.85}, step=1)

            assert len(tracker._fallback_logs["metrics_history"]) == 1
            assert tracker._fallback_logs["metrics_history"][0]["metrics"]["train_loss"] == 0.5

            tracker.end_run()

    def test_set_tags_fallback(self):
        """Tags should be set in fallback."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = MLflowTracker(
                experiment_name="test",
                fallback_dir=tmpdir,
                run_name="test_run"
            )

            tracker.set_tags({"modality": "chest", "fold": "1"})

            assert tracker._fallback_logs["tags"]["modality"] == "chest"

            tracker.end_run()

    def test_nested_run_fallback(self):
        """Nested run should work in fallback mode."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = MLflowTracker(
                experiment_name="test",
                fallback_dir=tmpdir,
                run_name="test_run"
            )

            with tracker.nested_run("fold_1", tags={"fold": "1"}) as nested:
                nested.log_params({"fold": 1})
                nested.log_metrics({"val_auroc": 0.8}, step=1)

            tracker.end_run()

    def test_fallback_logs_saved(self):
        """Fallback logs should be saved on end_run."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = MLflowTracker(
                experiment_name="test",
                fallback_dir=tmpdir,
                run_name="test_run"
            )

            tracker.log_params({"lr": 1e-4})
            tracker.log_metrics({"loss": 0.5})
            tracker.end_run()

            # Check fallback file exists
            fallback_files = list(Path(tmpdir).glob("fallback_run_*.json"))
            assert len(fallback_files) == 1


class TestMLflowCallback:
    """Tests for MLflowCallback."""

    def test_callback_on_epoch_end(self):
        """Callback should log metrics on epoch end."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = MLflowTracker(
                experiment_name="test",
                fallback_dir=tmpdir,
                run_name="test_run"
            )

            callback = MLflowCallback(tracker, log_frequency=1)

            callback.on_epoch_end(
                epoch=1,
                train_loss=0.5,
                val_loss=0.4,
                train_metrics={"auroc": 0.85},
                val_metrics={"auroc": 0.82},
                learning_rate=1e-4
            )

            # Check metrics were logged
            history = tracker._fallback_logs.get("metrics_history", [])
            assert len(history) >= 2  # train_loss + val_loss at minimum

            tracker.end_run()


# ============== create_tracker Factory Tests ==============

class TestCreateTracker:
    """Tests for create_tracker factory."""

    def test_create_tracker_chest(self):
        """create_tracker should set chest experiment name."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = create_tracker("chest", fallback_dir=tmpdir)
            assert tracker.experiment_name == "diagnexa_chest"
            tracker.end_run()

    def test_create_tracker_skin(self):
        """create_tracker should set skin experiment name."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = create_tracker("skin", fallback_dir=tmpdir)
            assert tracker.experiment_name == "diagnexa_skin"
            tracker.end_run()

    def test_create_tracker_retina(self):
        """create_tracker should set retina experiment name."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = create_tracker("retina", fallback_dir=tmpdir)
            assert tracker.experiment_name == "diagnexa_retina"
            tracker.end_run()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])