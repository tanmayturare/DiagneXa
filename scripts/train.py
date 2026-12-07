#!/usr/bin/env python
"""
Diagnexa 2.0 - Training Script.

Unified entry point for training all specialist models (Chest, Skin, Retina).
Supports MLflow tracking, mixed precision, early stopping, and checkpointing.
"""

import argparse
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.models.model_factory import create_model, quick_model
from src.models.losses import get_loss_function
from src.data.loaders.chest_dataset import ChestXrayDataset, CheXpertDataset
from src.data.loaders.skin_dataset import SkinLesionDataset, HAM10000Dataset
from src.data.loaders.retina_dataset import RetinaDataset, APTOSDataset
from src.data.validation.patient_splitter import create_patient_splits
from src.data.preprocessing.transforms import get_modality_transforms
from src.training.trainer import ModelTrainer, TrainingConfig, create_trainer
from src.training.mlflow_logger import MLflowTracker, MLflowCallback, create_tracker, log_experiment_config, log_system_info, auto_log_git_info
from src.evaluation.metrics import get_metrics_calculator
from src.utils.reproducibility import set_seed, get_device
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train Diagnexa specialist models")

    # Model & Data
    parser.add_argument("--modality", type=str, required=True,
                       choices=["chest", "skin", "retina"],
                       help="Modality to train")
    parser.add_argument("--data-root", type=str, required=True,
                       help="Root directory containing dataset")
    parser.add_argument("--csv-path", type=str, required=True,
                       help="Path to CSV with image paths and labels")
    parser.add_argument("--image-dir", type=str, default=None,
                       help="Subdirectory within data-root containing images")

    # Model
    parser.add_argument("--architecture", type=str, default=None,
                       help="Override default architecture (densenet121, efficientnet_b0, etc.)")
    parser.add_argument("--pretrained", action="store_true", default=True,
                       help="Use ImageNet pretrained weights")
    parser.add_argument("--freeze-backbone", action="store_true", default=False,
                       help="Freeze backbone for transfer learning")
    parser.add_argument("--num-classes", type=int, default=None,
                       help="Override default number of classes")

    # Training
    parser.add_argument("--epochs", type=int, default=50,
                       help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                       help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-5,
                       help="Weight decay")
    parser.add_argument("--gradient-clip", type=float, default=1.0,
                       help="Gradient clipping max norm")
    parser.add_argument("--mixed-precision", action="store_true", default=True,
                       help="Enable mixed precision training")
    parser.add_argument("--no-mixed-precision", dest="mixed_precision", action="store_false")

    # Scheduler
    parser.add_argument("--scheduler", type=str, default="cosine",
                       choices=["cosine", "plateau", "step", "onecycle", "none"],
                       help="Learning rate scheduler")
    parser.add_argument("--patience", type=int, default=10,
                       help="Early stopping patience")
    parser.add_argument("--early-stopping-metric", type=str, default=None,
                       help="Metric for early stopping (e.g., val_loss, macro_auroc)")
    parser.add_argument("--early-stopping-mode", type=str, default="auto",
                       choices=["min", "max", "auto"],
                       help="Early stopping mode")

    # Data splits
    parser.add_argument("--train-split", type=float, default=0.7,
                       help="Training split ratio")
    parser.add_argument("--val-split", type=float, default=0.15,
                       help="Validation split ratio")
    parser.add_argument("--test-split", type=float, default=0.15,
                       help="Test split ratio")
    parser.add_argument("--stratify", action="store_true", default=True,
                       help="Use stratified patient-level splitting")

    # MLflow
    parser.add_argument("--mlflow", action="store_true", default=True,
                       help="Enable MLflow tracking")
    parser.add_argument("--no-mlflow", dest="mlflow", action="store_false")
    parser.add_argument("--mlflow-uri", type=str, default=None,
                       help="MLflow tracking URI")
    parser.add_argument("--experiment-name", type=str, default=None,
                       help="MLflow experiment name")
    parser.add_argument("--run-name", type=str, default=None,
                       help="MLflow run name")

    # Checkpoint
    parser.add_argument("--checkpoint-dir", type=str, default="models/checkpoints",
                       help="Checkpoint directory")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")

    # Reproducibility
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--num-workers", type=int, default=4,
                       help="DataLoader workers")

    # Debug
    parser.add_argument("--debug", action="store_true",
                       help="Debug mode (small dataset, verbose logging)")

    return parser.parse_args()


def get_dataset_class(modality: str):
    """Get dataset class for modality."""
    mapping = {
        "chest": (ChestXrayDataset, {"label_format": "columns"}),
        "skin": (SkinLesionDataset, {}),
        "retina": (RetinaDataset, {})
    }
    return mapping.get(modality, (ChestXrayDataset, {}))


def get_transforms(modality: str, train: bool):
    """Get transforms for modality."""
    from src.data.preprocessing.transforms import get_modality_transforms
    return get_modality_transforms(modality, train=train)


def create_dataloaders(args, dataset_class, dataset_kwargs):
    """Create train/val/test dataloaders with patient-level splits."""
    import pandas as pd

    # Load CSV
    df = pd.read_csv(args.csv_path)

    # Create patient-level splits
    train_df, val_df, test_df = create_patient_splits(
        dataframe=df,
        patient_id_column=dataset_kwargs.get("patient_id_column", "patient_id"),
        label_columns=None,  # Auto-detect
        train_ratio=args.train_split,
        val_ratio=args.val_split,
        test_ratio=args.test_split,
        stratify=args.stratify,
        random_state=args.seed
    )

    logger.info(f"Data splits: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

    # Create datasets
    image_dir = Path(args.data_root) / (args.image_dir or "")

    train_dataset = dataset_class(
        dataframe=train_df,
        image_dir=str(image_dir),
        train=True,
        **dataset_kwargs
    )
    val_dataset = dataset_class(
        dataframe=val_df,
        image_dir=str(image_dir),
        train=False,
        **dataset_kwargs
    )
    test_dataset = dataset_class(
        dataframe=test_df,
        image_dir=str(image_dir),
        train=False,
        **dataset_kwargs
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, train_dataset


def main():
    args = parse_args()

    # Set seed
    set_seed(args.seed)

    # Setup device
    device_str, device_name, vram = get_device()
    device = torch.device(device_str)
    logger.info(f"Using device: {device} ({device_name}, {vram} GB VRAM)")

    # Get modality-specific configuration
    modality_configs = {
        "chest": {
            "task_type": "multilabel",
            "num_classes": 8,
            "dataset_class": ChestXrayDataset,
            "dataset_kwargs": {
                "label_format": "columns",
                "class_names": ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
                               "Mass", "Nodule", "Pneumonia", "Pneumothorax"]
            }
        },
        "skin": {
            "task_type": "multiclass",
            "num_classes": 7,
            "dataset_class": SkinLesionDataset,
            "dataset_kwargs": {
                "class_names": ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"]
            }
        },
        "retina": {
            "task_type": "ordinal",
            "num_classes": 5,
            "dataset_class": RetinaDataset,
            "dataset_kwargs": {
                "class_names": ["No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR"]
            }
        }
    }

    if args.modality not in modality_configs:
        logger.error(f"Unknown modality: {args.modality}")
        sys.exit(1)

    config = modality_configs[args.modality]
    task_type = config["task_type"]
    num_classes = args.num_classes or config["num_classes"]
    dataset_class = config["dataset_class"]
    dataset_kwargs = config["dataset_kwargs"].copy()

    # Override num_classes if specified
    if args.num_classes:
        dataset_kwargs["num_classes"] = args.num_classes

    # Create transforms
    train_transforms = get_transforms(args.modality, train=True)
    val_transforms = get_transforms(args.modality, train=False)

    dataset_kwargs["transforms"] = train_transforms

    # Create dataloaders
    logger.info("Creating dataloaders...")
    train_loader, val_loader, test_loader, train_dataset = create_dataloaders(
        args, dataset_class, dataset_kwargs
    )

    # Create model
    logger.info("Creating model...")
    model_config = {
        "num_classes": num_classes,
        "pretrained": args.pretrained,
        "freeze_backbone": args.freeze_backbone,
        "dropout_rate": 0.3 if args.modality in ["chest", "retina"] else 0.4
    }

    if args.modality == "retina":
        model_config["use_ordinal"] = False  # Can be toggled

    model = create_model(args.modality, model_config)

    # Setup training components
    criterion = get_loss_function(task_type, num_classes, device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Metrics function
    metrics_fn = get_metrics_calculator(task_type)

    # Training config
    train_config = TrainingConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip,
        mixed_precision=args.mixed_precision,
        early_stopping_patience=args.patience,
        early_stopping_metric=args.early_stopping_metric or
            ("macro_auroc" if task_type == "multilabel" else
             "macro_f1" if task_type == "multiclass" else
             "quadratic_weighted_kappa"),
        early_stopping_mode="max" if task_type != "multilabel" or args.early_stopping_metric != "val_loss" else "min",
        scheduler=args.scheduler if args.scheduler != "none" else None,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed
    )

    # MLflow tracker
    tracker = None
    if args.mlflow:
        logger.info("Initializing MLflow tracker...")
        tracker = MLflowTracker(
            experiment_name=args.experiment_name or f"diagnexa_{args.modality}",
            tracking_uri=args.mlflow_uri,
            run_name=args.run_name,
            tags={
                "modality": args.modality,
                "task_type": task_type,
                "architecture": "densenet121" if args.modality == "chest" else "efficientnet_b0"
            }
        )
        log_experiment_config(tracker, vars(args))
        log_system_info(tracker)
        auto_log_git_info(tracker)

    # Create trainer
    trainer = ModelTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        config=train_config,
        device=device,
        metrics_fn=metrics_fn,
        task_type=task_type
    )

    # Add MLflow callback
    callbacks = []
    if tracker:
        callbacks.append(MLflowCallback(tracker))

    # Resume from checkpoint
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Train
    logger.info("Starting training...")
    try:
        history = trainer.train()

        # Log final results
        if tracker:
            tracker.log_metrics({
                "best_epoch": float(trainer.best_epoch),
                "best_val_metric": trainer.best_val_score
            })
            tracker.end_run()

        logger.info("Training completed successfully!")
        logger.info(f"Best epoch: {trainer.best_epoch}")
        logger.info(f"Best validation metric: {trainer.best_val_score:.4f}")

    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        if tracker:
            tracker.end_run()
        sys.exit(1)
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        if tracker:
            tracker.end_run()
        sys.exit(1)


if __name__ == "__main__":
    main()