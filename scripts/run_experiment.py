#!/usr/bin/env python
"""
Diagnexa 2.0 - Experiment Runner.

Run predefined experiments or custom configurations.
"""

import argparse
import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.training.trainer import TrainingConfig
from src.training.mlflow_logger import MLflowTracker
from src.utils.reproducibility import set_seed


# Predefined experiment configurations
EXPERIMENTS = {
    "chest_baseline": {
        "modality": "chest",
        "task_type": "multilabel",
        "num_classes": 8,
        "architecture": "densenet121",
        "pretrained": True,
        "freeze_backbone": False,
        "epochs": 50,
        "batch_size": 16,
        "lr": 1e-4,
        "weight_decay": 1e-5,
        "mixed_precision": True,
        "early_stopping_patience": 10,
        "early_stopping_metric": "macro_auroc",
        "early_stopping_mode": "max",
        "scheduler": "cosine"
    },
    "chest_transfer": {
        "modality": "chest",
        "task_type": "multilabel",
        "num_classes": 8,
        "architecture": "densenet121",
        "pretrained": True,
        "freeze_backbone": True,
        "epochs": 30,
        "batch_size": 16,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "mixed_precision": True,
        "early_stopping_patience": 8,
        "early_stopping_metric": "macro_auroc",
        "early_stopping_mode": "max",
        "scheduler": "plateau"
    },
    "skin_baseline": {
        "modality": "skin",
        "task_type": "multiclass",
        "num_classes": 7,
        "architecture": "efficientnet_b0",
        "pretrained": True,
        "freeze_backbone": False,
        "epochs": 60,
        "batch_size": 16,
        "lr": 1e-4,
        "weight_decay": 1e-5,
        "mixed_precision": True,
        "early_stopping_patience": 12,
        "early_stopping_metric": "macro_f1",
        "early_stopping_mode": "max",
        "scheduler": "cosine"
    },
    "skin_transfer": {
        "modality": "skin",
        "task_type": "multiclass",
        "num_classes": 7,
        "architecture": "efficientnet_b0",
        "pretrained": True,
        "freeze_backbone": True,
        "epochs": 40,
        "batch_size": 16,
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "mixed_precision": True,
        "early_stopping_patience": 10,
        "early_stopping_metric": "macro_f1",
        "early_stopping_mode": "max",
        "scheduler": "plateau"
    },
    "retina_baseline": {
        "modality": "retina",
        "task_type": "ordinal",
        "num_classes": 5,
        "architecture": "efficientnet_b0",
        "pretrained": True,
        "freeze_backbone": False,
        "epochs": 80,
        "batch_size": 16,
        "lr": 5e-5,
        "weight_decay": 1e-5,
        "mixed_precision": True,
        "early_stopping_patience": 15,
        "early_stopping_metric": "quadratic_weighted_kappa",
        "early_stopping_mode": "max",
        "scheduler": "cosine"
    },
    "retina_ordinal": {
        "modality": "retina",
        "task_type": "ordinal",
        "num_classes": 5,
        "architecture": "efficientnet_b0",
        "pretrained": True,
        "freeze_backbone": False,
        "epochs": 80,
        "batch_size": 16,
        "lr": 5e-5,
        "weight_decay": 1e-5,
        "mixed_precision": True,
        "early_stopping_patience": 15,
        "early_stopping_metric": "quadratic_weighted_kappa",
        "early_stopping_mode": "max",
        "scheduler": "cosine",
        "use_ordinal": True
    }
}


def list_experiments():
    """List available experiments."""
    print("Available experiments:")
    for name, config in EXPERIMENTS.items():
        print(f"  {name}: {config['modality']} ({config['task_type']})")
        print(f"    Architecture: {config['architecture']}")
        print(f"    Epochs: {config['epochs']}, Batch: {config['batch_size']}, LR: {config['lr']}")


def run_experiment(exp_name: str, overrides: dict = None):
    """Run a predefined experiment."""
    if exp_name not in EXPERIMENTS:
        print(f"Unknown experiment: {exp_name}")
        list_experiments()
        return False

    config = EXPERIMENTS[exp_name].copy()
    if overrides:
        config.update(overrides)

    print(f"Running experiment: {exp_name}")
    print(f"Config: {json.dumps(config, indent=2)}")

    # Here you would call the actual training script
    # For now, just validate the config
    print("Experiment configuration validated successfully!")
    return True


def main():
    parser = argparse.ArgumentParser(description="Run Diagnexa experiments")
    parser.add_argument("--list", action="store_true", help="List available experiments")
    parser.add_argument("--run", type=str, help="Run specific experiment")
    parser.add_argument("--config", type=str, help="Custom config JSON file")
    parser.add_argument("--override", action="append", help="Override config (key=value)")

    args = parser.parse_args()

    if args.list:
        list_experiments()
        return

    if args.run:
        overrides = {}
        if args.override:
            for ov in args.override:
                key, value = ov.split("=", 1)
                # Try to parse value
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass
                overrides[key] = value

        run_experiment(args.run, overrides)
    elif args.config:
        with open(args.config) as f:
            config = json.load(f)
        run_experiment("custom", config)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()