"""
Model factory for creating specialist models from configuration.

Provides a unified interface to instantiate any specialist model
with proper device placement and configuration.
"""

from typing import Dict, Any, Optional, Union
import torch
import torch.nn as nn

from src.models.chest_model import ChestXrayModel, create_chest_model
from src.models.skin_model import SkinLesionModel, create_skin_model
from src.models.retina_model import RetinaDRModel, create_retina_model
from src.models.brain_model import BrainMRIModel, create_brain_model
from src.models.bone_model import BoneXRayModel, create_bone_model
from src.models.ultrasound_model import BreastUltrasoundModel, create_ultrasound_model
from src.models.pathology_model import PathologyModel, create_pathology_model
from src.utils.reproducibility import get_device


# Modality to model class mapping
MODEL_REGISTRY = {
    "chest": ChestXrayModel,
    "skin": SkinLesionModel,
    "retina": RetinaDRModel,
    "brain": BrainMRIModel,
    "bone": BoneXRayModel,
    "ultrasound": BreastUltrasoundModel,
    "pathology": PathologyModel,
}

MODEL_FACTORY_FUNCS = {
    "chest": create_chest_model,
    "skin": create_skin_model,
    "retina": create_retina_model,
    "brain": create_brain_model,
    "bone": create_bone_model,
    "ultrasound": create_ultrasound_model,
    "pathology": create_pathology_model,
}

DEFAULT_CONFIGS = {
    "chest": {
        "num_classes": 8,
        "dropout_rate": 0.3,
        "pretrained": True,
        "freeze_backbone": False,
        "class_names": [
            "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
            "Mass", "Nodule", "Pneumonia", "Pneumothorax"
        ]
    },
    "skin": {
        "num_classes": 7,
        "dropout_rate": 0.4,
        "pretrained": True,
        "freeze_backbone": False,
        "class_names": ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"]
    },
    "retina": {
        "num_classes": 5,
        "dropout_rate": 0.3,
        "pretrained": True,
        "freeze_backbone": False,
        "class_names": [
            "No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR"
        ],
        "use_ordinal": False
    },
    "brain": {
        "num_classes": 3,
        "dropout_rate": 0.3,
        "pretrained": True,
        "freeze_backbone": False,
        "class_names": ["Normal", "Tumor", "Stroke"]
    },
    "bone": {
        "num_classes": 2,
        "dropout_rate": 0.3,
        "pretrained": True,
        "freeze_backbone": False,
        "class_names": ["Normal", "Abnormal"]
    },
    "ultrasound": {
        "num_classes": 3,
        "dropout_rate": 0.3,
        "pretrained": True,
        "freeze_backbone": False,
        "class_names": ["Normal", "Benign", "Malignant"]
    },
    "pathology": {
        "num_classes": 2,
        "dropout_rate": 0.3,
        "pretrained": True,
        "freeze_backbone": False,
        "class_names": ["Normal", "Cancer"]
    }
}


def create_model(
    modality: str,
    config: Optional[Dict[str, Any]] = None,
    device: Optional[Union[str, torch.device]] = None
) -> nn.Module:
    """
    Create and initialize a specialist model.

    Args:
        modality: One of 'chest', 'skin', 'retina', 'brain', 'bone', 'ultrasound', 'pathology'.
        config: Optional configuration dictionary. Merged with defaults.
        device: Target device ('cuda', 'cpu', or torch.device). Auto-detect if None.

    Returns:
        Initialized model on the specified device.

    Raises:
        ValueError: If modality is unknown.
    """
    modality = modality.lower()

    if modality not in MODEL_FACTORY_FUNCS:
        raise ValueError(
            f"Unknown modality: {modality}. "
            f"Supported: {list(MODEL_FACTORY_FUNCS.keys())}"
        )

    # Merge with default config
    final_config = DEFAULT_CONFIGS[modality].copy()
    if config:
        final_config.update(config)

    # Create model
    model = MODEL_FACTORY_FUNCS[modality](final_config)

    # Determine device
    if device is None:
        device_str, _, _ = get_device()
        device = torch.device(device_str)
    elif isinstance(device, str):
        device = torch.device(device)

    # Move to device
    model = model.to(device)

    return model


def get_model_class(modality: str) -> type:
    """
    Get the model class for a modality.

    Args:
        modality: One of 'chest', 'skin', 'retina', 'brain', 'bone', 'ultrasound', 'pathology'.

    Returns:
        Model class.

    Raises:
        ValueError: If modality is unknown.
    """
    modality = modality.lower()
    if modality not in MODEL_REGISTRY:
        raise ValueError(f"Unknown modality: {modality}")
    return MODEL_REGISTRY[modality]


def load_model_from_checkpoint(
    checkpoint_path: str,
    modality: str,
    config: Optional[Dict[str, Any]] = None,
    device: Optional[Union[str, torch.device]] = None,
    strict: bool = True
) -> nn.Module:
    """
    Load model from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file.
        modality: Model modality ('chest', 'skin', 'retina', 'brain', 'bone', 'ultrasound', 'pathology').
        config: Model configuration (must match checkpoint).
        device: Target device.
        strict: Whether to enforce exact key matching.

    Returns:
        Loaded model.
    """
    model = create_model(modality, config, device)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle different checkpoint formats
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=strict)

    return model


def save_checkpoint(
    model: nn.Module,
    path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    metrics: Optional[Dict[str, float]] = None,
    config: Optional[Dict[str, Any]] = None
) -> None:
    """
    Save model checkpoint with metadata.

    Args:
        model: Model to save.
        path: Output path.
        optimizer: Optional optimizer state.
        epoch: Current epoch.
        metrics: Validation metrics.
        config: Model configuration.
    """
    checkpoint = {
        "model_state_dict": model.state_dict(),
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    if epoch is not None:
        checkpoint["epoch"] = epoch

    if metrics is not None:
        checkpoint["metrics"] = metrics

    if config is not None:
        checkpoint["config"] = config

    torch.save(checkpoint, path)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count model parameters.

    Args:
        model: PyTorch model.

    Returns:
        Dictionary with 'total', 'trainable', 'non_trainable' counts.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total - trainable

    return {
        "total": total,
        "trainable": trainable,
        "non_trainable": non_trainable
    }


def print_model_summary(model: nn.Module, input_size: tuple = (1, 3, 224, 224)) -> None:
    """
    Print model architecture summary.

    Args:
        model: PyTorch model.
        input_size: Input tensor size for shape inference.
    """
    print("=" * 60)
    print(f"Model: {model.__class__.__name__}")
    print("=" * 60)

    params = count_parameters(model)
    print(f"Total parameters:     {params['total']:,}")
    print(f"Trainable parameters: {params['trainable']:,}")
    print(f"Non-trainable:        {params['non_trainable']:,}")
    print("-" * 60)

    # Try to infer output shape
    model.eval()
    with torch.no_grad():
        device = next(model.parameters()).device
        dummy_input = torch.randn(*input_size).to(device)
        try:
            output = model(dummy_input)
            print(f"Input shape:  {input_size}")
            print(f"Output shape: {tuple(output.shape)}")
        except Exception as e:
            print(f"Could not infer output shape: {e}")

    print("=" * 60)


# Convenience function for quick model creation
def quick_model(
    modality: str,
    num_classes: Optional[int] = None,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    device: Optional[Union[str, torch.device]] = None
) -> nn.Module:
    """
    Quick model creation with minimal config.

    Args:
        modality: 'chest', 'skin', 'retina', 'brain', 'bone', 'ultrasound', 'pathology'.
        num_classes: Override default number of classes.
        pretrained: Use pretrained weights.
        freeze_backbone: Freeze backbone.
        device: Target device.

    Returns:
        Initialized model.
    """
    config = {}
    if num_classes is not None:
        config["num_classes"] = num_classes
    config["pretrained"] = pretrained
    config["freeze_backbone"] = freeze_backbone

    return create_model(modality, config, device)