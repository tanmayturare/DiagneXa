"""
Chest X-Ray Dataset for multi-label classification.

Supports NIH ChestX-ray14 and CheXpert style datasets with
multi-label pathology annotations.
"""

from typing import Dict, List, Optional, Union
import pandas as pd
import torch
import numpy as np
import albumentations as A

from src.data.loaders.base_dataset import BaseMedicalDataset, MultiLabelDatasetMixin
from src.data.preprocessing.transforms import get_chest_transforms


# Default pathology classes for NIH ChestX-ray14 (8 class subset)
DEFAULT_CHEST_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax"
]

# CheXpert competition classes (5 core + 9 additional)
CHEXPERT_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
    "Enlarged Cardiomediastinum",
    "Lung Opacity",
    "Lung Lesion",
    "Pneumonia",
    "Pneumothorax",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding"
]


class ChestXrayDataset(BaseMedicalDataset, MultiLabelDatasetMixin):
    """
    Dataset for Chest X-Ray multi-label classification.

    Expected CSV columns:
    - image_path: Relative path to image file
    - patient_id: Patient identifier
    - One column per pathology (binary 0/1) OR single 'labels' column with
      space-separated pathology names

    Supports both NIH ChestX-ray14 and CheXpert formats.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str,
        class_names: Optional[List[str]] = None,
        label_columns: Optional[List[str]] = None,
        label_format: str = "columns",  # "columns" or "multilabel_string"
        label_separator: str = "|",
        image_column: str = "image_path",
        patient_id_column: str = "patient_id",
        train: bool = True,
        image_size: tuple = (224, 224),
        transforms: Optional[A.Compose] = None,
        **kwargs
    ):
        """
        Initialize Chest X-Ray dataset.

        Args:
            dataframe: DataFrame with image paths and labels.
            image_dir: Root directory containing images.
            class_names: List of pathology class names (default: 8 NIH classes).
            label_columns: Specific columns to use as labels (if None, uses class_names).
            label_format: "columns" for one column per class, "multilabel_string" for
                single column with separated labels.
            label_separator: Separator for multilabel_string format.
            image_column: Column with image filenames.
            patient_id_column: Column with patient IDs.
            train: If True, use training transforms.
            image_size: Target image resolution.
            transforms: Custom Albumentations transforms (overrides train/image_size).
            **kwargs: Passed to base class.
        """
        self.class_names = class_names or DEFAULT_CHEST_CLASSES
        self.label_format = label_format
        self.label_separator = label_separator

        # Determine label columns
        if label_columns is not None:
            self.label_columns = label_columns
        elif label_format == "columns":
            # Use class names as column names
            self.label_columns = self.class_names
        else:
            # For multilabel_string, label_columns should point to the single label column
            # This will be overridden in _prepare_dataframe
            self.label_columns = ["labels"]

        # Build transforms if not provided
        if transforms is None:
            transforms = get_chest_transforms(
                train=train,
                image_size=image_size
            )

        # Prepare dataframe for multi-label format
        df = self._prepare_dataframe(dataframe.copy())

        super().__init__(
            dataframe=df,
            image_dir=image_dir,
            image_column=image_column,
            patient_id_column=patient_id_column,
            transforms=transforms,
            label_columns=self.label_columns,
            **kwargs
        )

    def _prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare dataframe based on label format."""
        if self.label_format == "multilabel_string":
            # Convert single label column to binary columns
            label_col = self.label_columns[0] if self.label_columns else "labels"
            if label_col in df.columns:
                for class_name in self.class_names:
                    df[class_name] = df[label_col].apply(
                        lambda x: 1.0 if class_name in str(x).split(self.label_separator) else 0.0
                    )
        elif self.label_format == "columns":
            # Ensure label columns exist and are numeric
            for col in self.label_columns:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
                    # Clip to [0, 1] for safety
                    df[col] = df[col].clip(0, 1)

        return df

    def _parse_labels(self, row: pd.Series) -> torch.Tensor:
        """
        Parse multi-label targets.

        Returns:
            Float tensor of shape (num_classes,) with 0/1 values.
        """
        # Use class_names as the label columns (they were created in _prepare_dataframe)
        return self._parse_multilabel(row, self.class_names)

    def get_class_names(self) -> List[str]:
        return self.class_names

    def get_num_classes(self) -> int:
        return len(self.class_names)

    def get_label_distribution(self) -> Dict[str, float]:
        """
        Get positive rate for each class.

        Returns:
            Dict mapping class name to positive rate.
        """
        labels_matrix = self.get_labels_matrix()
        return {
            class_name: float(labels_matrix[:, i].mean())
            for i, class_name in enumerate(self.class_names)
        }

    def get_class_weights(self, method: str = "balanced") -> torch.Tensor:
        """
        Compute class weights for imbalanced multi-label data.

        Args:
            method: "balanced" for inverse frequency, "sqrt" for sqrt inverse.

        Returns:
            Tensor of shape (num_classes,) with weights.
        """
        dist = self.get_label_distribution()
        weights = []

        for class_name in self.class_names:
            pos_rate = dist[class_name]
            if pos_rate == 0:
                weight = 1.0
            elif method == "balanced":
                weight = (1.0 - pos_rate) / (pos_rate + 1e-8)
            elif method == "sqrt":
                weight = np.sqrt((1.0 - pos_rate) / (pos_rate + 1e-8))
            else:
                weight = 1.0
            weights.append(weight)

        # Normalize
        weights = np.array(weights)
        weights = weights / weights.mean()

        return torch.tensor(weights, dtype=torch.float32)


class CheXpertDataset(ChestXrayDataset):
    """
    CheXpert-specific dataset with uncertainty handling.

    CheXpert labels: 1 = positive, 0 = negative, -1 = uncertain, NaN = not mentioned
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str,
        uncertainty_policy: str = "ones",  # "ones", "zeros", "ignore"
        class_names: Optional[List[str]] = None,
        **kwargs
    ):
        """
        Initialize CheXpert dataset.

        Args:
            dataframe: CheXpert format DataFrame.
            image_dir: Root directory containing images.
            uncertainty_policy: How to handle -1 (uncertain) labels:
                "ones" = treat as positive (U-Ones)
                "zeros" = treat as negative (U-Zeros)
                "ignore" = mask out in loss (requires custom loss)
            class_names: List of class names (default: 14 CheXpert classes).
            **kwargs: Passed to parent.
        """
        self.uncertainty_policy = uncertainty_policy
        class_names = class_names or CHEXPERT_CLASSES

        # Process uncertainty FIRST before parent initialization
        # (parent clips to [0,1] which would lose -1)
        df = dataframe.copy()
        self._process_uncertainty_inplace(df)

        # Use available class columns
        label_columns = [c for c in class_names if c in df.columns]

        super().__init__(
            dataframe=df,
            image_dir=image_dir,
            class_names=class_names,
            label_columns=label_columns,
            label_format="columns",
            **kwargs
        )

    def _process_uncertainty_inplace(self, df: pd.DataFrame) -> None:
        """Convert uncertain labels (-1) based on policy, in place."""
        if self.uncertainty_policy == "ignore":
            # Keep as -1 for masking in loss
            return

        for col in df.columns:
            if col in CHEXPERT_CLASSES:
                if self.uncertainty_policy == "ones":
                    # U-Ones: -1 -> 1
                    df[col] = df[col].replace(-1, 1)
                elif self.uncertainty_policy == "zeros":
                    # U-Zeros: -1 -> 0
                    df[col] = df[col].replace(-1, 0)

                # Ensure NaN -> 0
                df[col] = df[col].fillna(0)

    def _process_uncertainty(self) -> None:
        """Convert uncertain labels (-1) based on policy."""
        # Already processed in __init__
        pass