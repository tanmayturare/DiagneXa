"""
Histopathology Dataset for tissue classification.

Supports binary (Normal vs. Cancer) or multi-class cancer subtyping
(e.g., BRACS, CAMELYON16, TCGA datasets) using H&E stained slides.
"""

from typing import Dict, List, Optional
import pandas as pd
import torch
import numpy as np
import albumentations as A

from src.data.loaders.base_dataset import BaseMedicalDataset, MultiClassDatasetMixin
from src.data.preprocessing.transforms import get_pathology_transforms


# Default binary classes for histopathology
DEFAULT_PATHOLOGY_CLASSES = ["Normal", "Cancer"]


class PathologyDataset(BaseMedicalDataset, MultiClassDatasetMixin):
    """
    Dataset for Histopathology tissue classification.

    Expected CSV columns:
    - image_id / image_path: Image filename (patch or WSI region)
    - patient_id: Patient identifier
    - dx / diagnosis / label: Single class label (e.g., 'Normal', 'Cancer')

    Histopathology slides are H&E stained; transforms apply stain-aware
    color jitter and H&E normalization.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str,
        class_names: Optional[List[str]] = None,
        label_column: str = "dx",
        label_format: str = "single",
        image_column: str = "image_path",
        patient_id_column: str = "patient_id",
        train: bool = True,
        image_size: tuple = (224, 224),
        transforms: Optional[A.Compose] = None,
        **kwargs
    ):
        """
        Initialize Histopathology dataset.

        Args:
            dataframe: DataFrame with image paths and labels.
            image_dir: Root directory containing images (patches or WSI tiles).
            class_names: List of class names (default: 2 binary classes).
            label_column: Column containing class label.
            label_format: "single" for one column, "onehot" for one-hot columns.
            image_column: Column with image filenames.
            patient_id_column: Column with patient IDs.
            train: If True, use training transforms.
            image_size: Target image resolution.
            transforms: Custom Albumentations transforms.
            **kwargs: Passed to base class.
        """
        self.class_names = class_names or DEFAULT_PATHOLOGY_CLASSES
        self.label_column = label_column
        self.label_format = label_format

        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

        if transforms is None:
            transforms = get_pathology_transforms(train=train, image_size=image_size)

        df = self._prepare_dataframe(dataframe.copy())

        super().__init__(
            dataframe=df,
            image_dir=image_dir,
            image_column=image_column,
            patient_id_column=patient_id_column,
            transforms=transforms,
            **kwargs
        )

    def _prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare dataframe based on label format."""
        if self.label_format == "single":
            if self.label_column not in df.columns:
                for alt in ["dx", "diagnosis", "label", "class", "target", "target_label"]:
                    if alt in df.columns:
                        self.label_column = alt
                        break
                else:
                    raise ValueError(f"Label column '{self.label_column}' not found. Available: {df.columns.tolist()}")
        elif self.label_format == "onehot":
            missing = [c for c in self.class_names if c not in df.columns]
            if missing:
                raise ValueError(f"Missing one-hot columns: {missing}")
        return df

    def _parse_labels(self, row: pd.Series) -> torch.Tensor:
        """Parse multi-class / binary target to a long tensor with the class index."""
        if self.label_format == "single":
            return self._parse_multiclass(row, self.label_column, self.class_to_idx)
        else:
            onehot = row[self.class_names].values.astype(float)
            idx = np.argmax(onehot)
            return torch.tensor(idx, dtype=torch.long)

    def get_class_names(self) -> List[str]:
        return self.class_names

    def get_num_classes(self) -> int:
        return len(self.class_names)

    def get_class_distribution(self) -> Dict[str, int]:
        """Get count of samples per class."""
        if self.label_format == "single":
            counts = self.dataframe[self.label_column].value_counts()
            return {cls: int(counts.get(cls, 0)) for cls in self.class_names}
        else:
            return {cls: int(self.dataframe[cls].sum()) for cls in self.class_names}

    def get_class_weights(self, method: str = "balanced") -> torch.Tensor:
        """Compute class weights for imbalanced data."""
        dist = self.get_class_distribution()
        total = sum(dist.values())
        weights = []
        for class_name in self.class_names:
            count = dist[class_name]
            if count == 0:
                weight = 1.0
            elif method == "balanced":
                weight = total / (len(self.class_names) * count)
            elif method == "sqrt":
                weight = np.sqrt(total / (len(self.class_names) * count))
            else:
                weight = 1.0
            weights.append(weight)
        weights = np.array(weights)
        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)
