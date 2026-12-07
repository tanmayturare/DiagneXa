"""
Skin Lesion Dataset for multi-class classification.

Supports ISIC, HAM10000, and similar dermoscopy datasets with
single-label multi-class annotations.
"""

from typing import Dict, List, Optional
import pandas as pd
import torch
import numpy as np
import albumentations as A

from src.data.loaders.base_dataset import BaseMedicalDataset, MultiClassDatasetMixin
from src.data.preprocessing.transforms import get_skin_transforms, HairRemoval


# HAM10000 / ISIC standard classes (7 classes)
DEFAULT_SKIN_CLASSES = [
    "mel",      # Melanoma
    "nv",       # Melanocytic nevus
    "bcc",      # Basal cell carcinoma
    "akiec",    # Actinic keratosis / intraepithelial carcinoma
    "bkl",      # Benign keratosis-like lesions
    "df",       # Dermatofibroma
    "vasc"      # Vascular lesions
]

# Full ISIC 2019 classes (8 classes + unknown)
ISIC_2019_CLASSES = [
    "mel",
    "nv",
    "bcc",
    "ak",
    "bkl",
    "df",
    "vasc",
    "scc",      # Squamous cell carcinoma
    "unk"       # Unknown
]


class SkinLesionDataset(BaseMedicalDataset, MultiClassDatasetMixin):
    """
    Dataset for Skin Lesion multi-class classification.

    Expected CSV columns (HAM10000 style):
    - image_id / image_path: Image filename
    - patient_id / lesion_id: Patient or lesion identifier
    - dx / diagnosis: Single class label (e.g., 'mel', 'nv', 'bcc', etc.)
    - Optional metadata: age, sex, localization, etc.

    Or ISIC style with one-hot columns.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str,
        class_names: Optional[List[str]] = None,
        label_column: str = "dx",  # Column with class label
        label_format: str = "single",  # "single" or "onehot"
        image_column: str = "image_path",
        patient_id_column: str = "patient_id",
        train: bool = True,
        image_size: tuple = (224, 224),
        use_hair_removal: bool = False,
        hair_removal_kernel: int = 17,
        transforms: Optional[A.Compose] = None,
        **kwargs
    ):
        """
        Initialize Skin Lesion dataset.

        Args:
            dataframe: DataFrame with image paths and labels.
            image_dir: Root directory containing images.
            class_names: List of class names (default: 7 HAM10000 classes).
            label_column: Column containing class label (for single-label format).
            label_format: "single" for single column with class name,
                "onehot" for one-hot encoded columns.
            image_column: Column with image filenames.
            patient_id_column: Column with patient IDs.
            train: If True, use training transforms.
            image_size: Target image resolution.
            use_hair_removal: Apply hair removal preprocessing.
            hair_removal_kernel: Kernel size for hair removal.
            transforms: Custom Albumentations transforms.
            **kwargs: Passed to base class.
        """
        self.class_names = class_names or DEFAULT_SKIN_CLASSES
        self.label_column = label_column
        self.label_format = label_format
        self.use_hair_removal = use_hair_removal

        # Build class to index mapping
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

        # Hair removal preprocessor
        self.hair_removal = HairRemoval(kernel_size=hair_removal_kernel) if use_hair_removal else None

        # Build transforms if not provided
        if transforms is None:
            transforms = get_skin_transforms(
                train=train,
                image_size=image_size
            )

        # Prepare dataframe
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
            # Ensure label column exists
            if self.label_column not in df.columns:
                # Try common alternatives
                for alt in ["dx", "diagnosis", "label", "class", "target"]:
                    if alt in df.columns:
                        self.label_column = alt
                        break
                else:
                    raise ValueError(f"Label column '{self.label_column}' not found. Available: {df.columns.tolist()}")

            # Validate labels
            unknown_labels = set(df[self.label_column].unique()) - set(self.class_names)
            if unknown_labels:
                logger.warning(f"Unknown labels found: {unknown_labels}. These will cause errors.")

        elif self.label_format == "onehot":
            # Verify one-hot columns exist
            missing = [c for c in self.class_names if c not in df.columns]
            if missing:
                raise ValueError(f"Missing one-hot columns: {missing}")

        return df

    def _parse_labels(self, row: pd.Series) -> torch.Tensor:
        """
        Parse multi-class target.

        Returns:
            Long tensor with class index.
        """
        if self.label_format == "single":
            return self._parse_multiclass(row, self.label_column, self.class_to_idx)
        else:
            # One-hot: find index of 1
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
        """
        Compute class weights for imbalanced data.

        Args:
            method: "balanced" for inverse frequency, "sqrt" for sqrt inverse.

        Returns:
            Tensor of shape (num_classes,) with weights.
        """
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

        # Normalize
        weights = np.array(weights)
        weights = weights / weights.mean()

        return torch.tensor(weights, dtype=torch.float32)

    def _load_image(self, index: int) -> np.ndarray:
        """Load image with optional hair removal."""
        image = super()._load_image(index)

        if self.hair_removal is not None:
            image = self.hair_removal(image)

        return image


class ISIC2019Dataset(SkinLesionDataset):
    """
    ISIC 2019 specific dataset.

    Handles the ISIC 2019 challenge format with 8 classes + unknown.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str,
        **kwargs
    ):
        super().__init__(
            dataframe=dataframe,
            image_dir=image_dir,
            class_names=ISIC_2019_CLASSES,
            **kwargs
        )


class HAM10000Dataset(SkinLesionDataset):
    """
    HAM10000 specific dataset.

    Handles the HAM10000 dataset format with 7 classes.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str,
        metadata_path: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize HAM10000 dataset.

        Args:
            dataframe: Main DataFrame (HAM10000_metadata.csv).
            image_dir: Directory with images (HAM10000_images_part1 + part2).
            metadata_path: Optional path to metadata CSV if not provided in dataframe.
            **kwargs: Passed to parent.
        """
        # HAM10000 uses 'dx' for diagnosis and 'lesion_id' for patient/lesion ID
        kwargs.setdefault('label_column', 'dx')
        kwargs.setdefault('patient_id_column', 'lesion_id')
        kwargs.setdefault('image_column', 'image_id')

        super().__init__(
            dataframe=dataframe,
            image_dir=image_dir,
            class_names=DEFAULT_SKIN_CLASSES,
            **kwargs
        )

        # Ensure image_id has extension
        if 'image_id' in self.dataframe.columns:
            self.dataframe['image_id'] = self.dataframe['image_id'].apply(
                lambda x: f"{x}.jpg" if not x.endswith('.jpg') else x
            )