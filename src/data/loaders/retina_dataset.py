"""
Retinal Dataset for ordinal severity grading (Diabetic Retinopathy).

Supports APTOS 2019, EyePACS, Messidor, and similar fundus photography
datasets with 5-level ordinal DR severity grades.
"""

from typing import Dict, List, Optional
import pandas as pd
import torch
import numpy as np
import albumentations as A

from src.data.loaders.base_dataset import BaseMedicalDataset, OrdinalDatasetMixin
from src.data.preprocessing.transforms import get_retina_transforms, BenGrahamPreprocessor


# Standard 5-level DR severity grades
DEFAULT_RETINA_CLASSES = [
    "No_DR",           # 0 - No diabetic retinopathy
    "Mild",            # 1 - Mild NPDR
    "Moderate",        # 2 - Moderate NPDR
    "Severe",          # 3 - Severe NPDR
    "Proliferative_DR" # 4 - Proliferative DR
]

# Alternative naming conventions
APTOS_CLASSES = [
    "No_DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative_DR"
]

EYEPACS_CLASSES = [
    "No_DR",
    "Mild_NPDR",
    "Moderate_NPDR",
    "Severe_NPDR",
    "Proliferative_DR"
]


class RetinaDataset(BaseMedicalDataset, OrdinalDatasetMixin):
    """
    Dataset for Retinal Diabetic Retinopathy ordinal grading.

    Expected CSV columns (APTOS/EyePACS style):
    - id_code / image_path: Image filename
    - patient_id / id_code: Patient identifier (may need extraction)
    - diagnosis / level / grade: Ordinal severity 0-4

    Task: Ordinal classification (5 levels) - use CrossEntropy or ordinal losses.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str,
        class_names: Optional[List[str]] = None,
        label_column: str = "diagnosis",  # Column with ordinal label (0-4 or string)
        label_format: str = "ordinal",    # "ordinal" for 0-4 int, "string" for class names
        image_column: str = "image_path",
        patient_id_column: str = "patient_id",
        train: bool = True,
        image_size: tuple = (256, 256),
        use_ben_graham: bool = True,
        ben_graham_sigma: int = 30,
        crop_black_border: bool = True,
        crop_tolerance: int = 7,
        transforms: Optional[A.Compose] = None,
        **kwargs
    ):
        """
        Initialize Retina dataset.

        Args:
            dataframe: DataFrame with image paths and ordinal labels.
            image_dir: Root directory containing fundus images.
            class_names: List of class names (default: 5 DR severity levels).
            label_column: Column containing ordinal label.
            label_format: "ordinal" for integer 0-4, "string" for class names.
            image_column: Column with image filenames.
            patient_id_column: Column with patient IDs.
            train: If True, use training transforms.
            image_size: Target image resolution.
            use_ben_graham: Apply Ben Graham preprocessing.
            ben_graham_sigma: Sigma for Ben Graham Gaussian blur.
            crop_black_border: Remove black borders from fundus images.
            crop_tolerance: Threshold for black border detection.
            transforms: Custom Albumentations transforms.
            **kwargs: Passed to base class.
        """
        self.class_names = class_names or DEFAULT_RETINA_CLASSES
        self.label_column = label_column
        self.label_format = label_format
        self.use_ben_graham = use_ben_graham

        # Build class to index mapping (ensures correct ordinal ordering)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

        # Ben Graham preprocessor
        self.ben_graham = BenGrahamPreprocessor(
            target_size=image_size,
            sigma=ben_graham_sigma,
            crop_tolerance=crop_tolerance
        ) if use_ben_graham else None

        # Store patient_id_column for use in _prepare_dataframe
        self.patient_id_column = patient_id_column

        # Build transforms if not provided
        if transforms is None:
            transforms = get_retina_transforms(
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
        if self.label_format == "ordinal":
            # Ensure label column exists and is numeric
            if self.label_column not in df.columns:
                # Try common alternatives
                for alt in ["diagnosis", "level", "grade", "target", "label", "dr_level"]:
                    if alt in df.columns:
                        self.label_column = alt
                        break
                else:
                    raise ValueError(f"Label column '{self.label_column}' not found. Available: {df.columns.tolist()}")

            # Convert to numeric
            df[self.label_column] = pd.to_numeric(df[self.label_column], errors='coerce')

            # Validate range
            invalid = df[~df[self.label_column].between(0, len(self.class_names) - 1)]
            if len(invalid) > 0:
                logger.warning(f"Found {len(invalid)} samples with invalid ordinal labels. Clipping to valid range.")
                df[self.label_column] = df[self.label_column].clip(0, len(self.class_names) - 1)

        elif self.label_format == "string":
            # Convert string labels to ordinal indices
            if self.label_column not in df.columns:
                raise ValueError(f"Label column '{self.label_column}' not found.")

            # Map string labels to indices
            def map_label(x):
                x = str(x).strip()
                if x in self.class_to_idx:
                    return self.class_to_idx[x]
                # Try case-insensitive match
                for cls, idx in self.class_to_idx.items():
                    if cls.lower() == x.lower():
                        return idx
                return 0  # Default to No_DR

            df[self.label_column] = df[self.label_column].apply(map_label)

        # Extract patient_id from id_code if needed (APTOS format: "patient_side")
        if self.patient_id_column not in df.columns and 'id_code' in df.columns:
            # APTOS format: "patient_side" e.g., "0_left", "0_right"
            df[self.patient_id_column] = df['id_code'].apply(lambda x: str(x).split('_')[0])

        return df

    def _parse_labels(self, row: pd.Series) -> torch.Tensor:
        """
        Parse ordinal target.

        Returns:
            Long tensor with ordinal index (0-4).
        """
        label = row[self.label_column]

        # If label is already integer (ordinal format), use directly
        if isinstance(label, (int, np.integer)):
            label_idx = int(label)
            # Clip to valid range
            label_idx = np.clip(label_idx, 0, len(self.class_names) - 1)
            return torch.tensor(label_idx, dtype=torch.long)

        # If label is string (string format), map to index
        return self._parse_ordinal(row, self.label_column, self.class_to_idx)

    def get_class_names(self) -> List[str]:
        return self.class_names

    def get_num_classes(self) -> int:
        return len(self.class_names)

    def get_class_distribution(self) -> Dict[str, int]:
        """Get count of samples per severity level."""
        counts = self.dataframe[self.label_column].value_counts().sort_index()
        return {self.class_names[i]: int(counts.get(i, 0)) for i in range(len(self.class_names))}

    def get_class_weights(self, method: str = "balanced") -> torch.Tensor:
        """
        Compute class weights for imbalanced ordinal data.

        Args:
            method: "balanced" for inverse frequency, "sqrt" for sqrt inverse,
                   "effective" for effective number of samples.

        Returns:
            Tensor of shape (num_classes,) with weights.
        """
        dist = self.get_class_distribution()
        total = sum(dist.values())
        weights = []

        for i, class_name in enumerate(self.class_names):
            count = dist[class_name]
            if count == 0:
                weight = 1.0
            elif method == "balanced":
                weight = total / (len(self.class_names) * count)
            elif method == "sqrt":
                weight = np.sqrt(total / (len(self.class_names) * count))
            elif method == "effective":
                # Effective number of samples: (1 - beta^n) / (1 - beta)
                beta = 0.9999
                effective_num = (1 - beta ** count) / (1 - beta)
                weight = 1.0 / effective_num
            else:
                weight = 1.0
            weights.append(weight)

        # Normalize
        weights = np.array(weights)
        weights = weights / weights.mean()

        return torch.tensor(weights, dtype=torch.float32)

    def get_ordinal_weights(self) -> torch.Tensor:
        """
        Get weights for ordinal regression (e.g., CORAL, OL).

        Returns:
            Tensor for ordinal loss weighting.
        """
        # For CORAL: weights based on cumulative distribution
        dist = self.get_class_distribution()
        cumulative = np.cumsum([dist[c] for c in self.class_names])
        total = sum(dist.values())

        weights = []
        for i in range(len(self.class_names) - 1):
            # Weight for threshold i (class > i)
            pos = total - cumulative[i]
            neg = cumulative[i]
            if pos == 0:
                w = 1.0
            else:
                w = neg / pos
            weights.append(w)

        weights = np.array(weights)
        weights = weights / weights.mean()

        return torch.tensor(weights, dtype=torch.float32)

    def _load_image(self, index: int) -> np.ndarray:
        """Load image with Ben Graham preprocessing."""
        image = super()._load_image(index)

        if self.ben_graham is not None:
            image = self.ben_graham(image)

        return image


class APTOSDataset(RetinaDataset):
    """
    APTOS 2019 specific dataset.

    Handles the APTOS 2019 Kaggle competition format.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str,
        **kwargs
    ):
        # APTOS uses 'id_code' for image and 'diagnosis' for label (0-4)
        kwargs.setdefault('image_column', 'id_code')
        kwargs.setdefault('label_column', 'diagnosis')
        kwargs.setdefault('label_format', 'ordinal')
        kwargs.setdefault('patient_id_column', 'patient_id')

        super().__init__(
            dataframe=dataframe,
            image_dir=image_dir,
            class_names=APTOS_CLASSES,
            **kwargs
        )

        # APTOS images are PNG, add extension if needed
        if 'id_code' in self.dataframe.columns:
            self.dataframe['id_code'] = self.dataframe['id_code'].apply(
                lambda x: f"{x}.png" if not (x.endswith('.png') or x.endswith('.jpg')) else x
            )


class EyePACSDataset(RetinaDataset):
    """
    EyePACS specific dataset.

    Handles the EyePACS Kaggle competition format.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str,
        **kwargs
    ):
        # EyePACS uses 'image' for filename and 'level' for label
        kwargs.setdefault('image_column', 'image')
        kwargs.setdefault('label_column', 'level')
        kwargs.setdefault('label_format', 'ordinal')
        kwargs.setdefault('patient_id_column', 'patient_id')

        super().__init__(
            dataframe=dataframe,
            image_dir=image_dir,
            class_names=EYEPACS_CLASSES,
            **kwargs
        )

        # EyePACS images are JPEG
        if 'image' in self.dataframe.columns:
            self.dataframe['image'] = self.dataframe['image'].apply(
                lambda x: f"{x}.jpeg" if not (x.endswith('.jpeg') or x.endswith('.jpg')) else x
            )