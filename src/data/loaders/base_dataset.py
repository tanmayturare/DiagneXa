"""
Base dataset class for Diagnexa medical imaging datasets.

Provides common functionality for all modality datasets including:
- Integration with ImageValidator for safety checks
- Config-driven transforms
- Standardized sample format
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, List, Union
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import albumentations as A

from src.data.validation.image_validator import ImageValidator
from src.utils.logger import get_logger


logger = get_logger(__name__)


class BaseMedicalDataset(Dataset, ABC):
    """
    Abstract base class for medical imaging datasets.

    Handles:
    - CSV/metadata loading and validation
    - Image path resolution
    - Transform application (Albumentations)
    - ImageValidator integration for safety checks
    - Standardized output format

    Subclasses must implement:
    - _parse_labels(): Parse labels from row to tensor format
    - get_class_names(): Return list of class names
    - get_num_classes(): Return number of classes
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str,
        image_column: str = "image_path",
        patient_id_column: str = "patient_id",
        transforms: Optional[A.Compose] = None,
        validator: Optional[ImageValidator] = None,
        validate_on_load: bool = True,
        cache_validated: bool = True,
        label_columns: Optional[List[str]] = None,
        **kwargs
    ):
        """
        Initialize the dataset.

        Args:
            dataframe: Pandas DataFrame with metadata (must have image_column).
            image_dir: Root directory containing image files.
            image_column: Column name containing image filenames/paths.
            patient_id_column: Column name containing patient identifiers.
            transforms: Albumentations transform pipeline.
            validator: ImageValidator instance for safety checks.
            validate_on_load: Whether to validate images on first load.
            cache_validated: Cache validation results to avoid re-validation.
            label_columns: List of label column names (if None, inferred).
            **kwargs: Additional modality-specific arguments.
        """
        super().__init__()

        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.image_column = image_column
        self.patient_id_column = patient_id_column
        self.transforms = transforms
        self.validator = validator or ImageValidator()
        self.validate_on_load = validate_on_load
        self.cache_validated = cache_validated
        self.label_columns = label_columns

        # Validation cache
        self._validation_cache: Dict[str, Dict] = {}

        # Verify required columns
        self._verify_columns()

        # Build image paths
        self._build_image_paths()

        # Log dataset info
        logger.info(
            f"Initialized {self.__class__.__name__}: "
            f"{len(self)} samples, {self.get_num_classes()} classes"
        )

    def _verify_columns(self) -> None:
        """Verify required columns exist in dataframe."""
        required = [self.image_column, self.patient_id_column]
        missing = [col for col in required if col not in self.dataframe.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Verify label columns if specified
        if self.label_columns:
            missing_labels = [col for col in self.label_columns if col not in self.dataframe.columns]
            if missing_labels:
                raise ValueError(f"Missing label columns: {missing_labels}")

    def _build_image_paths(self) -> None:
        """Resolve full image paths from dataframe."""
        def resolve_path(row):
            rel_path = row[self.image_column]
            # Handle both relative paths and just filenames
            full_path = self.image_dir / rel_path
            if full_path.exists():
                return str(full_path)

            # Try without extension variations
            for ext in ['.png', '.jpg', '.jpeg', '.dcm', '.tif', '.tiff']:
                test_path = self.image_dir / f"{Path(rel_path).stem}{ext}"
                if test_path.exists():
                    return str(test_path)

            return str(full_path)  # Return anyway for error reporting

        self.dataframe['_full_image_path'] = self.dataframe.apply(resolve_path, axis=1)

        # Log missing files
        missing = self.dataframe[~self.dataframe['_full_image_path'].apply(Path).apply(lambda p: p.exists())]
        if len(missing) > 0:
            logger.warning(f"{len(missing)} image files not found. First few: {missing['_full_image_path'].head(3).tolist()}")

    def __len__(self) -> int:
        return len(self.dataframe)

    def _load_image(self, index: int) -> np.ndarray:
        """
        Load image as numpy array (RGB).

        Args:
            index: DataFrame row index.

        Returns:
            Image as numpy array (H, W, C) in RGB format.

        Raises:
            FileNotFoundError: If image not found.
            ValueError: If image cannot be loaded.
        """
        row = self.dataframe.iloc[index]
        image_path = row['_full_image_path']

        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        ext = Path(image_path).suffix.lower()

        if ext == '.dcm':
            # DICOM loading
            import pydicom
            dcm = pydicom.dcmread(image_path)
            image = dcm.pixel_array

            # Convert to RGB if grayscale
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=-1)
            elif image.shape[2] == 1:
                image = np.repeat(image, 3, axis=2)

            # Normalize to 0-255
            if image.dtype != np.uint8:
                image = ((image - image.min()) / (image.max() - image.min() + 1e-8) * 255).astype(np.uint8)

        else:
            # Standard image loading via PIL
            image = Image.open(image_path).convert('RGB')
            image = np.array(image)

        return image

    def _validate_image(self, image_path: str) -> Dict:
        """
        Validate image using ImageValidator with caching.

        Args:
            image_path: Path to image file.

        Returns:
            Validation result dictionary.
        """
        if image_path in self._validation_cache:
            return self._validation_cache[image_path]

        result = self.validator.validate(image_path)

        if self.cache_validated:
            self._validation_cache[image_path] = result

        return result

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Get a single sample.

        Returns:
            Dictionary with:
                - 'image': torch.Tensor (C, H, W)
                - 'labels': torch.Tensor (num_classes,) or (num_classes,) for multi-label
                - 'patient_id': str
                - 'image_path': str
                - 'index': int
        """
        row = self.dataframe.iloc[index]
        image_path = row['_full_image_path']
        patient_id = str(row[self.patient_id_column])

        # Load image
        try:
            image = self._load_image(index)
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            raise

        # Validate if enabled
        if self.validate_on_load:
            validation = self._validate_image(image_path)
            if not validation['is_valid']:
                logger.warning(f"Image validation failed for {image_path}: {validation['error_reason']}")
                # Still proceed but log warning

        # Apply transforms
        if self.transforms:
            try:
                transformed = self.transforms(image=image)
                image = transformed['image']
            except Exception as e:
                logger.error(f"Transform failed for {image_path}: {e}")
                raise
        else:
            # Default: convert to tensor
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        # Parse labels
        labels = self._parse_labels(row)

        return {
            'image': image,
            'labels': labels,
            'patient_id': patient_id,
            'image_path': image_path,
            'index': index
        }

    @abstractmethod
    def _parse_labels(self, row: pd.Series) -> torch.Tensor:
        """
        Parse labels from DataFrame row to tensor.

        Args:
            row: Pandas Series representing one sample.

        Returns:
            Label tensor (format depends on task type).
        """
        pass

    @abstractmethod
    def get_class_names(self) -> List[str]:
        """Return list of class names."""
        pass

    @abstractmethod
    def get_num_classes(self) -> int:
        """Return number of classes."""
        pass

    def get_patient_ids(self) -> List[str]:
        """Return list of all patient IDs."""
        return self.dataframe[self.patient_id_column].astype(str).tolist()

    def get_labels_matrix(self) -> np.ndarray:
        """Return all labels as numpy matrix for stratification."""
        labels_list = []
        for idx in range(len(self)):
            labels = self._parse_labels(self.dataframe.iloc[idx])
            labels_list.append(labels.numpy() if isinstance(labels, torch.Tensor) else labels)
        return np.array(labels_list)

    def get_split_indices(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        stratify: bool = True,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get patient-level split indices using PatientSplitter.

        Returns:
            Tuple of (train_indices, val_indices, test_indices)
        """
        from src.data.validation.patient_splitter import PatientSplitter

        splitter = PatientSplitter(
            patient_ids=self.get_patient_ids(),
            labels=self.get_labels_matrix() if stratify else None,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_state=random_state
        )

        return splitter.split()


class MultiLabelDatasetMixin:
    """Mixin for multi-label classification datasets."""

    def _parse_multilabel(self, row: pd.Series, label_columns: List[str]) -> torch.Tensor:
        """
        Parse multi-label targets.

        Args:
            row: DataFrame row.
            label_columns: List of binary label column names.

        Returns:
            Float tensor of shape (num_classes,) with 0/1 values.
        """
        labels = []
        for col in label_columns:
            val = row[col]
            if isinstance(val, str):
                val = val.lower() in ('1', 'true', 'yes', 'positive')
            labels.append(float(val))

        return torch.tensor(labels, dtype=torch.float32)


class MultiClassDatasetMixin:
    """Mixin for multi-class classification datasets."""

    def _parse_multiclass(self, row: pd.Series, label_column: str, class_to_idx: Dict[str, int]) -> torch.Tensor:
        """
        Parse multi-class target.

        Args:
            row: DataFrame row.
            label_column: Column name containing class label.
            class_to_idx: Mapping from class name to index.

        Returns:
            Long tensor with class index.
        """
        label = row[label_column]
        if label not in class_to_idx:
            raise ValueError(f"Unknown class '{label}' in {label_column}. Known: {list(class_to_idx.keys())}")

        return torch.tensor(class_to_idx[label], dtype=torch.long)


class OrdinalDatasetMixin:
    """Mixin for ordinal classification datasets."""

    def _parse_ordinal(self, row: pd.Series, label_column: str, class_to_idx: Dict[str, int]) -> torch.Tensor:
        """
        Parse ordinal target.

        Args:
            row: DataFrame row.
            label_column: Column name containing ordinal label.
            class_to_idx: Mapping from class name to ordered index.

        Returns:
            Long tensor with ordinal index.
        """
        label = row[label_column]
        if label not in class_to_idx:
            raise ValueError(f"Unknown class '{label}' in {label_column}. Known: {list(class_to_idx.keys())}")

        return torch.tensor(class_to_idx[label], dtype=torch.long)