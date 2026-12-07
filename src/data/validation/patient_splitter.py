"""
Patient-level stratified split utility for medical imaging datasets.

Ensures zero patient overlap between train, validation, and test splits
while maintaining class distribution through stratified sampling.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from collections import Counter

from src.utils.reproducibility import set_seed


class PatientSplitter:
    """
    Patient-level splitter for medical datasets.

    Performs stratified grouped splits to ensure:
    - No patient appears in more than one split
    - Class distribution is preserved across splits
    - Reproducible splits with fixed random seed

    Supports:
    - Multi-class classification
    - Multi-label classification
    - Ordinal classification
    - Regression (via binning)
    """

    def __init__(
        self,
        patient_ids: Union[List, np.ndarray, pd.Series],
        labels: Optional[np.ndarray] = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        stratify: bool = True,
        random_state: int = 42,
        n_splits: int = 1
    ):
        """
        Initialize PatientSplitter.

        Args:
            patient_ids: Array of patient identifiers (one per sample).
            labels: Label matrix for stratification.
                - For multi-class: shape (n_samples,) with class indices
                - For multi-label: shape (n_samples, n_classes) binary
                - For ordinal: shape (n_samples,) with ordinal indices
                - If None, splits are random (no stratification)
            train_ratio: Fraction for training set (default 0.7).
            val_ratio: Fraction for validation set (default 0.15).
            test_ratio: Fraction for test set (default 0.15).
            stratify: Whether to use stratified splitting.
            random_state: Random seed for reproducibility.
            n_splits: Number of cross-validation folds (default 1 for single split).

        Raises:
            ValueError: If ratios don't sum to ~1.0 or inputs invalid.
        """
        # Validate ratios
        total_ratio = train_ratio + val_ratio + test_ratio
        if not np.isclose(total_ratio, 1.0, atol=1e-6):
            raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")

        self.patient_ids = np.array(patient_ids)
        self.labels = labels
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.stratify = stratify and labels is not None
        self.random_state = random_state
        self.n_splits = n_splits

        # Validate inputs
        if len(self.patient_ids) == 0:
            raise ValueError("patient_ids cannot be empty")

        if self.labels is not None:
            self.labels = np.array(self.labels)
            if len(self.labels) != len(self.patient_ids):
                raise ValueError("labels and patient_ids must have same length")

        # Unique patients
        self.unique_patients, self.patient_indices = np.unique(
            self.patient_ids, return_inverse=True
        )
        self.n_patients = len(self.unique_patients)

        # Compute patient-level labels for stratification
        self.patient_labels = self._compute_patient_labels()

        # Set seed for reproducibility
        set_seed(self.random_state)

    def _compute_patient_labels(self) -> np.ndarray:
        """
        Aggregate sample-level labels to patient-level for stratification.

        For multi-label: patient is positive if any sample is positive
        For multi-class/ordinal: use majority vote
        """
        if self.labels is None:
            return None

        n_classes = self.labels.shape[1] if self.labels.ndim > 1 else 1
        patient_labels = []

        for pid in self.unique_patients:
            mask = self.patient_ids == pid
            patient_samples = self.labels[mask]

            if self.labels.ndim > 1 and self.labels.shape[1] > 1:
                # Multi-label: positive if any sample positive
                patient_label = (patient_samples.sum(axis=0) > 0).astype(int)
            else:
                # Multi-class/ordinal: majority vote
                flat_labels = patient_samples.flatten()
                # Use bincount for majority vote
                patient_label = np.bincount(flat_labels.astype(int)).argmax()

            patient_labels.append(patient_label)

        return np.array(patient_labels)

    def split(
        self,
        return_patient_ids: bool = False
    ) -> Union[
        Tuple[np.ndarray, np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ]:
        """
        Perform patient-level split.

        Args:
            return_patient_ids: If True, also return patient IDs for each split.

        Returns:
            If return_patient_ids=False:
                (train_indices, val_indices, test_indices) - sample indices
            If return_patient_ids=True:
                (train_indices, val_indices, test_indices,
                 train_patients, val_patients, test_patients)
        """
        if self.n_splits > 1:
            return self._cv_split()

        if self.stratify and self.patient_labels is not None:
            # Use stratified group split
            train_patients, temp_patients = self._stratified_split_patients(
                self.unique_patients, self.patient_labels,
                test_size=(self.val_ratio + self.test_ratio)
            )

            # Split temp into val and test
            val_ratio_adj = self.val_ratio / (self.val_ratio + self.test_ratio)
            val_patients, test_patients = self._stratified_split_patients(
                temp_patients,
                self.patient_labels[np.isin(self.unique_patients, temp_patients)],
                test_size=1.0 - val_ratio_adj
            )
        else:
            # Random split
            indices = np.arange(self.n_patients)
            np.random.shuffle(indices)

            n_train = int(self.n_patients * self.train_ratio)
            n_val = int(self.n_patients * self.val_ratio)

            train_patients = self.unique_patients[indices[:n_train]]
            val_patients = self.unique_patients[indices[n_train:n_train + n_val]]
            test_patients = self.unique_patients[indices[n_train + n_val:]]

        # Convert patient IDs back to sample indices
        train_indices = self._patients_to_indices(train_patients)
        val_indices = self._patients_to_indices(val_patients)
        test_indices = self._patients_to_indices(test_patients)

        # Verify no overlap
        self._verify_no_overlap(train_patients, val_patients, test_patients)

        if return_patient_ids:
            return train_indices, val_indices, test_indices, train_patients, val_patients, test_patients

        return train_indices, val_indices, test_indices

    def _stratified_split_patients(
        self,
        patients: np.ndarray,
        labels: np.ndarray,
        test_size: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Stratified split of patient IDs.

        Uses train_test_split with stratification on patient labels.
        Falls back to random split if stratification fails (e.g., too few samples per class).
        """
        # For multi-label, stratify on first label or combine
        if labels.ndim > 1:
            # Create stratification key from multi-label
            stratify_key = self._create_stratify_key(labels)
        else:
            stratify_key = labels

        # Check if stratification is feasible
        unique, counts = np.unique(stratify_key, return_counts=True)
        min_count = counts.min() if len(counts) > 0 else 0

        # Need at least 2 samples per class for stratification
        if min_count < 2 or len(patients) < 4:
            # Fall back to random split
            indices = np.arange(len(patients))
            np.random.seed(self.random_state)
            np.random.shuffle(indices)

            n_test = int(len(patients) * test_size)
            test_idx = indices[:n_test]
            train_idx = indices[n_test:]

            return patients[train_idx], patients[test_idx]

        try:
            train_idx, test_idx = train_test_split(
                np.arange(len(patients)),
                test_size=test_size,
                stratify=stratify_key,
                random_state=self.random_state
            )
        except ValueError:
            # Fall back to random split if stratification fails
            indices = np.arange(len(patients))
            np.random.seed(self.random_state)
            np.random.shuffle(indices)

            n_test = int(len(patients) * test_size)
            test_idx = indices[:n_test]
            train_idx = indices[n_test:]

        return patients[train_idx], patients[test_idx]

    def _create_stratify_key(self, labels: np.ndarray) -> np.ndarray:
        """
        Create stratification key from multi-label or multi-class labels.

        Combines labels into a single string key for stratification.
        """
        if labels.ndim == 1:
            return labels.astype(str)

        # Multi-label: create string key
        keys = []
        for row in labels:
            key = ''.join(str(int(x)) for x in row)
            keys.append(key)
        return np.array(keys)

    def _patients_to_indices(self, patients: np.ndarray) -> np.ndarray:
        """Convert patient IDs to sample indices."""
        mask = np.isin(self.patient_ids, patients)
        return np.where(mask)[0]

    def _verify_no_overlap(
        self,
        train_patients: np.ndarray,
        val_patients: np.ndarray,
        test_patients: np.ndarray
    ) -> None:
        """Verify no patient appears in multiple splits."""
        train_set = set(train_patients)
        val_set = set(val_patients)
        test_set = set(test_patients)

        overlap_train_val = train_set & val_set
        overlap_train_test = train_set & test_set
        overlap_val_test = val_set & test_set

        if overlap_train_val:
            raise ValueError(f"Patient overlap between train and val: {overlap_train_val}")
        if overlap_train_test:
            raise ValueError(f"Patient overlap between train and test: {overlap_train_test}")
        if overlap_val_test:
            raise ValueError(f"Patient overlap between val and test: {overlap_val_test}")

    def _cv_split(self) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Cross-validation splits using StratifiedGroupKFold.

        Returns:
            List of (train_indices, val_indices, test_indices) for each fold.
            For CV, test set is held out separately.
        """
        # First, hold out test set
        if self.stratify and self.patient_labels is not None:
            train_val_patients, test_patients = self._stratified_split_patients(
                self.unique_patients, self.patient_labels,
                test_size=self.test_ratio
            )

            # Get labels for train_val patients
            train_val_labels = self.patient_labels[np.isin(self.unique_patients, train_val_patients)]
        else:
            # Random holdout
            indices = np.arange(self.n_patients)
            np.random.shuffle(indices)
            n_test = int(self.n_patients * self.test_ratio)
            test_patients = self.unique_patients[indices[-n_test:]]
            train_val_patients = self.unique_patients[indices[:-n_test]]
            train_val_labels = self.patient_labels[np.isin(self.unique_patients, train_val_patients)] if self.patient_labels is not None else None

        # CV on train_val
        if train_val_labels is not None and train_val_labels.ndim == 1:
            sgkf = StratifiedGroupKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            groups = np.arange(len(train_val_patients))  # Each patient is a group

            # For multi-label, need to adapt
            if train_val_labels.ndim > 1:
                stratify_key = self._create_stratify_key(train_val_labels)
            else:
                stratify_key = train_val_labels

            splits = []
            for train_idx, val_idx in sgkf.split(train_val_patients, stratify_key, groups):
                fold_train_patients = train_val_patients[train_idx]
                fold_val_patients = train_val_patients[val_idx]

                train_indices = self._patients_to_indices(fold_train_patients)
                val_indices = self._patients_to_indices(fold_val_patients)
                test_indices = self._patients_to_indices(test_patients)

                splits.append((train_indices, val_indices, test_indices))

            return splits
        else:
            # Fallback to random CV
            splits = []
            for fold in range(self.n_splits):
                # Shuffle train_val
                np.random.seed(self.random_state + fold)
                shuffled = np.random.permutation(train_val_patients)

                n_train = int(len(shuffled) * (self.train_ratio / (self.train_ratio + self.val_ratio)))
                fold_train = shuffled[:n_train]
                fold_val = shuffled[n_train:]

                train_indices = self._patients_to_indices(fold_train)
                val_indices = self._patients_to_indices(fold_val)
                test_indices = self._patients_to_indices(test_patients)

                splits.append((train_indices, val_indices, test_indices))

            return splits

    def get_split_stats(
        self,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        test_indices: np.ndarray
    ) -> Dict:
        """
        Get statistics for a split.

        Args:
            train_indices: Training sample indices.
            val_indices: Validation sample indices.
            test_indices: Test sample indices.

        Returns:
            Dictionary with split statistics.
        """
        stats = {
            "n_samples": {
                "train": len(train_indices),
                "val": len(val_indices),
                "test": len(test_indices),
                "total": len(train_indices) + len(val_indices) + len(test_indices)
            },
            "n_patients": {
                "train": len(np.unique(self.patient_ids[train_indices])),
                "val": len(np.unique(self.patient_ids[val_indices])),
                "test": len(np.unique(self.patient_ids[test_indices]))
            }
        }

        if self.labels is not None:
            # Class distribution
            for split_name, indices in [("train", train_indices), ("val", val_indices), ("test", test_indices)]:
                split_labels = self.labels[indices]

                if split_labels.ndim > 1 and split_labels.shape[1] > 1:
                    # Multi-label
                    stats[f"{split_name}_distribution"] = {
                        f"class_{i}": float(split_labels[:, i].mean())
                        for i in range(split_labels.shape[1])
                    }
                else:
                    # Multi-class/ordinal
                    unique, counts = np.unique(split_labels, return_counts=True)
                    stats[f"{split_name}_distribution"] = {
                        f"class_{int(u)}": float(c) / len(split_labels)
                        for u, c in zip(unique, counts)
                    }

        return stats

    def create_split_dataframes(
        self,
        dataframe: pd.DataFrame,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        test_indices: np.ndarray,
        split_column: str = "split"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create split DataFrames from indices.

        Args:
            dataframe: Original DataFrame.
            train_indices: Training indices.
            val_indices: Validation indices.
            test_indices: Test indices.
            split_column: Column name for split assignment.

        Returns:
            Tuple of (train_df, val_df, test_df) with split column added.
        """
        df = dataframe.copy()
        df[split_column] = "unknown"
        df.iloc[train_indices, df.columns.get_loc(split_column)] = "train"
        df.iloc[val_indices, df.columns.get_loc(split_column)] = "val"
        df.iloc[test_indices, df.columns.get_loc(split_column)] = "test"

        train_df = df.iloc[train_indices].reset_index(drop=True)
        val_df = df.iloc[val_indices].reset_index(drop=True)
        test_df = df.iloc[test_indices].reset_index(drop=True)

        return train_df, val_df, test_df

    def save_splits(
        self,
        dataframe: pd.DataFrame,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        test_indices: np.ndarray,
        output_dir: str,
        prefix: str = ""
    ) -> None:
        """
        Save splits to CSV files.

        Args:
            dataframe: Original DataFrame.
            train_indices: Training indices.
            val_indices: Validation indices.
            test_indices: Test indices.
            output_dir: Directory to save CSV files.
            prefix: Prefix for filenames.
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        train_df, val_df, test_df = self.create_split_dataframes(
            dataframe, train_indices, val_indices, test_indices
        )

        train_df.to_csv(os.path.join(output_dir, f"{prefix}train.csv"), index=False)
        val_df.to_csv(os.path.join(output_dir, f"{prefix}val.csv"), index=False)
        test_df.to_csv(os.path.join(output_dir, f"{prefix}test.csv"), index=False)


def create_patient_splits(
    dataframe: pd.DataFrame,
    patient_id_column: str = "patient_id",
    label_columns: Optional[List[str]] = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    stratify: bool = True,
    random_state: int = 42,
    output_dir: Optional[str] = None,
    prefix: str = ""
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to create patient-level splits from DataFrame.

    Args:
        dataframe: Input DataFrame with patient_id and labels.
        patient_id_column: Column name for patient IDs.
        label_columns: List of label column names for stratification.
        train_ratio: Training set ratio.
        val_ratio: Validation set ratio.
        test_ratio: Test set ratio.
        stratify: Whether to stratify.
        random_state: Random seed.
        output_dir: Optional directory to save CSV splits.
        prefix: Prefix for saved files.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    patient_ids = dataframe[patient_id_column].values

    if label_columns:
        labels = dataframe[label_columns].values
    else:
        labels = None

    splitter = PatientSplitter(
        patient_ids=patient_ids,
        labels=labels,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        stratify=stratify,
        random_state=random_state
    )

    train_idx, val_idx, test_idx = splitter.split()

    train_df, val_df, test_df = splitter.create_split_dataframes(
        dataframe, train_idx, val_idx, test_idx
    )

    if output_dir:
        splitter.save_splits(dataframe, train_idx, val_idx, test_idx, output_dir, prefix)

    return train_df, val_df, test_df