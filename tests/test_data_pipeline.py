"""
Unit tests for Diagnexa data pipeline.

Tests:
- Dataset instantiation with mock data
- Transform output shapes
- PatientSplitter zero overlap guarantee
- Multi-label, multi-class, ordinal datasets
"""

import pytest
import numpy as np
import pandas as pd
import torch
from pathlib import Path
import tempfile
import os

# Import our modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

import albumentations as A
from src.data.preprocessing.transforms import (
    get_chest_transforms,
    get_skin_transforms,
    get_retina_transforms,
    get_modality_transforms,
    BenGrahamPreprocessor,
    HairRemoval
)
from src.data.loaders.chest_dataset import ChestXrayDataset, CheXpertDataset
from src.data.loaders.skin_dataset import SkinLesionDataset, HAM10000Dataset
from src.data.loaders.retina_dataset import RetinaDataset, APTOSDataset
from src.data.validation.patient_splitter import PatientSplitter, create_patient_splits
from src.data.validation.image_validator import ImageValidator


# ============== Fixtures ==============

@pytest.fixture
def temp_image_dir():
    """Create temporary directory with dummy images."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a few dummy images
        for i in range(10):
            # Create varied images (not blank)
            arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
            img_path = os.path.join(tmpdir, f"image_{i:03d}.png")
            from PIL import Image
            Image.fromarray(arr, 'RGB').save(img_path)
        yield tmpdir


@pytest.fixture
def chest_dataframe(temp_image_dir):
    """Create mock chest X-ray dataframe (multi-label)."""
    n = 10
    data = {
        'image_path': [f"image_{i:03d}.png" for i in range(n)],
        'patient_id': [f"P{i//2:03d}" for i in range(n)],  # 5 patients, 2 images each
    }
    # Add 8 pathology columns (binary)
    for cls in ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
                "Mass", "Nodule", "Pneumonia", "Pneumothorax"]:
        data[cls] = np.random.randint(0, 2, n).astype(float)

    return pd.DataFrame(data)


@pytest.fixture
def skin_dataframe(temp_image_dir):
    """Create mock skin lesion dataframe (multi-class)."""
    n = 10
    classes = ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"]
    data = {
        'image_path': [f"image_{i:03d}.png" for i in range(n)],
        'patient_id': [f"P{i//2:03d}" for i in range(n)],
        'dx': np.random.choice(classes, n)
    }
    return pd.DataFrame(data)


@pytest.fixture
def retina_dataframe(temp_image_dir):
    """Create mock retinal dataframe (ordinal)."""
    n = 10
    data = {
        'image_path': [f"image_{i:03d}.png" for i in range(n)],
        'patient_id': [f"P{i//2:03d}" for i in range(n)],
        'diagnosis': np.random.randint(0, 5, n)
    }
    return pd.DataFrame(data)


# ============== Transform Tests ==============

class TestTransforms:
    """Tests for modality-specific transforms."""

    def test_chest_transforms_train_output_shape(self):
        """Chest training transforms should output [3, 224, 224] tensor."""
        transform = get_chest_transforms(train=True, image_size=(224, 224))
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        result = transform(image=image)
        tensor = result['image']

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32
        assert tensor.min() >= -3 and tensor.max() <= 3  # Normalized

    def test_chest_transforms_val_output_shape(self):
        """Chest validation transforms should output [3, 224, 224] tensor."""
        transform = get_chest_transforms(train=False, image_size=(224, 224))
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        result = transform(image=image)
        tensor = result['image']

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)

    def test_skin_transforms_train_output_shape(self):
        """Skin training transforms should output [3, 224, 224] tensor."""
        transform = get_skin_transforms(train=True, image_size=(224, 224))
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        result = transform(image=image)
        tensor = result['image']

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)

    def test_skin_transforms_val_output_shape(self):
        """Skin validation transforms should output [3, 224, 224] tensor."""
        transform = get_skin_transforms(train=False, image_size=(224, 224))
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        result = transform(image=image)
        tensor = result['image']

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 224, 224)

    def test_retina_transforms_train_output_shape(self):
        """Retina training transforms should output [3, 256, 256] tensor."""
        transform = get_retina_transforms(train=True, image_size=(256, 256))
        image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        result = transform(image=image)
        tensor = result['image']

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 256, 256)

    def test_retina_transforms_val_output_shape(self):
        """Retina validation transforms should output [3, 256, 256] tensor."""
        transform = get_retina_transforms(train=False, image_size=(256, 256))
        image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        result = transform(image=image)
        tensor = result['image']

        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 256, 256)

    def test_modality_transforms_factory(self):
        """Factory function should return correct transforms for each modality."""
        for modality in ['chest', 'skin', 'retina']:
            train_tf = get_modality_transforms(modality, train=True)
            val_tf = get_modality_transforms(modality, train=False)
            assert isinstance(train_tf, A.Compose)
            assert isinstance(val_tf, A.Compose)

    def test_invalid_modality_raises(self):
        """Invalid modality should raise ValueError."""
        with pytest.raises(ValueError):
            get_modality_transforms('invalid_modality')

    def test_ben_graham_preprocessor(self):
        """Ben Graham preprocessor should process fundus images."""
        preprocessor = BenGrahamPreprocessor(target_size=(256, 256), sigma=10)
        image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)

        # Add black border
        image[:50, :] = 0
        image[-50:, :] = 0
        image[:, :50] = 0
        image[:, -50:] = 0

        result = preprocessor(image)
        assert result.shape == (256, 256, 3)
        assert result.dtype == np.uint8

    def test_hair_removal(self):
        """Hair removal should process dermoscopy images."""
        hair_removal = HairRemoval(kernel_size=17)
        image = np.random.randint(50, 200, (256, 256, 3), dtype=np.uint8)

        result = hair_removal(image)
        assert result.shape == (256, 256, 3)
        assert result.dtype == np.uint8


# ============== Dataset Tests ==============

class TestChestDataset:
    """Tests for ChestXrayDataset."""

    def test_chest_dataset_instantiation(self, chest_dataframe, temp_image_dir):
        """ChestXrayDataset should instantiate correctly."""
        dataset = ChestXrayDataset(
            dataframe=chest_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        assert len(dataset) == 10
        assert dataset.get_num_classes() == 8
        assert dataset.get_class_names() == [
            "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
            "Mass", "Nodule", "Pneumonia", "Pneumothorax"
        ]

    def test_chest_dataset_getitem_shape(self, chest_dataframe, temp_image_dir):
        """ChestXrayDataset __getitem__ should return correct tensor shapes."""
        dataset = ChestXrayDataset(
            dataframe=chest_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        sample = dataset[0]

        assert 'image' in sample
        assert 'labels' in sample
        assert 'patient_id' in sample
        assert 'image_path' in sample

        assert isinstance(sample['image'], torch.Tensor)
        assert sample['image'].shape == (3, 224, 224)

        assert isinstance(sample['labels'], torch.Tensor)
        assert sample['labels'].shape == (8,)
        assert sample['labels'].dtype == torch.float32

    def test_chest_dataset_multilabel_string_format(self, temp_image_dir):
        """ChestXrayDataset should handle multilabel string format."""
        n = 6
        data = {
            'image_path': [f"image_{i:03d}.png" for i in range(n)],
            'patient_id': [f"P{i//2:03d}" for i in range(n)],
            'labels': [
                "Atelectasis|Cardiomegaly",
                "Effusion",
                "Atelectasis|Pneumonia|Nodule",
                "Mass",
                "Cardiomegaly|Infiltration",
                "Pneumothorax"
            ]
        }
        df = pd.DataFrame(data)

        dataset = ChestXrayDataset(
            dataframe=df,
            image_dir=temp_image_dir,
            label_format="multilabel_string",
            label_columns=["labels"],
            train=False
        )

        assert len(dataset) == 6
        sample = dataset[0]
        assert sample['labels'].shape == (8,)
        # First sample has Atelectasis and Cardiomegaly
        assert sample['labels'][0] == 1.0  # Atelectasis
        assert sample['labels'][1] == 1.0  # Cardiomegaly

    def test_chest_dataset_class_weights(self, chest_dataframe, temp_image_dir):
        """ChestXrayDataset should compute class weights."""
        dataset = ChestXrayDataset(
            dataframe=chest_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        weights = dataset.get_class_weights(method="balanced")
        assert isinstance(weights, torch.Tensor)
        assert weights.shape == (8,)
        assert (weights > 0).all()

    def test_chexpert_dataset_uncertainty(self, temp_image_dir):
        """CheXpertDataset should handle uncertainty labels."""
        n = 8
        data = {
            'image_path': [f"image_{i:03d}.png" for i in range(n)],
            'patient_id': [f"P{i:03d}" for i in range(n)],
            'Atelectasis': [1, 0, -1, 0, 1, 0, -1, 1],
            'Cardiomegaly': [0, 1, 0, -1, 0, 1, 0, 0],
        }
        df = pd.DataFrame(data)

        # U-Ones
        dataset_ones = CheXpertDataset(
            dataframe=df,
            image_dir=temp_image_dir,
            uncertainty_policy="ones",
            class_names=["Atelectasis", "Cardiomegaly"],
            train=False
        )
        assert (dataset_ones.dataframe['Atelectasis'] >= 0).all()
        # Original 1's: indices 0, 4, 7 = 3; Uncertain -1's: indices 2, 6 = 2; Total: 5
        assert (dataset_ones.dataframe['Atelectasis'] == 1).sum() == 5

        # U-Zeros
        dataset_zeros = CheXpertDataset(
            dataframe=df,
            image_dir=temp_image_dir,
            uncertainty_policy="zeros",
            class_names=["Atelectasis", "Cardiomegaly"],
            train=False
        )
        assert (dataset_zeros.dataframe['Atelectasis'] >= 0).all()
        # Original 0's: indices 1, 3, 5 = 3; Uncertain -1's: indices 2, 6 = 2; Total: 5
        assert (dataset_zeros.dataframe['Atelectasis'] == 0).sum() == 5


class TestSkinDataset:
    """Tests for SkinLesionDataset."""

    def test_skin_dataset_instantiation(self, skin_dataframe, temp_image_dir):
        """SkinLesionDataset should instantiate correctly."""
        dataset = SkinLesionDataset(
            dataframe=skin_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        assert len(dataset) == 10
        assert dataset.get_num_classes() == 7
        assert dataset.get_class_names() == ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"]

    def test_skin_dataset_getitem_shape(self, skin_dataframe, temp_image_dir):
        """SkinLesionDataset __getitem__ should return correct tensor shapes."""
        dataset = SkinLesionDataset(
            dataframe=skin_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        sample = dataset[0]

        assert 'image' in sample
        assert 'labels' in sample
        assert 'patient_id' in sample

        assert isinstance(sample['image'], torch.Tensor)
        assert sample['image'].shape == (3, 224, 224)

        assert isinstance(sample['labels'], torch.Tensor)
        assert sample['labels'].shape == ()  # Scalar for multi-class
        assert sample['labels'].dtype == torch.long
        assert 0 <= sample['labels'].item() < 7

    def test_skin_dataset_onehot_format(self, temp_image_dir):
        """SkinLesionDataset should handle one-hot format."""
        n = 7  # Match number of classes
        classes = ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"]
        data = {
            'image_path': [f"image_{i:03d}.png" for i in range(n)],
            'patient_id': [f"P{i:03d}" for i in range(n)],
        }
        # Add one-hot columns (each class has one sample with label 1)
        onehot_matrix = np.eye(len(classes))
        for i, cls in enumerate(classes):
            data[cls] = onehot_matrix[:, i]

        df = pd.DataFrame(data)

        dataset = SkinLesionDataset(
            dataframe=df,
            image_dir=temp_image_dir,
            label_format="onehot",
            train=False
        )

        assert len(dataset) == 7
        sample = dataset[0]
        assert sample['labels'].dtype == torch.long

    def test_skin_dataset_class_weights(self, skin_dataframe, temp_image_dir):
        """SkinLesionDataset should compute class weights."""
        dataset = SkinLesionDataset(
            dataframe=skin_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        weights = dataset.get_class_weights(method="balanced")
        assert isinstance(weights, torch.Tensor)
        assert weights.shape == (7,)
        assert (weights > 0).all()


class TestRetinaDataset:
    """Tests for RetinaDataset."""

    def test_retina_dataset_instantiation(self, retina_dataframe, temp_image_dir):
        """RetinaDataset should instantiate correctly."""
        dataset = RetinaDataset(
            dataframe=retina_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        assert len(dataset) == 10
        assert dataset.get_num_classes() == 5
        assert dataset.get_class_names() == ["No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR"]

    def test_retina_dataset_getitem_shape(self, retina_dataframe, temp_image_dir):
        """RetinaDataset __getitem__ should return correct tensor shapes."""
        dataset = RetinaDataset(
            dataframe=retina_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        sample = dataset[0]

        assert 'image' in sample
        assert 'labels' in sample
        assert 'patient_id' in sample

        assert isinstance(sample['image'], torch.Tensor)
        assert sample['image'].shape == (3, 256, 256)

        assert isinstance(sample['labels'], torch.Tensor)
        assert sample['labels'].shape == ()  # Scalar for ordinal
        assert sample['labels'].dtype == torch.long
        assert 0 <= sample['labels'].item() < 5

    def test_retina_dataset_string_labels(self, temp_image_dir):
        """RetinaDataset should handle string label format."""
        n = 6
        data = {
            'image_path': [f"image_{i:03d}.png" for i in range(n)],
            'patient_id': [f"P{i:03d}" for i in range(n)],
            'diagnosis': ["No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR", "No_DR"]
        }
        df = pd.DataFrame(data)

        dataset = RetinaDataset(
            dataframe=df,
            image_dir=temp_image_dir,
            label_format="string",
            train=False
        )

        assert len(dataset) == 6
        sample = dataset[0]
        assert sample['labels'].item() == 0  # No_DR

    def test_retina_dataset_ordinal_weights(self, retina_dataframe, temp_image_dir):
        """RetinaDataset should compute ordinal regression weights."""
        dataset = RetinaDataset(
            dataframe=retina_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        weights = dataset.get_ordinal_weights()
        assert isinstance(weights, torch.Tensor)
        assert weights.shape == (4,)  # 4 thresholds for 5 classes

    def test_aptos_dataset(self, temp_image_dir):
        """APTOSDataset should parse id_code correctly."""
        n = 4
        data = {
            'id_code': [f"P{i//2}_{'left' if i%2==0 else 'right'}" for i in range(n)],
            'diagnosis': [0, 1, 2, 3]
        }
        df = pd.DataFrame(data)

        dataset = APTOSDataset(
            dataframe=df,
            image_dir=temp_image_dir,
            train=False
        )

        assert len(dataset) == 4
        # Patient IDs extracted from id_code
        assert 'patient_id' in dataset.dataframe.columns
        patient_ids = dataset.dataframe['patient_id'].tolist()
        assert patient_ids == ['P0', 'P0', 'P1', 'P1']

    def test_retina_dataset_class_weights(self, retina_dataframe, temp_image_dir):
        """RetinaDataset should compute class weights."""
        dataset = RetinaDataset(
            dataframe=retina_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        weights = dataset.get_class_weights(method="balanced")
        assert isinstance(weights, torch.Tensor)
        assert weights.shape == (5,)
        assert (weights > 0).all()


# ============== PatientSplitter Tests ==============

class TestPatientSplitter:
    """Tests for PatientSplitter."""

    def test_splitter_basic_split(self):
        """PatientSplitter should split without patient overlap."""
        np.random.seed(42)
        n_samples = 100
        n_patients = 20
        patient_ids = np.repeat([f"P{i:03d}" for i in range(n_patients)], n_samples // n_patients)
        labels = np.random.randint(0, 5, n_samples)

        splitter = PatientSplitter(
            patient_ids=patient_ids,
            labels=labels,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            stratify=True,
            random_state=42
        )

        train_idx, val_idx, test_idx = splitter.split()

        # Check no overlap
        train_patients = set(patient_ids[train_idx])
        val_patients = set(patient_ids[val_idx])
        test_patients = set(patient_ids[test_idx])

        assert len(train_patients & val_patients) == 0
        assert len(train_patients & test_patients) == 0
        assert len(val_patients & test_patients) == 0

        # Check ratios approximately
        assert len(train_idx) / n_samples == pytest.approx(0.7, abs=0.1)
        assert len(val_idx) / n_samples == pytest.approx(0.15, abs=0.1)
        assert len(test_idx) / n_samples == pytest.approx(0.15, abs=0.1)

    def test_splitter_multi_label(self):
        """PatientSplitter should handle multi-label stratification."""
        np.random.seed(42)
        n_samples = 80
        n_patients = 16
        patient_ids = np.repeat([f"P{i:03d}" for i in range(n_patients)], n_samples // n_patients)
        # 3-label multi-label
        labels = np.random.randint(0, 2, (n_samples, 3))

        splitter = PatientSplitter(
            patient_ids=patient_ids,
            labels=labels,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            stratify=True,
            random_state=42
        )

        train_idx, val_idx, test_idx = splitter.split()

        # Check no overlap
        train_patients = set(patient_ids[train_idx])
        val_patients = set(patient_ids[val_idx])
        test_patients = set(patient_ids[test_idx])

        assert len(train_patients & val_patients) == 0
        assert len(train_patients & test_patients) == 0
        assert len(val_patients & test_patients) == 0

    def test_splitter_no_stratify(self):
        """PatientSplitter should work without stratification."""
        np.random.seed(42)
        n_samples = 60
        n_patients = 12
        patient_ids = np.repeat([f"P{i:03d}" for i in range(n_patients)], n_samples // n_patients)

        splitter = PatientSplitter(
            patient_ids=patient_ids,
            labels=None,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            stratify=False,
            random_state=42
        )

        train_idx, val_idx, test_idx = splitter.split()

        # Check no overlap
        train_patients = set(patient_ids[train_idx])
        val_patients = set(patient_ids[val_idx])
        test_patients = set(patient_ids[test_idx])

        assert len(train_patients & val_patients) == 0
        assert len(train_patients & test_patients) == 0
        assert len(val_patients & test_patients) == 0

    def test_splitter_return_patient_ids(self):
        """PatientSplitter should return patient IDs when requested."""
        np.random.seed(42)
        n_samples = 40
        n_patients = 8
        patient_ids = np.repeat([f"P{i:03d}" for i in range(n_patients)], n_samples // n_patients)
        labels = np.random.randint(0, 3, n_samples)

        splitter = PatientSplitter(
            patient_ids=patient_ids,
            labels=labels,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            stratify=True,
            random_state=42
        )

        train_idx, val_idx, test_idx, train_p, val_p, test_p = splitter.split(return_patient_ids=True)

        assert isinstance(train_p, np.ndarray)
        assert isinstance(val_p, np.ndarray)
        assert isinstance(test_p, np.ndarray)

        assert len(train_p) + len(val_p) + len(test_p) == n_patients

    def test_splitter_get_split_stats(self):
        """PatientSplitter.get_split_stats should return statistics."""
        np.random.seed(42)
        n_samples = 50
        n_patients = 10
        patient_ids = np.repeat([f"P{i:03d}" for i in range(n_patients)], n_samples // n_patients)
        labels = np.random.randint(0, 4, n_samples)

        splitter = PatientSplitter(
            patient_ids=patient_ids,
            labels=labels,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            stratify=True,
            random_state=42
        )

        train_idx, val_idx, test_idx = splitter.split()
        stats = splitter.get_split_stats(train_idx, val_idx, test_idx)

        assert 'n_samples' in stats
        assert 'n_patients' in stats
        assert 'train_distribution' in stats

    def test_create_patient_splits_convenience(self):
        """create_patient_splits should return split DataFrames."""
        np.random.seed(42)
        n = 30
        df = pd.DataFrame({
            'image_path': [f"img_{i}.png" for i in range(n)],
            'patient_id': [f"P{i//3:02d}" for i in range(n)],
            'label': np.random.randint(0, 3, n)
        })

        train_df, val_df, test_df = create_patient_splits(
            dataframe=df,
            patient_id_column='patient_id',
            label_columns=['label'],
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            stratify=True,
            random_state=42
        )

        assert len(train_df) + len(val_df) + len(test_df) == n
        assert 'split' in train_df.columns
        assert 'split' in val_df.columns
        assert 'split' in test_df.columns

        # Check no patient overlap
        train_patients = set(train_df['patient_id'])
        val_patients = set(val_df['patient_id'])
        test_patients = set(test_df['patient_id'])

        assert len(train_patients & val_patients) == 0
        assert len(train_patients & test_patients) == 0
        assert len(val_patients & test_patients) == 0

        # Check split values
        assert (train_df['split'] == 'train').all()
        assert (val_df['split'] == 'val').all()
        assert (test_df['split'] == 'test').all()

    def test_splitter_invalid_ratios(self):
        """PatientSplitter should reject invalid ratios."""
        with pytest.raises(ValueError):
            PatientSplitter(
                patient_ids=['P1', 'P2'],
                labels=[0, 1],
                train_ratio=0.5,
                val_ratio=0.3,
                test_ratio=0.1  # Sum = 0.9, not 1.0
            )

    def test_splitter_cv_split(self):
        """PatientSplitter should support cross-validation splits."""
        np.random.seed(42)
        n_samples = 60
        n_patients = 12
        patient_ids = np.repeat([f"P{i:03d}" for i in range(n_patients)], n_samples // n_patients)
        labels = np.random.randint(0, 3, n_samples)

        splitter = PatientSplitter(
            patient_ids=patient_ids,
            labels=labels,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            stratify=True,
            random_state=42,
            n_splits=3
        )

        cv_splits = splitter.split()

        assert isinstance(cv_splits, list)
        assert len(cv_splits) == 3

        for train_idx, val_idx, test_idx in cv_splits:
            # Check no overlap within each fold
            train_p = set(patient_ids[train_idx])
            val_p = set(patient_ids[val_idx])
            test_p = set(patient_ids[test_idx])

            assert len(train_p & val_p) == 0
            assert len(train_p & test_p) == 0
            assert len(val_p & test_p) == 0


# ============== Integration Tests ==============

class TestDataPipelineIntegration:
    """Integration tests combining datasets and splits."""

    def test_chest_dataset_with_splitter(self, chest_dataframe, temp_image_dir):
        """ChestXrayDataset should work with PatientSplitter."""
        dataset = ChestXrayDataset(
            dataframe=chest_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        # Get splits using dataset's built-in method
        train_idx, val_idx, test_idx = dataset.get_split_indices(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            stratify=True,
            random_state=42
        )

        # Check no patient overlap
        train_patients = set(dataset.get_patient_ids()[i] for i in train_idx)
        val_patients = set(dataset.get_patient_ids()[i] for i in val_idx)
        test_patients = set(dataset.get_patient_ids()[i] for i in test_idx)

        assert len(train_patients & val_patients) == 0
        assert len(train_patients & test_patients) == 0
        assert len(val_patients & test_patients) == 0

    def test_skin_dataset_with_splitter(self, skin_dataframe, temp_image_dir):
        """SkinLesionDataset should work with PatientSplitter."""
        dataset = SkinLesionDataset(
            dataframe=skin_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        train_idx, val_idx, test_idx = dataset.get_split_indices(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            stratify=True,
            random_state=42
        )

        train_patients = set(dataset.get_patient_ids()[i] for i in train_idx)
        val_patients = set(dataset.get_patient_ids()[i] for i in val_idx)
        test_patients = set(dataset.get_patient_ids()[i] for i in test_idx)

        assert len(train_patients & val_patients) == 0
        assert len(train_patients & test_patients) == 0
        assert len(val_patients & test_patients) == 0

    def test_retina_dataset_with_splitter(self, retina_dataframe, temp_image_dir):
        """RetinaDataset should work with PatientSplitter."""
        dataset = RetinaDataset(
            dataframe=retina_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        train_idx, val_idx, test_idx = dataset.get_split_indices(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            stratify=True,
            random_state=42
        )

        train_patients = set(dataset.get_patient_ids()[i] for i in train_idx)
        val_patients = set(dataset.get_patient_ids()[i] for i in val_idx)
        test_patients = set(dataset.get_patient_ids()[i] for i in test_idx)

        assert len(train_patients & val_patients) == 0
        assert len(train_patients & test_patients) == 0
        assert len(val_patients & test_patients) == 0

    def test_dataloader_compatibility(self, chest_dataframe, temp_image_dir):
        """Datasets should work with PyTorch DataLoader."""
        from torch.utils.data import DataLoader

        dataset = ChestXrayDataset(
            dataframe=chest_dataframe,
            image_dir=temp_image_dir,
            train=False
        )

        loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)

        batch = next(iter(loader))

        assert 'image' in batch
        assert 'labels' in batch
        assert 'patient_id' in batch

        assert batch['image'].shape == (4, 3, 224, 224)
        assert batch['labels'].shape == (4, 8)
        assert len(batch['patient_id']) == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])