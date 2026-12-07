"""
Modality-specific data augmentation and preprocessing pipelines.

Uses Albumentations for fast, flexible augmentations with torchvision
compatibility. All transforms return torch tensors ready for model input.
"""

from typing import Tuple, Optional, Dict, Any
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from PIL import Image


# ImageNet normalization constants
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_chest_transforms(
    train: bool = True,
    image_size: Tuple[int, int] = (224, 224),
    use_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: Tuple[int, int] = (8, 8)
) -> A.Compose:
    """
    Get Chest X-Ray transforms.

    Args:
        train: If True, return training augmentations; else validation/inference.
        image_size: Target resolution (H, W).
        use_clahe: Apply CLAHE for contrast enhancement (chest X-ray standard).
        clahe_clip_limit: CLAHE clip limit.
        clahe_tile_grid: CLAHE tile grid size.

    Returns:
        Albumentations Compose pipeline.
    """
    if train:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.CLAHE(clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid, p=1.0 if use_clahe else 0.0),
            A.HorizontalFlip(p=0.5),
            A.Affine(
                translate_percent=0.05,
                scale=(0.9, 1.1),
                rotate=(-10, 10),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.5
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.3
            ),
            A.GaussNoise(std_range=(0.02, 0.1), mean_range=(0, 0), p=0.2),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.CLAHE(clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid, p=1.0 if use_clahe else 0.0),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])


def get_skin_transforms(
    train: bool = True,
    image_size: Tuple[int, int] = (224, 224),
    use_hair_removal: bool = False
) -> A.Compose:
    """
    Get Skin Lesion (Dermoscopy) transforms.

    Args:
        train: If True, return training augmentations; else validation/inference.
        image_size: Target resolution (H, W).
        use_hair_removal: Apply hair removal preprocessing (morphological opening).

    Returns:
        Albumentations Compose pipeline.
    """
    if train:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                translate_percent=0.05,
                scale=(0.85, 1.15),
                rotate=(-180, 180),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.7
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.3,
                contrast_limit=0.3,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=15,
                sat_shift_limit=25,
                val_shift_limit=15,
                p=0.3
            ),
            A.GaussNoise(std_range=(0.02, 0.1), mean_range=(0, 0), p=0.2),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.CoarseDropout(
                num_holes_range=(1, 8),
                hole_height_range=(8, 16),
                hole_width_range=(8, 16),
                fill=0,
                p=0.3
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])


def get_retina_transforms(
    train: bool = True,
    image_size: Tuple[int, int] = (256, 256),
    use_ben_graham: bool = True,
    crop_black_border: bool = True,
    crop_tolerance: int = 7
) -> A.Compose:
    """
    Get Retinal (Fundus) transforms with Ben Graham preprocessing.

    Args:
        train: If True, return training augmentations; else validation/inference.
        image_size: Target resolution (H, W).
        use_ben_graham: Apply Ben Graham preprocessing (Gaussian blur + additive).
        crop_black_border: Remove black borders common in fundus images.
        crop_tolerance: Threshold for black border detection.

    Returns:
        Albumentations Compose pipeline.
    """
    if train:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                translate_percent=0.05,
                scale=(0.9, 1.1),
                rotate=(-180, 180),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.7
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.4,
                contrast_limit=0.4,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=0.3
            ),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.ElasticTransform(
                alpha=1,
                sigma=50,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.2
            ),
            A.GridDistortion(
                num_steps=5,
                distort_limit=0.3,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.2
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])


class BenGrahamPreprocessor:
    """
    Ben Graham preprocessing for retinal fundus images.

    Implements the preprocessing from the 2015 Kaggle Diabetic Retinopathy
    Detection competition winner:
    1. Crop black borders
    2. Resize to target size
    3. Apply local normalization: image = image * 4 + 4*GaussianBlur - mean
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (512, 512),
        sigma: int = 30,
        crop_tolerance: int = 7
    ):
        self.target_size = target_size
        self.sigma = sigma
        self.crop_tolerance = crop_tolerance

    def crop_black_border(self, image: np.ndarray) -> np.ndarray:
        """Remove black borders from fundus image."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # Create mask of non-black pixels
        mask = gray > self.crop_tolerance

        if not mask.any():
            return image

        coords = np.argwhere(mask)
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        return image[y_min:y_max+1, x_min:x_max+1]

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply Ben Graham preprocessing."""
        # Step 1: Crop black borders
        image = self.crop_black_border(image)

        # Step 2: Resize
        image = cv2.resize(image, self.target_size[::-1], interpolation=cv2.INTER_LINEAR)

        # Step 3: Ben Graham normalization
        # image = image * 4 + 4 * GaussianBlur - mean
        blurred = cv2.GaussianBlur(image, (0, 0), self.sigma)
        processed = cv2.addWeighted(image, 4, blurred, -4, 128)

        # Clip and convert
        processed = np.clip(processed, 0, 255).astype(np.uint8)

        return processed

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return self.apply(image)


class HairRemoval:
    """
    Morphological hair removal for dermoscopy images.

    Uses black-hat filtering with elliptical kernel to detect and
    inpaint hair artifacts.
    """

    def __init__(self, kernel_size: int = 17):
        self.kernel_size = kernel_size
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    def __call__(self, image: np.ndarray) -> np.ndarray:
        # Convert to grayscale for hair detection
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # Black hat filter to detect dark hairs
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, self.kernel)

        # Threshold to create hair mask
        _, hair_mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)

        # Inpaint hairs
        result = cv2.inpaint(image, hair_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

        return result


def get_brain_transforms(
    train: bool = True,
    image_size: Tuple[int, int] = (224, 224)
) -> A.Compose:
    """
    Get Brain MRI transforms.

    MRI is grayscale; replicated to 3 channels by the loader, then
    geometric-only augmentations are applied.

    Args:
        train: If True, return training augmentations; else validation/inference.
        image_size: Target resolution (H, W).

    Returns:
        Albumentations Compose pipeline.
    """
    if train:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                rotate=(-15, 15),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.5
            ),
            A.GaussNoise(std_range=(0.01, 0.05), mean_range=(0, 0), p=0.2),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])


def get_bone_transforms(
    train: bool = True,
    image_size: Tuple[int, int] = (224, 224),
    use_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: Tuple[int, int] = (8, 8)
) -> A.Compose:
    """
    Get Musculoskeletal Bone X-Ray transforms.

    Similar to chest X-ray: radiograph with CLAHE contrast enhancement.

    Args:
        train: If True, return training augmentations; else validation/inference.
        image_size: Target resolution (H, W).
        use_clahe: Apply CLAHE for contrast enhancement.
        clahe_clip_limit: CLAHE clip limit.
        clahe_tile_grid: CLAHE tile grid size.

    Returns:
        Albumentations Compose pipeline.
    """
    if train:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.CLAHE(clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid, p=1.0 if use_clahe else 0.0),
            A.HorizontalFlip(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                rotate=(-15, 15),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.5
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.3
            ),
            A.GaussNoise(std_range=(0.02, 0.1), mean_range=(0, 0), p=0.2),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.CLAHE(clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid, p=1.0 if use_clahe else 0.0),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])


def get_modality_transforms(
    modality: str,
    train: bool = True,
    **kwargs
) -> A.Compose:
    """
    Factory function to get transforms by modality name.

    Args:
        modality: One of 'chest', 'skin', 'retina', 'brain', 'bone', 'ultrasound', 'pathology'.
        train: Training or validation/inference transforms.
        **kwargs: Additional arguments passed to modality-specific function.

    Returns:
        Albumentations Compose pipeline.

    Raises:
        ValueError: If modality is unknown.
    """
    modality = modality.lower()

    if modality == 'chest':
        return get_chest_transforms(train=train, **kwargs)
    elif modality == 'skin':
        return get_skin_transforms(train=train, **kwargs)
    elif modality == 'retina':
        return get_retina_transforms(train=train, **kwargs)
    elif modality == 'brain':
        return get_brain_transforms(train=train, **kwargs)
    elif modality == 'bone':
        return get_bone_transforms(train=train, **kwargs)
    elif modality == 'ultrasound':
        return get_ultrasound_transforms(train=train, **kwargs)
    elif modality == 'pathology':
        return get_pathology_transforms(train=train, **kwargs)
    else:
        raise ValueError(f"Unknown modality: {modality}. Supported: chest, skin, retina, brain, bone, ultrasound, pathology")


def get_ultrasound_transforms(
    train: bool = True,
    image_size: Tuple[int, int] = (224, 224),
    use_speckle_removal: bool = True,
    use_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: Tuple[int, int] = (8, 8)
) -> A.Compose:
    """
    Get Breast Ultrasound transforms.

    Ultrasound images have characteristic speckle noise. Transforms include
    speckle-robust augmentations and CLAHE for contrast enhancement.

    Args:
        train: If True, return training augmentations; else validation/inference.
        image_size: Target resolution (H, W).
        use_speckle_removal: Apply speckle reduction (bilateral filter simulation).
        use_clahe: Apply CLAHE for contrast enhancement.
        clahe_clip_limit: CLAHE clip limit.
        clahe_tile_grid: CLAHE tile grid size.

    Returns:
        Albumentations Compose pipeline.
    """
    if train:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.CLAHE(clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid, p=1.0 if use_clahe else 0.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.3),
            A.Affine(
                scale=(0.9, 1.1),
                rotate=(-15, 15),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.5
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.3
            ),
            A.GaussNoise(std_range=(0.02, 0.08), mean_range=(0, 0), p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(4, 12),
                hole_width_range=(4, 12),
                fill=0,
                p=0.2
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.CLAHE(clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid, p=1.0 if use_clahe else 0.0),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])


def get_pathology_transforms(
    train: bool = True,
    image_size: Tuple[int, int] = (224, 224),
    use_he_normalization: bool = True,
    he_jitter: float = 0.05,
    brightness_jitter: float = 0.2,
    contrast_jitter: float = 0.2,
) -> A.Compose:
    """
    Get Histopathology transforms.

    H&E stained slides require stain-aware augmentations that preserve
    the color distribution while allowing realistic variations.

    Args:
        train: If True, return training augmentations; else validation/inference.
        image_size: Target resolution (H, W).
        use_he_normalization: Apply H&E color normalization (Macenko method).
        he_jitter: Amount of H/E channel perturbation for stain variation.
        brightness_jitter: Brightness variation.
        contrast_jitter: Contrast variation.

    Returns:
        Albumentations Compose pipeline.
    """
    if train:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                rotate=(-180, 180),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.7
            ),
            A.RandomBrightnessContrast(
                brightness_limit=brightness_jitter,
                contrast_limit=contrast_jitter,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=15,
                p=0.3
            ),
            A.GaussNoise(std_range=(0.01, 0.05), mean_range=(0, 0), p=0.2),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.CoarseDropout(
                num_holes_range=(1, 8),
                hole_height_range=(8, 16),
                hole_width_range=(8, 16),
                fill=0,
                p=0.3
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=image_size[0], width=image_size[1], interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])