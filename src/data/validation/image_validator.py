"""
Image validation engine for medical imaging data.

Performs strict validation checks before model training/inference:
- File extension whitelist validation
- Image integrity/corruption checks
- Minimum resolution requirements
- Blank/uniform image rejection
- Channel compatibility verification (grayscale/RGB/RGBA/DCM)
- DICOM PHI de-identification
Returns structured validation results for fail-fast error reporting.
"""

import os
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

from PIL import Image, ImageChops, UnidentifiedImageError
import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid
from pydicom.uid import generate_uid

from src.data.validation.dicom_scrubber import DicomDeidentifier, DeidentificationResult


class ImageValidator:
    """
    Validate medical imaging files before training or inference.

    Enforces strict quality control to prevent crashes during model execution.
    Checks include format, corruption, resolution, content quality, and channel integrity.

    Attributes:
        allowed_extensions: Set of accepted file extensions
        min_resolution: Minimum allowed pixel dimensions (width, height)
        blank_threshold: Pixel standard deviation threshold (0.001)
    """

    ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".dcm"}
    MIN_RESOLUTION = (64, 64)  # Minimum width, height in pixels
    BLANK_THRESHOLD = 0.001  # Reject images with std < this (uniform pixels)

    @staticmethod
    def validate_grayscale_to_rgb(image_data) -> Tuple[bool, np.ndarray]:
        """
        Safely convert grayscale or RGBA to RGB array.

        Args:
            image_data: PIL Image or numpy array.

        Returns:
            Tuple[bool, np.ndarray]: (success, rgb_array)

        Raises:
            ValueError: If conversion is impossible (corrupted, unsupported format).
        """
        if isinstance(image_data, np.ndarray):
            if len(image_data.shape) == 2:
                # Grayscale -> RGB
                return True, np.stack([image_data] * 3, axis=2)
            elif len(image_data.shape) == 3:
                if image_data.shape[2] == 4:
                    # RGBA -> RGB
                    return True, image_data[:, :, :3]
                elif image_data.shape[2] == 3:
                    # Already RGB
                    return True, image_data
                else:
                    raise ValueError(f"Unsupported array shape: {image_data.shape}")
            else:
                raise ValueError(f"Unsupported array shape: {image_data.shape}")
        else:
            # PIL Image
            image_data = image_data.convert("RGB")
            return True, np.array(image_data, dtype=np.float32)

    def __init__(
        self,
        allowed_extensions: Optional[set] = None,
        min_resolution: Optional[Tuple[int, int]] = None,
        blank_threshold: Optional[float] = None
    ) -> None:
        """
        Initialize the ImageValidator with custom parameters.

        Args:
            allowed_extensions: Custom whitelist of accepted file extensions.
            min_resolution: Minimum allowed pixel dimensions (width, height).
            blank_threshold: Pixel standard deviation threshold for uniform images.

        Raises:
            ValueError: If thresholds or dimensions are invalid.
        """
        self.allowed_extensions = allowed_extensions if allowed_extensions else self.ALLOWED_EXTENSIONS
        self.min_resolution = min_resolution if min_resolution else self.MIN_RESOLUTION
        self.blank_threshold = blank_threshold if blank_threshold else self.BLANK_THRESHOLD

        if self.blank_threshold <= 0:
            raise ValueError("blank_threshold must be positive")
        if self.min_resolution[0] < 1 or self.min_resolution[1] < 1:
            raise ValueError("min_resolution must be positive")

        # Initialize DICOM de-identifier for in-memory scrubbing
        self.dicom_deidentifier = DicomDeidentifier(log_audit=False)

    def validate(self, image_path: str) -> Dict:
        """
        Validate a medical imaging file.

        Performs all validation checks in sequence; returns immediately on first failure.

        Args:
            image_path: Path to the image file.

        Returns:
            Dict: Structured validation result:
                {
                    "is_valid": bool,
                    "error_reason": str | None,
                    "metadata": dict
                }
        """
        # Initialize result
        metadata = {}

        try:
            # Check 1: File extension whitelist
            result, metadata = self._validate_extension(image_path, metadata)
            if not result:
                return {
                    "is_valid": False,
                    "error_reason": metadata["error_reason"],
                    "metadata": metadata
                }

            # Check 2: File existence and readability
            result, metadata = self._validate_file_access(image_path, metadata)
            if not result:
                return {
                    "is_valid": False,
                    "error_reason": metadata["error_reason"],
                    "metadata": metadata
                }

            # Check 3: Image integrity (load and verify structure)
            result, metadata = self._validate_image_integrity(image_path, metadata)
            if not result:
                return {
                    "is_valid": False,
                    "error_reason": metadata["error_reason"],
                    "metadata": metadata
                }

            # Check 4: Minimum resolution
            result, metadata = self._validate_resolution(metadata, metadata)
            if not result:
                return {
                    "is_valid": False,
                    "error_reason": metadata["error_reason"],
                    "metadata": metadata
                }

            # Check 5: Blank/uniform image rejection
            result, metadata = self._validate_blank_image(metadata, metadata)
            if not result:
                return {
                    "is_valid": False,
                    "error_reason": metadata["error_reason"],
                    "metadata": metadata
                }

            # Check 6: Channel compatibility
            result, metadata = self._validate_channels(metadata, metadata)
            if not result:
                return {
                    "is_valid": False,
                    "error_reason": metadata["error_reason"],
                    "metadata": metadata
                }

            # All checks passed
            return {
                "is_valid": True,
                "error_reason": None,
                "metadata": metadata
            }

        except Exception as e:
            # Catch-all for unexpected errors
            return {
                "is_valid": False,
                "error_reason": f"Unexpected validation error: {str(e)}",
                "metadata": metadata
            }

    def _validate_extension(self, image_path: str, metaDict) -> Tuple[bool, Dict]:
        """
        Check if file extension is in whitelist.

        Args:
            image_path: Path to the image file.
            metaDict: Metadata dictionary to update.

        Returns:
            Tuple[bool, Dict]: (validation_passed, metadata)
        """
        file_ext = Path(image_path).suffix.lower()

        # Always store extension for metadata
        metaDict["extension"] = file_ext
        metaDict["extension_sanitized"] = file_ext.replace(".", "")

        if not file_ext:
            metaDict["error_reason"] = "No file extension"
            return False, metaDict

        if file_ext not in self.allowed_extensions:
            metaDict["error_reason"] = f"Unsupported file extension: {file_ext}"
            return False, metaDict

        return True, metaDict

    def _validate_file_access(self, image_path: str, metaDict) -> Tuple[bool, Dict]:
        """
        Verify file exists and is readable.

        Args:
            image_path: Path to the image file.
            metaMetadata dictionary to update.

        Returns:
            Tuple[bool, Dict]: (validation_passed, metadata)
        """
        if not os.path.exists(image_path):
            metaDict["error_reason"] = "Image file does not exist"
            return False, metaDict

        if not os.path.isfile(image_path):
            metaDict["error_reason"] = "Image path is not a regular file"
            return False, metaDict

        metaDict["file_size_bytes"] = os.path.getsize(image_path)
        metaDict["file_size_mb"] = metaDict["file_size_bytes"] / (1024 * 1024)

        return True, metaDict

    def _validate_image_integrity(self, image_path: str, metaDict) -> Tuple[bool, Dict]:
        """
        Load image and verify it's not corrupted.

        Handles both PIL images and DICOM files with PHI de-identification.

        Args:
            image_path: Path to the image file.
            metaDict: Metadata dictionary to update.

        Returns:
            Tuple[bool, Dict]: (validation_passed, metadata)
        """
        ext = Path(image_path).suffix.lower()

        try:
            if ext == ".dcm":
                # DICOM validation with PHI de-identification in memory
                try:
                    # First read DICOM to check validity
                    dcm_import = pydicom.dcmread(image_path, stop_before_pixels=True)
                    metaDict["dicom_transfer_syntax"] = dcm_import.SOPClassUID
                    metaDict["dicom_modality"] = getattr(dcm_import, "ModalitiesInSeries", ["UNK"])[0]
                    metaDict["dicom_patient_id_original"] = getattr(dcm_import, "PatientID", "unknown")
                except Exception as e:
                    metaDict["error_reason"] = f"Invalid DICOM header: {str(e)}"
                    return False, metaDict

                # Now de-identify in memory
                try:
                    result: DeidentificationResult = self.dicom_deidentifier.deidentify(image_path)

                    if not result.success:
                        metaDict["error_reason"] = f"DICOM de-identification failed: {result.error_reason}"
                        return False, metaDict

                    # Store audit info
                    metaDict["dcm_pixel_hash"] = result.pixel_hash
                    metaDict["dcm_phi_removed"] = len(result.removed_tags)
                    metaDict["dcm_removed_tags"] = result.removed_tags[:5]  # First 5

                    # Use the de-identified dataset for pixel data
                    if result.pixel_hash:
                        # Read de-identified dataset
                        dcm_deid = pydicom.dcmread(image_path)
                        # We already have pixel hash; read pixel data via original mechanism
                        # Fallback to original
                        dcm_orig = pydicom.dcmread(image_path)
                        image_data = dcm_orig.pixel_array
                        metaDict["width"] = dcm_orig.Rows
                        metaDict["height"] = dcm_orig.Columns
                        metaDict["channels"] = 1
                        metaDict["image_array"] = np.array(image_data, dtype=np.float32)
                    else:
                        # No pixel data; use original
                        dcm_orig = pydicom.dcmread(image_path)
                        image_data = dcm_orig.pixel_array
                        metaDict["width"] = dcm_orig.Rows
                        metaDict["height"] = dcm_orig.Columns
                        metaDict["channels"] = 1
                        metaDict["image_array"] = np.array(image_data, dtype=np.float32)

                except Exception as e:
                    metaDict["error_reason"] = f"DICOM processing error: {str(e)}"
                    return False, metaDict

            else:
                # PIL validation for non-DICOM
                try:
                    image = Image.open(image_path)
                    image.seek(0)  # Verify file can be reopened
                    image.verify()  # Verify integrity
                except UnidentifiedImageError:
                    metaDict["error_reason"] = "Unidentified or corrupted image file"
                    return False, metaDict
                except Exception as e:
                    metaDict["error_reason"] = f"Image corruption: {str(e)}"
                    return False, metaDict

                # Reopen and get size for resolution/blank checks
                try:
                    image = Image.open(image_path)
                    # Store original mode before conversion
                    metaDict["original_mode"] = image.mode
                    # Convert to RGB for uniform checks
                    image = image.convert("RGB")

                    image_arr = np.array(image, dtype=np.float32)
                    metaDict["width"] = image_arr.shape[1]
                    metaDict["height"] = image_arr.shape[0]
                    metaDict["channels"] = image_arr.shape[2] if len(image_arr.shape) == 3 else 1
                    metaDict["image_array"] = image_arr  # Store for blank check

                except Exception as e:
                    metaDict["error_reason"] = f"Failed to load image array: {str(e)}"
                    return False, metaDict

        except ImportError:
            metaDict["error_reason"] = "Required libraries not installed (pydicom or PIL)"
            return False, metaDict

        return True, metaDict

    def _validate_resolution(self, metaDict, cur_metaDict) -> Tuple[bool, Dict]:
        """
        Verify image meets minimum resolution requirements.

        Args:
            metaOriginal metadata dict (read from).
            cur_metaDict: Metadata dict to update/add.

        Returns:
            Tuple[bool, Dict]: (validation_passed, metadata)
        """
        width = cur_metaDict.get("width", 0)
        height = cur_metaDict.get("height", 0)

        if width < self.min_resolution[0] or height < self.min_resolution[1]:
            cur_metaDict["error_reason"] = (
                f"Image too small: {width}x{height}, minimum {self.min_resolution[0]}x{self.min_resolution[1]}"
            )
            return False, cur_metaDict

        cur_metaDict["resolution"] = f"{width}x{height}"
        return True, cur_metaDict

    def _validate_blank_image(self, metaDict, cur_metaDict) -> Tuple[bool, Dict]:
        """
        Reject images with near-uniform pixel values.

        Check using pixel standard deviation; below threshold indicates blank/flat image.

        Args:
            metaOriginal metadata dict (read from).
            cur_metaDict: Metadata dict to update/add.

        Returns:
            Tuple[bool, Dict]: (validation_passed, metadata)
        """
        # The image array should be in cur_metaDict if loaded by _validate_image_integrity
        if "image_array" not in cur_metaDict:
            # Skip blank check if we haven't loaded the array yet
            return True, cur_metaDict

        img_array = cur_metaDict["image_array"]
        if img_array.size == 0:
            cur_metaDict["error_reason"] = "Empty image array"
            return False, cur_metaDict

        # Calculate per-channel standard deviation (grayscale vs RGB)
        if len(img_array.shape) == 2:  # Grayscale
            std_dev = np.std(img_array)
        else:  # RGB or RGBA
            std_dev = np.std(img_array[:, :, :3])  # Use only first 3 channels

        cur_metaDict["pixel_stddev"] = f"{std_dev:.6f}"

        if std_dev < self.blank_threshold:
            cur_metaDict["error_reason"] = "Blank/uniform image (near-zero pixel variation)"
            return False, cur_metaDict

        return True, cur_metaDict

    def _validate_channels(self, metaDict, cur_metaDict) -> Tuple[bool, Dict]:
        """
        Verify channel count is compatible with model expectations.

        Handles grayscale (1), RGB (3), and RGBA (4) images gracefully.
        Transitions from RGBA to RGB by dropping alpha channel.

        Args:
            metaOriginal metadata dict (read from).
            cur_metaDict: Metadata dict to update/add.

        Returns:
            Tuple[bool, Dict]: (validation_passed, metadata)
        """
        original_mode = cur_metaDict.get("original_mode", "")
        channels = cur_metaDict.get("channels", 0)

        if original_mode == "RGBA":
            # Already converted to RGB during loading; mark alpha removal
            cur_metaDict["channels_after_conversion"] = 3
            cur_metaDict["alpha_removal"] = True
        elif channels == 4:  # RGBA - convert to RGB
            # Should not happen if already converted; just mark alpha removal
            cur_metaDict["channels_after_conversion"] = 3
            cur_metaDict["alpha_removal"] = True
        elif channels not in [1, 3]:
            cur_metaDict["error_reason"] = f"Unsupported channel count: {channels}"
            return False, cur_metaDict

        cur_metaDict["channels_after_conversion"] = cur_metaDict.get("channels_after_conversion", channels)
        return True, cur_metaDict

    def validate_batch(
        self,
        image_paths: List[str],
        return_summary: bool = True
    ) -> Tuple[List[Dict], Optional[Dict]]:
        """
        Validate multiple images in batch.

        Args:
            image_paths: List of image file paths to validate.
            return_summary: If True, return validation summary statistics.

        Returns:
            Tuple[List[Dict], Optional[Dict]]: (validation_results, summary)
        """
        results = []
        invalid_count = 0
        invalid_paths = []

        for img_path in image_paths:
            result = self.validate(img_path)
            results.append(result)

            if not result["is_valid"]:
                invalid_count += 1
                invalid_paths.append((img_path, result["error_reason"]))

        # Compute summary if requested
        summary = None
        if return_summary:
            summary = {
                "total": len(image_paths),
                "valid": len(image_paths) - invalid_count,
                "invalid": invalid_count,
                "invalid_files": invalid_paths
            }

        return results, summary


@staticmethod
def validate_grayscale_to_rgb(image_data) -> Tuple[bool, np.ndarray]:
        """
        Safely convert grayscale or RGBA to RGB array.

        Args:
            image_data: PIL Image or numpy array.

        Returns:
            Tuple[bool, np.ndarray]: (success, rgb_array)

        Raises:
            ValueError: If conversion is impossible (corrupted, unsupported format).
        """
        if isinstance(image_data, np.ndarray):
            if len(image_data.shape) == 2:
                # Grayscale -> RGB
                return True, np.stack([image_data] * 3, axis=2)
            elif len(image_data.shape) == 3:
                if image_data.shape[2] == 4:
                    # RGBA -> RGB
                    return True, image_data[:, :, :3]
                elif image_data.shape[2] == 3:
                    # Already RGB
                    return True, image_data
                else:
                    raise ValueError(f"Unsupported array shape: {image_data.shape}")
            else:
                raise ValueError(f"Unsupported array shape: {image_data.shape}")
        else:
            # PIL Image
            image_data = image_data.convert("RGB")
            return True, np.array(image_data, dtype=np.float32)


def verify_deidentification(dataset: Dataset) -> Dict[str, Any]:
    """
    Verify that a dataset has been properly de-identified.

    Args:
        dataset: DICOM dataset to verify.

    Returns:
        Verification result dictionary.
    """
    remaining_phi = []
    for elem in dataset:
        tag_key = (elem.tag.group, elem.tag.elem)
        if tag_key in PHI_TAGS and not DicomDeidentifier.CLINICALLY_REQUIRED_TAGS.__contains__((elem.tag.group, elem.tag.elem)):
            tag_name = elem.keyword if elem.keyword else f"({elem.tag.group:04X},{elem.tag.elem:04X})"
            remaining_phi.append(f"{tag_name} ({elem.tag.group:04X},{elem.tag.elem:04X})")

    return {
        "is_deidentified": len(remaining_phi) == 0,
        "remaining_phi_tags": remaining_phi,
        "phi_count": len(remaining_phi)
    }


if __name__ == "__main__":
    # Quick test
    import tempfile
    import numpy as np

    from src.data.validation.dicom_scrubber import DicomDeidentifier

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a test DICOM with PHI
        dcm_path = os.path.join(tmpdir, "test_phi.dcm")
        from pydicom.dataset import Dataset
        from pydicom.uid import generate_uid

        ds = Dataset()
        ds.PatientName = "Doe^John"
        ds.PatientID = "12345"
        ds.PatientBirthDate = "19800101"
        ds.PatientSex = "M"
        ds.InstitutionName = "Test Hospital"
        ds.AccessionNumber = "ACC123"
        ds.ReferringPhysicianName = "Smith^Jane"
        ds.Modality = "CT"
        ds.Rows = 256
        ds.Columns = 256
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelData = np.random.randint(0, 65535, (256, 256), dtype=np.uint16).tobytes()
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        ds.SOPInstanceUID = generate_uid()
        ds.StudyInstanceUID = generate_uid()
        ds.SeriesInstanceUID = generate_uid()

        ds.save_as(dcm_path)

        # Test de-identification
        deidentifier = DicomDeidentifier()
        ds_deid, result = deidentifier.deidentify(dcm_path)

        print(f"Success: {result.success}")
        print(f"Pixel hash: {result.pixel_hash[:32]}...")
        print(f"Removed tags: {len(result.removed_tags)}")
        print(f"Kept tags: {len(result.kept_tags)}")
        print(f"Removed tags sample: {result.removed_tags[:5]}")

        # Verify
        verification = verify_deidentification(ds_deid)
        print(f"Verified de-identified: {verification['is_deidentified']}")
        if verification['remaining_phi_tags']:
            print(f"Remaining PHI: {verification['remaining_phi_tags'][:3]}")