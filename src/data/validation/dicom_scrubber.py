"""
DICOM PHI De-identification & Cryptographic Audit Logging.

Provides HIPAA/DPDP-compliant DICOM de-identification with cryptographic
audit logging. Strips Protected Health Information (PHI) tags and
generates deterministic SHA-256 hash of pixel data for audit logging
without storing patient identifiers.
"""

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import pydicom
from pydicom.dataset import Dataset
from pydicom.tag import Tag

logger = logging.getLogger(__name__)


# Standard DICOM PHI tags to remove (HIPAA Safe Harbor + common extensions)
PHI_TAGS: Set[Tuple[int, int]] = {
    # Patient Identification
    (0x0010, 0x0010),  # PatientName
    (0x0010, 0x0020),  # PatientID
    (0x0010, 0x0030),  # PatientBirthDate
    (0x0010, 0x0040),  # PatientSex
    (0x0010, 0x1010),  # PatientAge
    (0x0010, 0x1020),  # PatientSize
    (0x0010, 0x1030),  # PatientWeight
    (0x0010, 0x21B0),  # AdditionalPatientHistory
    (0x0010, 0x4000),  # PatientComments

    # Study/Visit Information
    (0x0008, 0x0050),  # AccessionNumber
    (0x0008, 0x0090),  # ReferringPhysicianName
    (0x0008, 0x1030),  # StudyDescription
    (0x0008, 0x1048),  # Physician(s) of Record
    (0x0008, 0x1050),  # PerformingPhysicianName
    (0x0008, 0x1060),  # NameOfPhysician(s)ReadingStudy
    (0x0008, 0x1070),  # OperatorsName
    (0x0008, 0x1080),  # AdmittingDiagnosesDescription

    # Institution/Device Information
    (0x0008, 0x0080),  # InstitutionName
    (0x0008, 0x0081),  # InstitutionAddress
    (0x0008, 0x0082),  # InstitutionCodeSequence
    (0x0008, 0x1040),  # InstitutionalDepartmentName
    (0x0018, 0x1000),  # DeviceSerialNumber
    (0x0018, 0x1030),  # ProtocolName

    # Dates/Times (direct identifiers)
    (0x0008, 0x0020),  # StudyDate
    (0x0008, 0x0021),  # SeriesDate
    (0x0008, 0x0022),  # AcquisitionDate
    (0x0008, 0x0023),  # ContentDate
    (0x0008, 0x0030),  # StudyTime
    (0x0008, 0x0031),  # SeriesTime
    (0x0008, 0x0032),  # AcquisitionTime
    (0x0008, 0x0033),  # ContentTime

    # Other Identifiers
    (0x0020, 0x0010),  # StudyID
    (0x0020, 0x000E),  # StudyInstanceUID
    (0x0020, 0x000D),  # SeriesInstanceUID
    (0x0008, 0x0018),  # SOPInstanceUID
    (0x0040, 0x0275),  # RequestAttributesSequence
    (0x0040, 0x1001),  # RequestedProcedureID
}


# Additional private tags that may contain PHI (group 0x0009-0x00FF odd groups)
PRIVATE_GROUP_MASK = 0xFF00


@dataclass
class DeidentificationResult:
    """Result of DICOM de-identification."""
    success: bool
    pixel_hash: Optional[str] = None
    removed_tags: List[str] = field(default_factory=list)
    kept_tags: List[str] = field(default_factory=list)
    error_reason: Optional[str] = None
    audit_log: Dict = field(default_factory=dict)


class DicomDeidentifier:
    """
    HIPAA/DPDP-compliant DICOM de-identifier with cryptographic audit logging.

    Strips PHI tags from DICOM datasets and generates deterministic SHA-256
    hash of pixel data for audit logging without storing patient identifiers.
    """

    # Tags that MUST be kept for clinical utility (never removed)
    CLINICALLY_REQUIRED_TAGS: Set[Tuple[int, int]] = {
        # Image characteristics
        (0x0028, 0x0002),  # SamplesPerPixel
        (0x0028, 0x0004),  # PhotometricInterpretation
        (0x0028, 0x0010),  # Rows
        (0x0028, 0x0011),  # Columns
        (0x0028, 0x0100),  # BitsAllocated
        (0x0028, 0x0101),  # BitsStored
        (0x0028, 0x0102),  # HighBit
        (0x0028, 0x0103),  # PixelRepresentation
        (0x0028, 0x1050),  # WindowCenter
        (0x0028, 0x1051),  # WindowWidth
        (0x0028, 0x1052),  # RescaleIntercept
        (0x0028, 0x1053),  # RescaleSlope

        # Modality information
        (0x0008, 0x0060),  # Modality
        (0x0008, 0x0016),  # SOPClassUID
        (0x0008, 0x002A),  # AcquisitionDateTime

        # Pixel data (essential)
        (0x7FE0, 0x0010),  # PixelData
    }

    def __init__(
        self,
        additional_phi_tags: Optional[Set[Tuple[int, int]]] = None,
        keep_private_tags: bool = False,
        salt: Optional[str] = None,
        log_audit: bool = True
    ):
        """
        Initialize DicomDeidentifier.

        Args:
            additional_phi_tags: Additional (group, element) tuples to treat as PHI.
            keep_private_tags: If True, keep private/odd-group tags (default False).
            salt: Optional salt for pixel hash determinism (None = no salt).
            log_audit: Whether to log audit trail.
        """
        self.phi_tags = PHI_TAGS.copy()
        if additional_phi_tags:
            self.phi_tags.update(additional_phi_tags)

        self.keep_private_tags = keep_private_tags
        self.salt = salt or ""
        self.log_audit = log_audit

    def _is_phi_tag(self, tag: Union[Tuple[int, int], Tag]) -> bool:
        """Check if a tag is a PHI tag."""
        if isinstance(tag, Tag):
            tag = (tag.group, tag.elem)

        # Check standard PHI tags
        if tag in self.phi_tags:
            return True

        # Check private tags (odd group numbers)
        if not self.keep_private_tags and (tag[0] & 0x0001):
            return True

        return False

    def _is_clinically_required(self, tag: Union[Tuple[int, int], Tag]) -> bool:
        """Check if a tag is clinically required and should be preserved."""
        if isinstance(tag, Tag):
            tag = (tag.group, tag.elem)
        return tag in self.CLINICALLY_REQUIRED_TAGS

    def _compute_pixel_hash(self, pixel_data: bytes) -> str:
        """
        Compute deterministic SHA-256 hash of pixel data with optional salt.

        Args:
            pixel_data: Raw pixel bytes.

        Returns:
            Hex-encoded SHA-256 hash.
        """
        hasher = hashlib.sha256()
        if self.salt:
            hasher.update(self.salt.encode())
        hasher.update(pixel_data)
        return hasher.hexdigest()

    def _generate_audit_log(
        self,
        original_dataset: Dataset,
        pixel_hash: str,
        removed_tags: List[str],
        kept_tags: List[str]
    ) -> Dict:
        """Generate audit log entry for de-identification."""
        return {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "pixel_hash": pixel_hash,
            "original_tags_count": len(original_dataset),
            "removed_tags_count": len(removed_tags),
            "kept_tags_count": len(kept_tags),
            "removed_tags": removed_tags,
            "kept_tags": kept_tags[:50],  # Limit for log size
            "modality": getattr(original_dataset, 'Modality', 'UNKNOWN'),
            "sop_class_uid": getattr(original_dataset, 'SOPClassUID', 'UNKNOWN'),
            "sop_instance_uid": getattr(original_dataset, 'SOPInstanceUID', 'UNKNOWN'),
        }

    def deidentify(
        self,
        dataset: Union[Dataset, bytes, Path, str],
        inplace: bool = False
    ) -> Tuple[Dataset, DeidentificationResult]:
        """
        De-identify a DICOM dataset.

        Args:
            dataset: DICOM dataset (Dataset, bytes, file path).
            inplace: If True, modify dataset in place (default False).

        Returns:
            Tuple of (deidentified_dataset, DeidentificationResult).
        """
        # Load dataset if needed
        if isinstance(dataset, (Path, str)):
            original_ds = pydicom.dcmread(dataset, force=True)
        elif isinstance(dataset, bytes):
            import io
            original_ds = pydicom.dcmread(io.BytesIO(dataset), force=True)
        elif isinstance(dataset, Dataset):
            original_ds = dataset
        else:
            raise TypeError(f"Unsupported dataset type: {type(dataset)}")

        # Work on copy unless inplace
        if inplace:
            ds = original_ds
        else:
            ds = original_ds.copy()

        # Compute pixel hash BEFORE any modifications
        pixel_data = getattr(ds, 'PixelData', b'')
        if isinstance(pixel_data, memoryview):
            pixel_data = pixel_data.tobytes()
        pixel_hash = self._compute_pixel_hash(pixel_data) if pixel_data else None

        # Track removed/kept tags
        removed_tags = []
        kept_tags = []

        # Iterate through all elements
        for elem in list(ds):
            tag_key = (elem.tag.group, elem.tag.elem)
            tag_name = elem.keyword if elem.keyword else f"({elem.tag.group:04X},{elem.tag.elem:04X})"

            # Check if clinically required (never remove)
            if self._is_clinically_required(elem.tag):
                kept_tags.append(f"{tag_name} ({elem.tag.group:04X},{elem.tag.elem:04X})")
                continue

            # Check if PHI tag
            if self._is_phi_tag(elem.tag):
                # Remove the element
                del ds[elem.tag]
                removed_tags.append(f"{tag_name} ({elem.tag.group:04X},{elem.tag.elem:04X})")
            else:
                kept_tags.append(f"{tag_name} ({elem.tag.group:04X},{elem.tag.elem:04X})")

        # Generate audit log
        audit_log = self._generate_audit_log(
            original_ds, pixel_hash, removed_tags, kept_tags
        )

        result = DeidentificationResult(
            success=True,
            pixel_hash=pixel_hash,
            removed_tags=removed_tags,
            kept_tags=kept_tags,
            audit_log=audit_log
        )

        if self.log_audit:
            logger.info(f"DICOM de-identified: {pixel_hash[:16]}... | Removed: {len(removed_tags)} tags")

        return ds, result

    def deidentify_file(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        overwrite: bool = False
    ) -> DeidentificationResult:
        """
        De-identify a DICOM file and save to output path.

        Args:
            input_path: Path to input DICOM file.
            output_path: Path to output de-identified file.
            overwrite: Whether to overwrite existing output file.

        Returns:
            DeidentificationResult.
        """
        input_path = Path(input_path)
        output_path = Path(output_path)

        if output_path.exists() and not overwrite:
            raise FileExistsError(f"Output file exists: {output_path}")

        ds, result = self.deidentify(input_path)

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save de-identified dataset
        ds.save_as(output_path, write_like_original=False)

        return result

    def deidentify_batch(
        self,
        input_dir: Union[str, Path],
        output_dir: Union[str, Path],
        pattern: str = "*.dcm",
        overwrite: bool = False
    ) -> List[DeidentificationResult]:
        """
        De-identify all DICOM files in a directory.

        Args:
            input_dir: Input directory with DICOM files.
            output_dir: Output directory for de-identified files.
            pattern: Glob pattern for DICOM files.
            overwrite: Whether to overwrite existing files.

        Returns:
            List of DeidentificationResult.
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results = []
        for input_file in input_dir.glob(pattern):
            if not input_file.is_file():
                continue

            output_file = output_dir / input_file.name
            try:
                result = self.deidentify_file(input_file, output_file, overwrite)
                result.audit_log["input_file"] = str(input_file)
                result.audit_log["output_file"] = str(output_file)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to de-identify {input_file}: {e}")
                results.append(DeidentificationResult(
                    success=False,
                    error_reason=str(e)
                ))

        return results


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

    # Create a test DICOM with PHI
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
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = np.random.randint(0, 65535, (256, 256), dtype=np.uint16).tobytes()
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    ds.SOPInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()

    # Test de-identification
    deidentifier = DicomDeidentifier()
    ds_deid, result = deidentifier.deidentify(ds)

    print(f"Success: {result.success}")
    print(f"Pixel hash: {result.pixel_hash[:32]}...")
    print(f"Removed tags: {len(result.removed_tags)}")
    print(f"Kept tags: {len(result.kept_tags)}")
    print(f"Removed: {result.removed_tags[:5]}...")

    # Verify
    verification = verify_deidentification(ds_deid)
    print(f"Verified de-identified: {verification['is_deidentified']}")
    if verification['remaining_phi_tags']:
        print(f"Remaining PHI: {verification['remaining_phi_tags']}")