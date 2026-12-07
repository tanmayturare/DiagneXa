from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import shutil
import pathlib
import uuid
import time
import hashlib
from datetime import datetime
from typing import Dict, Any, Optional, List

from src.inference.pipeline import InferencePipeline, InferenceConfig
from src.routing.router import ModelRouter
from src.data.validation.image_validator import ImageValidator
from src.data.validation.dicom_scrubber import DicomDeidentifier
from src.routing.modality_verifier import ZeroShotModalityVerifier

app = FastAPI(
    title="Diagnexa 2.0 API",
    description="MSc-level multi-modal medical imaging classification and severity grading service.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    active_modalities: list
    device: str
    version: str


class PredictionResponse(BaseModel):
    status: str
    modality: str
    file_hash: str
    predictions: Dict[str, float]
    top_predictions: Optional[List[Dict[str, Any]]] = None
    uncertainty: Optional[Dict[str, Any]] = None
    ood_status: Optional[Dict[str, Any]] = None
    faithfulness: Optional[Dict[str, Any]] = None
    gradcam_base64: Optional[str] = None
    file_hash_sha256: str
    timestamp: str


@app.on_event("startup")
async def startup_event():
    """Initialize global router and verifier on startup."""
    app.state.router = ModelRouter(verify_modality=True)
    app.state.validator = ImageValidator()
    app.state.dicom_deidentifier = DicomDeidentifier(log_audit=False)
    app.state.modality_verifier = ZeroShotModalityVerifier(fallback_mode="heuristic")


@app.get("/health", response_model=HealthResponse)
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "active_modalities": ["chest", "skin", "retina", "brain", "bone", "ultrasound", "pathology"],
        "device": "cpu",
        "version": "2.0.0"
    }


@app.get("/api/v1/modalities")
def list_modalities():
    return {
        "modalities": [
            {"name": "chest", "display_name": "Chest X-Ray", "description": "Chest X-ray multi-label pathology classification", "architecture": "DenseNet-121", "task_type": "multilabel", "classes": ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax"]},
            {"name": "skin", "display_name": "Skin Lesion", "description": "Skin lesion multi-class classification", "architecture": "EfficientNet-B0", "task_type": "multiclass", "classes": ["Melanoma", "Nevus", "Basal Cell Carcinoma", "Actinic Keratosis", "Benign Keratosis", "Dermatofibroma", "Vascular Lesion"]},
            {"name": "retina", "display_name": "Retinal Fundus", "description": "Retinal DR severity grading", "architecture": "EfficientNet-B0", "task_type": "ordinal", "classes": ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]},
            {"name": "brain", "display_name": "Brain MRI", "description": "Brain MRI tumor classification", "architecture": "EfficientNet-B2", "task_type": "multiclass", "classes": ["Normal", "Tumor", "Stroke"]},
            {"name": "bone", "display_name": "Bone X-Ray", "description": "Musculoskeletal bone abnormality detection", "architecture": "DenseNet-169", "task_type": "multiclass", "classes": ["Normal", "Abnormal"]},
            {"name": "ultrasound", "display_name": "Breast Ultrasound", "description": "Breast ultrasound BIRADS classification", "architecture": "EfficientNet-B2", "task_type": "multiclass", "classes": ["Normal", "Benign", "Malignant"]},
            {"name": "pathology", "display_name": "Histopathology", "description": "Histopathology tissue classification", "architecture": "DenseNet-121", "task_type": "multiclass", "classes": ["Normal", "Cancer"]}
        ]
    }


@app.post("/api/v1/validate")
async def validate_image(file: UploadFile = File(...)):
    """Validate an uploaded image file."""
    allowed_extensions = {".png", ".jpg", ".jpeg", ".dcm"}
    file_ext = pathlib.Path(file.filename).suffix.lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file format: {file_ext}. Allowed: {allowed_extensions}")

    return {"valid": True, "filename": file.filename, "extension": file_ext}


@app.post("/api/v1/predict/{modality}")
async def predict_image(
    modality: str,
    file: UploadFile = File(...),
    mc_samples: int = Form(default=10),
    enable_gradcam: bool = Form(default=True)
):
    """
    Run inference on uploaded medical image.

    Args:
        modality: Modality type (chest, skin, retina, brain, bone, ultrasound, pathology)
        file: Uploaded image file (PNG, JPEG, DICOM)
        mc_samples: Number of Monte Carlo dropout samples for uncertainty
        enable_gradcam: Whether to generate Grad-CAM heatmap
    """
    # Validate modality
    valid_modalities = ["chest", "skin", "retina", "brain", "bone", "ultrasound", "pathology"]
    if modality not in valid_modalities:
        raise HTTPException(status_code=400, detail=f"Invalid modality type: {modality}. Must be one of: {', '.join(valid_modalities)}")

    # Validate file extension
    allowed_extensions = {".png", ".jpg", ".jpeg", ".dcm"}
    file_ext = pathlib.Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file format: {file_ext}. Allowed: {', '.join(allowed_extensions)}")

    # Create temp directory
    temp_dir = pathlib.Path("temp_uploads")
    temp_dir.mkdir(exist_ok=True)
    file_path = temp_dir / f"{uuid.uuid4()}_{file.filename}"

    try:
        # Read file content
        content = await file.read()

        # Compute SHA-256 hash
        file_hash = hashlib.sha256(content).hexdigest()

        # Save uploaded file
        with open(file_path, "wb") as buffer:
            buffer.write(content)

        # DICOM de-identification if needed
        file_ext = pathlib.Path(file.filename).suffix.lower()
        if file_ext == ".dcm":
            try:
                deid_result = app.state.dicom_deidentifier.deidentify(str(file_path))
                if not deid_result.success:
                    raise HTTPException(status_code=400, detail=f"DICOM de-identification failed: {deid_result.error_reason}")
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"DICOM processing failed: {str(e)}")

        # Validate image
        validation = app.state.validator.validate(str(file_path))
        if not validation["is_valid"]:
            raise HTTPException(status_code=400, detail=f"Image validation failed: {validation.get('error_reason', 'unknown')}")

        # Zero-shot modality verification
        modality_verified = True
        modality_verification_result = None
        try:
            from PIL import Image
            img = Image.open(file_path).convert("RGB")
            verification_result = app.state.modality_verifier.verify(img)
            modality_verification_result = verification_result
            if verification_result["predicted_modality"] != modality:
                if not verification_result["is_consistent"]:
                    modality_verified = False
                else:
                    # Modality mismatch but consistent - warning only
                    pass
        except Exception as e:
            # Modality verification is non-fatal
            pass

        if not modality_verified:
            raise HTTPException(status_code=400, detail=f"Modality mismatch: image classified as {modality_verification_result.get('predicted_modality', 'unknown')} but requested {modality}")

        # Create inference pipeline with settings
        config = InferenceConfig(
            modality=modality,
            mc_samples=mc_samples,
            enable_gradcam=True,
            gradcam_plus=False,
            generate_gradcam=True,
            seed=42
        )
        pipeline = InferencePipeline(config)

        # Run inference
        report = pipeline.run(
            file_path,
            modality=modality,
            target_classes=None,
            generate_gradcam=True
        )

        # Extract Grad-CAM base64 if available
        gradcam_base64 = None
        if report.gradcam_overlays and len(report.gradcam_overlays) > 0:
            # Get the first (primary) Grad-CAM overlay
            gradcam_base64 = report.gradcam_overlays[0]

        # Build response
        report_dict = report.to_dict()

        # Extract top predictions from report
        top_predictions = report_dict.get("top_predictions", [])

        # Extract uncertainty info
        uncertainty = {
            "epistemic": report_dict.get("epistemic_uncertainty"),
            "aleatoric": report_dict.get("aleatoric_uncertainty"),
            "confidence_score": report_dict.get("confidence_score"),
            "predictive_entropy": report_dict.get("predictive_entropy")
        } if report_dict.get("mc_dropout_enabled") else None

        # OOD status
        ood_status = {
            "is_ood": report_dict.get("ood_detected", False),
            "score": report_dict.get("ood_score", 0.0),
            "threshold": report_dict.get("ood_threshold", 0.0),
            "method": report_dict.get("ood_method", "none"),
            "confidence": report_dict.get("ood_confidence", 0.0)
        }

        response = {
            "status": "success",
            "modality": modality,
            "file_hash": file_hash,
            "file_hash_sha256": file_hash,
            "predictions": report_dict.get("predictions", {}),
            "top_predictions": top_predictions,
            "uncertainty": uncertainty,
            "ood_status": ood_status,
            "faithfulness": None,  # Can be added when faithfulness evaluator is integrated
            "gradcam_base64": gradcam_base64,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }

        return response

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
    finally:
        # Cleanup temp file
        if file_path.exists():
            file_path.unlink()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)