import os
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pathlib
import uuid
import hashlib
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List, Tuple

from src.inference.pipeline import InferencePipeline, InferenceConfig
from src.routing.router import ModelRouter
from src.data.validation.image_validator import ImageValidator
from src.data.validation.dicom_scrubber import DicomDeidentifier
from src.routing.modality_verifier import ZeroShotModalityVerifier

app = FastAPI(
    title="Diagnexa 2.0 API",
    description="MSc-level multi-modal medical imaging classification and severity grading service.",
    version="2.0.0",
)


def _get_cors_origins() -> List[str]:
    raw_origins = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not raw_origins:
        return ["*"]
    return [origin.strip() for origin in raw_origins.split(",") if origin.strip()]


_cors_origins = _get_cors_origins()
_allow_wildcard = _cors_origins == ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=not _allow_wildcard,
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


def _get_or_create_pipeline(
    app_instance: FastAPI,
    modality: str,
    mc_samples: int,
    enable_gradcam: bool,
) -> InferencePipeline:
    cache: Dict[Tuple[str, int, bool], InferencePipeline] = app_instance.state.pipelines
    key = (modality, mc_samples, enable_gradcam)
    if key not in cache:
        config = InferenceConfig(
            modality=modality,
            mc_samples=mc_samples,
            enable_gradcam=enable_gradcam,
            gradcam_plus=False,
            generate_gradcam=enable_gradcam,
            seed=42,
        )
        cache[key] = InferencePipeline(config)
    return cache[key]


@app.on_event("startup")
async def startup_event():
    """Initialize global router, verifier, and pipeline cache on startup."""
    app.state.router = ModelRouter(verify_modality=True)
    app.state.validator = ImageValidator()
    app.state.dicom_deidentifier = DicomDeidentifier(log_audit=False)
    app.state.modality_verifier = ZeroShotModalityVerifier(fallback_mode="heuristic")
    app.state.pipelines = {}


@app.get("/health", response_model=HealthResponse)
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "active_modalities": ["chest", "skin", "retina", "brain", "bone", "ultrasound", "pathology"],
        "device": "cpu",
        "version": "2.0.0",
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
            {"name": "pathology", "display_name": "Histopathology", "description": "Histopathology tissue classification", "architecture": "DenseNet-121", "task_type": "multiclass", "classes": ["Normal", "Cancer"]},
        ]
    }


@app.post("/api/v1/validate")
async def validate_image(file: UploadFile = File(...)):
    """Validate an uploaded image file."""
    allowed_extensions = {".png", ".jpg", ".jpeg", ".dcm"}
    file_ext = pathlib.Path(file.filename).suffix.lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {file_ext}. Allowed: {allowed_extensions}",
        )

    return {"valid": True, "filename": file.filename, "extension": file_ext}


@app.post("/api/v1/predict/{modality}")
async def predict_image(
    modality: str,
    file: UploadFile = File(...),
    mc_samples: int = Form(default=10),
    enable_gradcam: bool = Form(default=True),
):
    """
    Run inference on uploaded medical image.

    Args:
        modality: Modality type (chest, skin, retina, brain, bone, ultrasound, pathology)
        file: Uploaded image file (PNG, JPEG, DICOM)
        mc_samples: Number of Monte Carlo dropout samples for uncertainty
        enable_gradcam: Whether to generate Grad-CAM heatmap
    """
    valid_modalities = ["chest", "skin", "retina", "brain", "bone", "ultrasound", "pathology"]
    if modality not in valid_modalities:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid modality type: {modality}. Must be one of: {', '.join(valid_modalities)}",
        )

    allowed_extensions = {".png", ".jpg", ".jpeg", ".dcm"}
    file_ext = pathlib.Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {file_ext}. Allowed: {', '.join(allowed_extensions)}",
        )

    temp_dir = pathlib.Path("temp_uploads")
    temp_dir.mkdir(exist_ok=True)
    file_path = temp_dir / f"{uuid.uuid4()}_{file.filename}"

    try:
        content = await file.read()
        file_hash = hashlib.sha256(content).hexdigest()

        with open(file_path, "wb") as buffer:
            buffer.write(content)

        if file_ext == ".dcm":
            try:
                deid_result = app.state.dicom_deidentifier.deidentify(str(file_path))
                if not deid_result.success:
                    raise HTTPException(
                        status_code=400,
                        detail=f"DICOM de-identification failed: {deid_result.error_reason}",
                    )
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"DICOM processing failed: {str(e)}")

        validation = app.state.validator.validate(str(file_path))
        if not validation["is_valid"]:
            raise HTTPException(
                status_code=400,
                detail=f"Image validation failed: {validation.get('error_reason', 'unknown')}",
            )

        modality_verified = True
        modality_verification_result = None
        try:
            from PIL import Image
            img = Image.open(file_path).convert("RGB")
            verification_result = app.state.modality_verifier.verify(img)
            modality_verification_result = verification_result
            if verification_result["predicted_modality"] != modality and not verification_result["is_consistent"]:
                modality_verified = False
        except Exception:
            pass

        if not modality_verified:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Modality mismatch: image classified as "
                    f"{modality_verification_result.get('predicted_modality', 'unknown')} "
                    f"but requested {modality}"
                ),
            )

        pipeline = _get_or_create_pipeline(app, modality, mc_samples, enable_gradcam)
        report = pipeline.run(
            file_path,
            modality=modality,
            target_classes=None,
            generate_gradcam=enable_gradcam,
        )

        gradcam_base64 = None
        if enable_gradcam and report.gradcam_overlays and len(report.gradcam_overlays) > 0:
            gradcam_base64 = report.gradcam_overlays[0]

        report_dict = report.to_dict()
        top_predictions = report_dict.get("top_predictions", [])

        uncertainty = {
            "epistemic": report_dict.get("epistemic_uncertainty"),
            "aleatoric": report_dict.get("aleatoric_uncertainty"),
            "confidence_score": report_dict.get("confidence_score"),
            "predictive_entropy": report_dict.get("predictive_entropy"),
        } if report_dict.get("mc_dropout_enabled") else None

        ood_status = {
            "is_ood": report_dict.get("ood_detected", False),
            "score": report_dict.get("ood_score", 0.0),
            "threshold": report_dict.get("ood_threshold", 0.0),
            "method": report_dict.get("ood_method", "none"),
            "confidence": report_dict.get("ood_confidence", 0.0),
        }

        return {
            "status": "success",
            "modality": modality,
            "file_hash": file_hash,
            "file_hash_sha256": file_hash,
            "predictions": report_dict.get("predictions", {}),
            "top_predictions": top_predictions,
            "uncertainty": uncertainty,
            "ood_status": ood_status,
            "faithfulness": None,
            "gradcam_base64": gradcam_base64,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
    finally:
        if file_path.exists():
            file_path.unlink()


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)