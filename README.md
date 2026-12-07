# Diagnexa 2.0

**Modular Medical Imaging Research Platform** — MSc-level reproducible pipelines for 7 clinical domains: Chest X-Ray, Skin Lesion, Retinal Disease, Brain MRI, Musculoskeletal Bone X-Ray, Breast Ultrasound, and Histopathology.

---

## Vision

Diagnexa 2.0 bridges academic ML research and clinical deployment requirements through:

- **Domain Modularity**: Unified framework, domain-specific configurations
- **Reproducibility First**: Configuration-driven, versioned, tracked experiments
- **Clinical Rigor**: Explainability, calibration, fairness as first-class concerns
- **Extensibility**: Clean interfaces for new domains, models, methods
- **Clinical Safety**: DICOM PHI scrubber, BiomedCLIP modality gatekeeper, Grad-CAM faithfulness auditing, subgroup fairness monitoring

---

## Clinical Safety Features

| Feature | Description | Implementation |
|---------|-------------|----------------|
| **DICOM PHI Scrubber** | Automatic de-identification of DICOM metadata before processing | `src/data/validation/dicom_scrubber.py` - Removes 18 PHI tag categories while preserving clinical tags |
| **BiomedCLIP Modality Gatekeeper** | Zero-shot modality verification before routing to specialist models | `src/routing/modality_verifier.py` - Blocks mismatched modality inputs using BiomedCLIP |
| **Grad-CAM Faithfulness Auditing** | Deletion/Insertion AUC metrics to validate explanation quality | `src/explainability/faithfulness.py` - Quantifies heatmap localization accuracy |
| **Subgroup Fairness Auditing** | Per-subgroup metric slicing with disparity flagging | `src/evaluation/fairness.py` - Detects demographic/clinical subgroup disparities |
| **OOD Detection** | Multiple methods (max-prob, entropy, energy, Mahalanobis) | `src/inference/ood_detector.py` - Rejects out-of-distribution inputs |
| **MC Dropout Uncertainty** | Epistemic/aleatoric decomposition for calibrated confidence | Base model `predict_with_uncertainty()` with entropy calibration |

---

## Architecture

```
diagnexa/
├── configs/                 # YAML configs (base + domain-specific)
│   ├── base.yaml           # Global defaults
│   ├── chest.yaml          # Chest X-Ray (NIH/CheXpert)
│   ├── skin.yaml           # Skin Lesion (ISIC/HAM10000)
│   ├── retina.yaml         # Retinal DR (APTOS/EyePACS)
│   ├── brain.yaml          # Brain MRI (Brain tumor classification)
│   ├── bone.yaml           # Bone X-Ray (MURA extremity)
│   ├── ultrasound.yaml     # Breast Ultrasound (BUSI/BUS-UCLM)
│   └── pathology.yaml      # Histopathology (CAMELYON/TCGA)
├── data/
│   ├── raw/                # Original datasets (not tracked)
│   ├── processed/          # Preprocessed arrays
│   └── splits/             # Train/val/test CSV splits
├── models/
│   ├── chest/              # Checkpoints & exports
│   ├── skin/
│   ├── retina/
│   ├── brain/
│   ├── bone/
│   ├── ultrasound/
│   └── pathology/
├── src/
│   ├── data/
│   │   ├── loaders/        # Dataset classes, DataLoaders
│   │   ├── preprocessing/  # Domain-specific transforms
│   │   └── validation/     # Split integrity, leakage checks
│   ├── models/
│   │   ├── architectures.py   # Backbone definitions
│   │   ├── heads.py           # Task-specific heads
│   │   └── registry.py        # Model factory
│   ├── training/
│   │   ├── trainer.py         # Training loop
│   │   ├── losses.py          # Domain losses
│   │   ├── callbacks.py       # Early stopping, checkpointing
│   │   └── schedulers.py      # LR schedules
│   ├── evaluation/
│   │   ├── metrics.py         # AUROC, Kappa, calibration
│   │   ├── inference.py       # Batch prediction
│   │   └── statistical.py     # Bootstrap CI, significance
│   ├── explainability/
│   │   ├── gradcam.py         # Grad-CAM / Grad-CAM++
│   │   ├── attribution.py     # Integrated gradients, SHAP
│   │   └── visualization.py   # Overlay, reporting
│   ├── inference/
│   │   ├── pipeline.py        # End-to-end inference
│   │   ├── ensemble.py        # Model ensembling
│   │   └── tta.py             # Test-time augmentation
│   ├── routing/               # Multi-domain request routing
│   ├── api/                   # FastAPI endpoints
│   └── utils/
│       ├── config.py          # Config loading/merging
│       ├── logging.py         # Structured logging
│       ├── reproducibility.py # Seed, env capture
│       └── io.py              # Checkpoint, artifact I/O
├── app/                       # Streamlit UI (future)
│   ├── pages/
│   └── components/
├── experiments/               # Experiment configs & scripts
├── results/                   # Evaluation outputs
├── reports/                   # Generated reports
├── tests/                     # Unit & integration tests
├── research/                  # Academic documentation
│   ├── DATASET_AUDIT.md
│   ├── RESEARCH_PROBLEM_STATEMENT.md
│   └── MODEL_SELECTION_JUSTIFICATION.md
└── progress/                  # Training logs, checkpoints
```

---

## Quick Start

### Prerequisites
- Python 3.12+
- CUDA 12.1+ (for GPU training)
- 16GB+ RAM recommended

### Installation
```bash
# Clone & enter
git clone <repo-url> diagnexa
cd diagnexa

# Create environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Verify CUDA
python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"
```

### Data Preparation
```bash
# Download datasets to data/raw/{chest,skin,retina,brain,bone,ultrasound,pathology}/
# Expected structure:
data/raw/
├── chest/
│   ├── images/          # PNG/JPG files
│   └── Data_Entry_2017.csv  # or CheXpert CSVs
├── skin/
│   ├── images/
│   └── ISIC_2019_Training_GroundTruth.csv
├── retina/
│   ├── images/
│   └── train.csv
├── brain/
│   ├── images/
│   └── metadata.csv
├── bone/
│   ├── images/
│   └── metadata.csv
├── ultrasound/
│   ├── images/
│   └── metadata.csv
└── pathology/
    ├── patches/
    └── metadata.csv
```

### Generate Splits
```bash
# Run split generation (patient-level, stratified)
python -m src.data.validation.create_splits --config configs/chest.yaml
python -m src.data.validation.create_splits --config configs/skin.yaml
python -m src.data.validation.create_splits --config configs/retina.yaml
python -m src.data.validation.create_splits --config configs/brain.yaml
python -m src.data.validation.create_splits --config configs/bone.yaml
python -m src.data.validation.create_splits --config configs/ultrasound.yaml
python -m src.data.validation.create_splits --config configs/pathology.yaml
```

### Train Baseline
```bash
# Chest X-Ray
python -m src.training.trainer --config configs/chest.yaml

# Skin Lesion
python -m src.training.trainer --config configs/skin.yaml

# Retinal DR
python -m src.training.trainer --config configs/retina.yaml

# Brain MRI
python -m src.training.trainer --config configs/brain.yaml

# Bone X-Ray
python -m src.training.trainer --config configs/bone.yaml

# Breast Ultrasound
python -m src.training.trainer --config configs/ultrasound.yaml

# Histopathology
python -m src.training.trainer --config configs/pathology.yaml
```

### Evaluate
```bash
# Full evaluation with metrics & explainability
python -m src.evaluation.inference --config configs/chest.yaml --checkpoint models/chest/best.pt
```

### Track Experiments (MLflow)
```bash
mlflow ui --backend-store-uri file:./mlruns
# Open http://localhost:5000
```

---

## Configuration System

Configs use YAML with inheritance:
```yaml
# configs/chest.yaml
inherits: "base.yaml"  # Merges recursively

dataset:
  name: "chest"
  # ... domain-specific overrides
```

Load in code:
```python
from src.utils.config import load_config
cfg = load_config("configs/chest.yaml")  # Returns merged dict
```

---

## Domain Specifications

| Domain | Dataset | Task | Classes | Metric | Input Size |
|--------|---------|------|---------|--------|------------|
| **Chest** | NIH ChestX-ray14 / CheXpert | Multi-label | 14 | AUROC (per-class) | 224×224×1 |
| **Skin** | ISIC 2019 / HAM10000 | Multi-class | 7 | Balanced Acc / Kappa | 224×224×3 |
| **Retina** | APTOS 2019 / EyePACS | Ordinal (5-level) | 5 | Quadratic Kappa | 512×512×3 |
| **Brain** | BraTS / Tumor segmentation | Multi-class | 3 | Balanced Acc / Dice | 224×224×3 |
| **Bone** | MURA extremity | Multi-class | 2 | AUROC / F1 | 224×224×3 |
| **Ultrasound** | BUSI / BUS-UCLM | Multi-class | 3 | AUROC / Sensitivity | 224×224×3 |
| **Pathology** | CAMELYON / TCGA | Multi-class | 2+ | AUROC / F1 | 224×224×3 |

---

## Research Documentation

- `research/DATASET_AUDIT.md` — Provenance, statistics, biases, checklists
- `research/RESEARCH_PROBLEM_STATEMENT.md` — Problems, hypotheses, success criteria
- `research/MODEL_SELECTION_JUSTIFICATION.md` — Architecture choices with literature evidence

---

## Testing

```bash
# Unit tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=html
```

---

## Reproducibility

- All seeds fixed in `base.yaml` (`random_seed: 42`)
- Environment captured via `src/utils/reproducibility.py`
- MLflow logs: params, metrics, artifacts, model checkpoints
- Config hashes tracked with checkpoints

---

## Roadmap (v2.x)

- [ ] Self-supervised pre-training (MedCLR, MoCo v3)
- [ ] Domain adaptation (DANN, CORAL)
- [ ] Ordinal regression heads (CORAL, OLR)
- [ ] Active learning loop
- [ ] Federated learning simulation
- [ ] Streamlit clinical demo UI
- [ ] ONNX export & optimization

---

## Citation

If you use Diagnexa in your research:
```bibtex
@software{diagnexa2026,
  title = {Diagnexa 2.0: Modular Medical Imaging Research Platform},
  author = {[Your Name]},
  year = {2026},
  url = {https://github.com/yourusername/diagnexa}
}
```

---

## License

MIT License — see `LICENSE` for details.

**Disclaimer**: This is research software. Not for clinical use without validation and regulatory approval.

---

## Contact

- **Author**: [Your Name]
- **Institution**: [University]
- **Email**: [your.email@university.edu]
- **Supervisor**: [Supervisor Name]