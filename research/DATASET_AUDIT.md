# Dataset Audit Report

## Overview
This document tracks dataset provenance, statistics, biases, and preprocessing decisions for each domain.

---

## Chest X-Ray: NIH ChestX-ray14 / CheXpert

### NIH ChestX-ray14
| Attribute | Value |
|-----------|-------|
| **Source** | NIH Clinical Center |
| **Total Images** | 112,120 |
| **Unique Patients** | 30,805 |
| **Image Format** | PNG (1024x1024) |
| **Modality** | Frontal (AP/PA) Chest X-Ray |
| **Labels** | 14 thoracic pathologies (multi-label) |
| **Label Source** | NLP-extracted from radiology reports |
| **Split (Official)** | Train: 70%, Val: 10%, Test: 20% |
| **Class Imbalance** | Severe (Hernia: 0.2%, Infiltration: 17.5%) |
| **Known Biases** | Label noise from NLP; patient overlap across splits |
| **License** | CC0 (Public Domain) |

### CheXpert
| Attribute | Value |
|-----------|-------|
| **Source** | Stanford ML Group |
| **Total Images** | 224,316 (train), 234 (validation) |
| **Unique Patients** | 65,240 |
| **Image Format** | JPEG (variable resolution) |
| **Modality** | Frontal/Lateral Chest X-Ray |
| **Labels** | 14 pathologies (5 core + 9 additional) |
| **Label Source** | Rule-based labeler on radiology reports |
| **Label Uncertainty** | Present (-1 = uncertain, 1 = positive, 0 = negative) |
| **Split** | No official test set (competition) |
| **Class Imbalance** | Moderate |
| **Known Biases** | Label uncertainty; dataset shift between train/val |
| **License** | Research-only (Stanford) |

### Audit Checklist - Chest
- [ ] Verify patient-level split (no leakage)
- [ ] Quantify label noise via clinician review sample
- [ ] Document class distribution per split
- [ ] Assess demographic representation (age, sex, ethnicity)
- [ ] Evaluate image quality distribution
- [ ] Check for duplicate/near-duplicate images

---

## Skin Lesion: ISIC 2019 / HAM10000

### ISIC 2019
| Attribute | Value |
|-----------|-------|
| **Source** | International Skin Imaging Collaboration |
| **Total Images** | 25,331 (train), 1,512 (val), 3,567 (test) |
| **Unique Patients** | ~19,000 |
| **Image Format** | JPEG (variable, ~600x450) |
| **Modality** | Dermoscopy |
| **Labels** | 8 classes (7 disease + 1 unknown) |
| **Label Source** | Histopathology + expert consensus |
| **Class Imbalance** | Severe (Melanoma: 4.5%, NV: 66.8%) |
| **Known Biases** | Center/device variation; demographic skew |
| **License** | CC BY-NC 4.0 |

### HAM10000
| Attribute | Value |
|-----------|-------|
| **Source** | Medical University of Vienna / Quest Diagnostics |
| **Total Images** | 10,015 |
| **Unique Patients** | ~7,000 |
| **Image Format** | JPEG (600x450) |
| **Modality** | Dermoscopy |
| **Labels** | 7 classes |
| **Label Source** | Histopathology (67%) + follow-up/expert (33%) |
| **Class Imbalance** | Severe (MEL: 1.1%, NV: 67.1%) |
| **Known Biases** | Two-source acquisition; patient overlap |
| **License** | CC BY-NC 4.0 |

### Audit Checklist - Skin
- [ ] Verify patient-level split (no leakage across lesions from same patient)
- [ ] Quantify center/device distribution per class
- [ ] Document demographic metadata availability
- [ ] Assess image quality (blur, lighting, artifacts)
- [ ] Check for hair/artifact prevalence per class
- [ ] Evaluate class distribution per split

---

## Retinal Imaging: APTOS 2019 / EyePACS

### APTOS 2019
| Attribute | Value |
|-----------|-------|
| **Source** | Asia Pacific Tele-Ophthalmology Society / Kaggle |
| **Total Images** | 3,662 (train), 1,068 (test) |
| **Unique Patients** | ~3,662 |
| **Image Format** | PNG (variable, ~2000x2000) |
| **Modality** | Fundus Photography |
| **Labels** | 5-level DR severity (0-4) |
| **Label Source** | Clinician grading (consensus) |
| **Class Imbalance** | Severe (Class 0: 49%, Class 4: 3.5%) |
| **Known Biases** | Single ethnic population (Indian); camera variation |
| **License** | Competition (Kaggle) |

### EyePACS
| Attribute | Value |
|-----------|-------|
| **Source** | EyePACS LLC / Kaggle |
| **Total Images** | 35,126 (train), 53,576 (test) |
| **Unique Patients** | Unknown |
| **Image Format** | JPEG (variable) |
| **Modality** | Fundus Photography |
| **Labels** | 5-level DR severity (0-4) |
| **Label Source** | Clinician grading |
| **Class Imbalance** | Severe (Class 0: ~75%, Class 4: <1%) |
| **Known Biases** | Multiple cameras; quality variation; US population |
| **License** | Research (Kaggle) |

### Audit Checklist - Retina
- [ ] Verify patient-level split
- [ ] Document camera/device distribution per class
- [ ] Assess image quality (focus, illumination, field of view)
- [ ] Check for preprocessing artifacts (black borders, compression)
- [ ] Evaluate demographic representation
- [ ] Quantify class distribution per split

---

## Cross-Domain Considerations

| Factor | Chest | Skin | Retina |
|--------|-------|------|--------|
| **Modality** | Radiography (X-Ray) | Dermoscopy | Fundus Photography |
| **Dimensionality** | 2D Grayscale | 2D RGB | 2D RGB |
| **Resolution** | ~1024x1024 | ~600x450 | ~2000x2000 |
| **Label Type** | Multi-label | Multi-class | Ordinal (5-level) |
| **Primary Metric** | AUROC (per class) | Balanced Acc / Kappa | Quadratic Kappa |
| **Preprocessing** | CLAHE, normalization | Hair removal, normalization | Crop border, Ben Graham |
| **Augmentation** | Conservative | Aggressive | Aggressive + Elastic |

---

## Version Control
- Dataset versions documented in `data/DATASET_VERSIONS.md`
- Preprocessing pipelines versioned in `src/data/preprocessing/`
- Split indices stored in `data/splits/`

---

*Last Updated: 2026-11-25*
*Audit Owner: [Researcher Name]*