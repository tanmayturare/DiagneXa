# Model Selection Justification

## Overview
This document provides evidence-based justification for architecture choices per domain, grounded in literature review and empirical baselines.

---

## Chest X-Ray: DenseNet-121

### Selection Rationale
| Criterion | Assessment |
|-----------|------------|
| **Literature Precedent** | CheXNet (Rajpurkar et al., 2017) established DenseNet-121 as SOTA for ChestX-ray14; subsequent works (CheXpert, MIMIC-CXR) consistently use DenseNet variants |
| **Multi-Label Suitability** | Dense connectivity facilitates gradient flow for multi-label BCE loss; feature reuse across pathology detectors |
| **Parameter Efficiency** | 7.98M params vs ResNet-50 25.5M; critical for limited medical data |
| **Feature Pyramid** | Natural multi-scale feature extraction via dense blocks benefits varied pathology sizes (nodules vs effusions) |
| **Clinical Adoption** | FDA-cleared devices (e.g., Qure.ai, Lunit) use DenseNet backbones |

### Alternatives Considered
| Architecture | Pros | Cons | Decision |
|--------------|------|------|----------|
| ResNet-50 | Well-studied, strong baseline | Fewer feature reuse pathways; worse multi-label gradient flow | Rejected |
| EfficientNet-B0 | Parameter efficient | Compound scaling not optimized for medical grayscale; stem expects RGB | Rejected |
| ViT-B/16 | Global attention | Requires massive pre-training; poor few-shot; positional bias on fixed-size CXR | Deferred (future) |
| ConvNeXt-Tiny | Modern CNN design | Less medical imaging validation; similar param count to DenseNet | Backup |

### Configuration
- **Input**: 224×224×1 (grayscale, CLAHE-enhanced)
- **Stem**: Modified first conv (1 input channel)
- **Head**: Global avg pool → Dropout(0.3) → Linear(1024, 14)
- **Pre-training**: ImageNet-1K (grayscale-adapted stem) → Medical self-supervised (future)

### Expected Performance (Literature)
| Dataset | AUROC (Mean) | Reference |
|---------|-------------|-----------|
| ChestX-ray14 | 0.84–0.86 | CheXNet, Wang et al. 2017 |
| CheXpert (5-label) | 0.90–0.93 | Irvin et al. 2019 |
| MIMIC-CXR | 0.85–0.88 | Johnson et al. 2019 |

---

## Skin Lesion: EfficientNet-B3

### Selection Rationale
| Criterion | Assessment |
|-----------|------------|
| **ISIC Challenge History** | Top-3 solutions (2018-2020) consistently used EfficientNet-B3 to B7 |
| **Resolution Handling** | Compound scaling (depth/width/resolution) matches dermoscopy variability (600×450 native) |
| **RGB Optimization** | Designed for 3-channel natural images; transfers well to dermoscopy |
| **Parameter Efficiency** | 12M params (B3) vs 25M (ResNet-50) with better accuracy |
| **Augmentation Robustness** | MBConv blocks with SE handle aggressive augmentation (rotation, color jitter) |

### Alternatives Considered
| Architecture | Pros | Cons | Decision |
|--------------|------|------|----------|
| ResNet-50/101 | Strong baseline, well-understood | Heavier; no compound scaling for resolution | Rejected |
| DenseNet-169 | Feature reuse | Slower inference; memory intensive at high res | Rejected |
| ViT-B/16 / DeiT | Global context for lesion borders | Needs 224²+ resolution; data-hungry; no ISIC wins | Deferred |
| ConvNeXt-Base | Modern design, strong ImageNet | Limited ISIC validation; similar params to EffNet-B3 | Backup |
| NFNet-F0 | No batch norm, strong transfer | No medical imaging track record | Rejected |

### Configuration
- **Input**: 224×224×3 (RGB, hair-removed)
- **Stem**: Standard EfficientNet stem (3→32 channels)
- **Head**: Global avg pool → Dropout(0.4) → Linear(1536, 7)
- **Pre-training**: ImageNet-21k → ImageNet-1K → ISIC fine-tune
- **Compound Scaling**: B3 chosen for balance (B0 too small, B4+ diminishing returns)

### Expected Performance (Literature)
| Dataset | Balanced Acc | AUROC (Mean) | Reference |
|---------|-------------|-------------|-----------|
| ISIC 2019 | 0.85–0.89 | 0.94–0.96 | Top-3 ISIC 2019 |
| HAM10000 | 0.82–0.86 | 0.92–0.95 | Tschandl et al. 2018 |

---

## Retinal DR: ResNet-50

### Selection Rationale
| Criterion | Assessment |
|-----------|------------|
| **APTOS/EyePACS Literature** | ResNet-50 is the most replicated backbone for DR grading (Kaggle winners, IDRiD, Messidor) |
| **Ordinal Regression Compatibility** | Feature hierarchy (layer1→layer4) maps naturally to severity progression |
| **High-Resolution Handling** | 512×512 input; ResNet stride-32 downsampling → 16×16 feature map preserves spatial detail |
| **Ben Graham Preprocessing** | Original 2015 Kaggle winner used ResNet-50 with Ben Graham preprocessing |
| **Ensemble Friendly** | Consistent architecture enables snapshot ensembles, test-time augmentation |

### Alternatives Considered
| Architecture | Pros | Cons | Decision |
|--------------|------|------|----------|
| EfficientNet-B3/B4 | Compound scaling for 512×512 | Less DR literature; SE blocks add compute | Rejected |
| DenseNet-121 | Feature reuse | Memory at 512×512; no DR SOTA | Rejected |
| ViT-B/16 (512) | Global retinal context | Quadratic attention cost at 512²; needs massive data | Deferred |
| ResNeXt-50 | Cardinality helps | Marginal gain over ResNet-50; more complex | Backup |
| ECA-Net / SKNet | Attention modules | Limited DR validation; complexity | Rejected |

### Configuration
- **Input**: 512×512×3 (RGB, Ben Graham preprocessed, black-border cropped)
- **Stem**: Standard ResNet stem (7×7 conv, stride 2)
- **Head**: Global avg pool → Dropout(0.5) → Linear(2048, 5)
- **Pre-training**: ImageNet-1K → Retinal self-supervised (future)
- **Ordinal Head (Future)**: CORAL layer or ordinal regression head

### Expected Performance (Literature)
| Dataset | Quadratic Kappa | Reference |
|---------|----------------|-----------|
| APTOS 2019 | 0.88–0.92 | Top-10 Kaggle solutions |
| EyePACS | 0.83–0.87 | Pratt et al. 2016; Kaggle |
| Messidor-2 | 0.85–0.89 | Gargeya & Leng 2017 |

---

## Cross-Domain Unified Design Decisions

### Common Pattern: Backbone + Task Head
```
Backbone (frozen/unfrozen) → Global Pool → Dropout → Task Head
```
- Enables transfer learning, feature extraction, Grad-CAM on backbone
- Domain-specific heads allow different output structures (multi-label vs multi-class vs ordinal)

### Pre-Training Strategy (Priority Order)
1. **ImageNet-1K** (all domains) - Strong generic features
2. **ImageNet-21K → 1K** (Skin/Retina) - Better for RGB domains
3. **Medical Self-Supervised** (Future) - MoCo/SimCLR on domain unlabeled data
4. **Domain-Specific Supervised** (Chest: CheXpert; Skin: ISIC; Retina: EyePACS)

### Model Selection Criteria (Weighted)
| Criterion | Weight | Chest | Skin | Retina |
|-----------|--------|-------|------|--------|
| Literature SOTA | 0.30 | DenseNet | EffNet | ResNet |
| Parameter Efficiency | 0.20 | DenseNet | EffNet | ResNet |
| Resolution Fit | 0.15 | DenseNet | EffNet | ResNet |
| Channel Compatibility | 0.15 | DenseNet* | EffNet | ResNet |
| Ordinal/Multi-label Fit | 0.10 | DenseNet | EffNet | ResNet |
| Inference Speed | 0.10 | DenseNet | EffNet | ResNet |

*DenseNet modified for 1-channel input

---

## Ablation Plan (To Validate Choices)

| Experiment | Chest | Skin | Retina |
|------------|-------|------|--------|
| Baseline (chosen arch) | DenseNet-121 | EffNet-B3 | ResNet-50 |
| Swap to ResNet-50 | ✓ | ✓ | — |
| Swap to EffNet-B3 | ✓ | — | ✓ |
| Swap to ViT-B/16 | ✓ | ✓ | ✓ |
| Vary pre-training | ✓ | ✓ | ✓ |
| Freeze vs unfreeze backbone | ✓ | ✓ | ✓ |
| Head architecture (MLP vs linear) | ✓ | ✓ | ✓ |

---

## Version Control
- Model configs versioned in `configs/*.yaml`
- Checkpoints saved with config hash: `models/{domain}/{arch}_{config_hash}.pt`
- Architecture definitions in `src/models/architectures.py`

---

*Document Version: 1.0*
*Last Updated: 2026-11-25*
*Author: [Researcher Name]*