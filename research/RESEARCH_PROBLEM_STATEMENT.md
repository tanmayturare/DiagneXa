# Research Problem Statement

## Project Vision
**Diagnexa 2.0** is a modular, reproducible medical imaging research platform designed to bridge the gap between academic ML research and clinical deployment. It addresses the critical need for standardized, transparent, and extensible pipelines across diverse medical imaging domains.

---

## Core Research Problems

### 1. Domain Generalization in Medical Imaging
**Problem**: Models trained on one institution's data fail to generalize to others due to:
- Domain shift (scanner/vendor differences, acquisition protocols)
- Population shift (demographics, disease prevalence)
- Label shift (different annotation guidelines, label noise)

**Research Questions**:
- How can we design architectures and training strategies that generalize across institutions without target-domain labels?
- What is the minimal set of domain-invariant features for each pathology?
- Can meta-learning or domain-adversarial methods close the generalization gap?

### 2. Multi-Label vs. Multi-Class vs. Ordinal Classification
**Problem**: Different medical domains require fundamentally different label structures:
- **Chest X-Ray**: Multi-label (co-occurring pathologies)
- **Skin Lesion**: Multi-class (mutually exclusive diagnoses)
- **Retinal DR**: Ordinal (progressive severity grades)

**Research Questions**:
- How to unify loss functions and evaluation across label structures?
- Can ordinal-aware losses (e.g., CORAL, ordinal regression) improve retinal grading?
- How does label correlation modeling affect chest X-ray multi-label performance?

### 3. Explainability as a First-Class Requirement
**Problem**: Clinical adoption requires trustworthy explanations, not just accuracy.
- Regulatory (FDA/EMA) requirements for AI/ML-based SaMD
- Clinician trust depends on faithful, localized explanations
- Current XAI methods (Grad-CAM, SHAP) have known failure modes

**Research Questions**:
- Which XAI methods provide clinically faithful explanations for each domain?
- Can we quantify explanation quality beyond visual inspection?
- How to integrate explanation quality into model selection criteria?

### 4. Data Efficiency & Label Scarcity
**Problem**: High-quality medical annotations are expensive and scarce.
- Few-shot learning for rare pathologies
- Semi-supervised learning with abundant unlabeled data
- Active learning strategies for annotation budget optimization

**Research Questions**:
- What is the optimal pre-training strategy (ImageNet vs. medical self-supervised)?
- Can contrastive learning on unlabeled medical data reduce labeled data needs?
- How to design annotation-efficient active learning loops?

### 5. Calibration & Uncertainty Quantification
**Problem**: Model confidence ≠ clinical reliability.
- Overconfident predictions on out-of-distribution inputs
- Miscalibration affects clinical decision thresholds
- Need for reliable uncertainty estimates (epistemic + aleatoric)

**Research Questions**:
- Which calibration methods (temperature scaling, ensembles, Bayesian) work best per domain?
- Can we detect OOD inputs reliably in clinical deployment?
- How to communicate uncertainty to clinicians effectively?

### 6. Fairness & Bias Mitigation
**Problem**: Models encode societal and technical biases.
- Demographic disparities in performance (race, sex, age)
- Confounding by acquisition device/site
- Historical bias in training labels

**Research Questions**:
- How to measure and mitigate performance disparities across subgroups?
- Can causal disentanglement separate pathological signal from spurious correlations?
- What fairness metrics are clinically meaningful?

---

## Hypotheses to Test

| # | Hypothesis | Domain | Evaluation |
|---|------------|--------|------------|
| H1 | Domain-adversarial training improves cross-institution generalization | All | OOD test sets |
| H2 | Ordinal-aware losses outperform standard CE for DR grading | Retina | Quadratic Kappa |
| H3 | Multi-label chest models benefit from label correlation modeling | Chest | Per-class AUROC |
| H4 | Self-supervised pre-training on medical data beats ImageNet | All | Few-shot performance |
| H5 | Ensembles provide better calibration than single models + temp scaling | All | ECE, Brier Score |
| H6 | Grad-CAM++ provides more faithful localization than Grad-CAM | All | Pointing game, IoU |

---

## Success Criteria (MSc Thesis Standards)

### Technical Rigor
- [ ] Reproducible experiments (fixed seeds, versioned configs, logged environments)
- [ ] Statistical significance testing (bootstrap CI, paired tests)
- [ ] Ablation studies for each proposed component
- [ ] Comparison against 3+ baselines per domain

### Clinical Relevance
- [ ] Evaluation on external test sets (different institution)
- [ ] Clinician reader study for explainability (if feasible)
- [ ] Calibration curves at clinically relevant thresholds
- [ ] Fairness analysis across demographic subgroups

### Software Engineering
- [ ] Modular, tested codebase (unit + integration tests)
- [ ] Configuration-driven experiments (no hardcoded paths)
- [ ] Experiment tracking (MLflow) with full reproducibility
- [ ] Documentation for each module

### Academic Output
- [ ] Conference paper submission (MICCAI, MIDL, CVPR Med, AMIA)
- [ ] Open-source release with documentation
- [ ] Pre-trained model checkpoints
- [ ] Reproduction package for reviewers

---

## Scope Boundaries

### In Scope
- Three-domain platform (Chest, Skin, Retina)
- Classification tasks (detection/segmentation future work)
- Supervised + self-supervised learning
- Post-hoc explainability (Grad-CAM family)
- Experiment tracking & reproducibility

### Out of Scope (v2.0)
- 3D volumes (CT/MRI) - 2D slices only
- Segmentation/detection heads
- Federated learning infrastructure
- Real-time clinical deployment
- Regulatory submission packages

---

## Timeline (Indicative)

| Phase | Duration | Deliverables |
|-------|----------|--------------|
| **Setup & Audit** | 2 weeks | Repo, configs, dataset audit, baseline training |
| **Domain Baselines** | 4 weeks | Strong baselines per domain, logged in MLflow |
| **Core Research** | 8 weeks | Novel method implementation, ablations, analysis |
| **Evaluation & Rigor** | 4 weeks | External validation, statistical testing, fairness |
| **Documentation** | 2 weeks | Thesis/paper draft, code cleanup, release prep |

---

## Ethical Considerations

- All datasets used are publicly available for research
- No PHI in repository; data stored locally, not committed
- Fairness analysis includes protected attributes where available
- Explainability methods validated, not just visualized
- Limitations and failure modes documented transparently

---

*Document Version: 1.0*
*Last Updated: 2026-11-25*
*Author: [Researcher Name]*
*Institution: [University Name]*
*Supervisor: [Supervisor Name]*