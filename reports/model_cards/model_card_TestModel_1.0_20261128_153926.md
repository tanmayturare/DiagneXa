# Model Card: TestModel v1.0

*Generated: 2026-11-28T15:39:25.997131Z*
*Version: 1.0*

## Model Details
- **Model Name**: TestModel
- **Version**: 1.0
- **Modality**: chest
- **Architecture**: DenseNet-121
- **Framework**: PyTorch 2.15.0+cpu
- **Date Created**: 2026-11-28T15:39:25.997131Z
- **Author**: 
- **Organization**: 
- **Contact**: 
- **License**: MIT

## Intended Use
**Clinical Purpose**: 
**Intended Users**: 
**Target Population**: 
**Clinical Settings**: 
**Out of Scope**: 
**Warnings**: 

## Dataset
## Training
- **Loss Function**: CrossEntropyLoss
- **Optimizer**: AdamW
- **Learning Rate**: 0.0001
- **Weight Decay**: 1e-05
- **Batch Size**: 32
- **Epochs**: 50
- **Scheduler**: cosine
- **Early Stopping**: {"patience": 10, "mode": "max"}
- **Mixed Precision**: True
- **Gradient Clip**: 1.0
- **Seed**: 42
- **Hardware**: NVIDIA GPU
- **Training Time**: 0.0 hours

## Evaluation

### Overall Metrics
- **per_class**: {'class_0': {'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'auroc': 1.0, 'support': 1}, 'class_1': {'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'auroc': 1.0, 'support': 1}}
- **macro_f1**: 1.0000
- **macro_precision**: 1.0000
- **macro_recall**: 1.0000
- **weighted_f1**: 1.0000
- **balanced_accuracy**: 1.0000
- **accuracy**: 1.0000
- **cohen_kappa**: 1.0000
- **matthews_corrcoef**: 1.0000
- **confusion_matrix**: [[1, 0], [0, 1]]
- **macro_auroc**: None
- **weighted_auroc**: None
## Limitations
## Ethical Considerations

---
*Model Card generated on 2026-11-28T15:39:26.022266Z*
*Model Card Version: 1.0*