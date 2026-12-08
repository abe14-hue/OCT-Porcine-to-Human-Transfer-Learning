# OCT ResNet18 Transfer Learning

Core research implementation of the revised patient-grouped protocol for OCT-based peritoneum classification.

- ImageNet-to-human full fine-tuning and ImageNet-to-porcine-to-human staged partial fine-tuning.
- Patient-grouped five-fold cross-validation, nested class-stratified sampling, and held-out evaluation with fixed thresholds.

## Code

- `model.py`: ResNet18 and fine-tuning configurations.
- `preprocessing.py`: OCT preprocessing and training augmentation.
- `training_core.py`: training, patient-grouped validation, threshold selection, and evaluation.

Install compatible PyTorch/torchvision builds and the packages in `requirements.txt`. The routines require locally supplied, authorized image manifests (`path`, `label`, and `patient_id` for human images). Labels: 0 = extraperitoneal; 1 = peritoneum.

No datasets, patient mappings, predictions, or trained weights are distributed. This is a compact implementation of the revised methods; full clinical retraining and verification against manuscript results are pending. For research use only.
