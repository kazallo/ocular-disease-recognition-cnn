# Ocular Disease Recognition with CNNs (ODIR)

Deep learning portfolio project (*Intelligent Systems for Smart Health, 2026*) for classifying retinal fundus photographs from the **ODIR (Ocular Disease Intelligent Recognition)** dataset using PyTorch.

## Dataset & Leakage Prevention

The dataset contains `6,392` color fundus images from left and right eyes across patients with multi-label ophthalmic annotations:

- **Target classes (7)**: Normal (`N`), Diabetes (`D`), Glaucoma (`G`), Cataract (`C`), Age-related Macular Degeneration (`A`), Hypertension (`H`), Pathological Myopia (`M`).
- **Excluded class**: Other diseases/abnormalities (`O`) is omitted because it groups heterogeneous conditions without a shared visual signature.
- **Patient-level split**: Because left and right eye images of the same patient share identical labels (`3,034 / 3,034` multi-image patients), the dataset is split via `GroupShuffleSplit` by Patient ID (`70.3%` train / `15.0%` validation / `14.7%` test) with **zero patient overlap** to prevent data leakage.

## Experiments & Test Set Results

All models were trained for 10 epochs in PyTorch (`SimpleCNN` with 5 Conv+Pool blocks at `320 × 320` RGB; transfer learning with `ResNet18` at `224 × 224` with ImageNet normalization):

| Experiment | Model / Setup | Task | Test Accuracy | Test Mean AUC |
| :--- | :--- | :--- | :---: | :---: |
| Exercise 1 | 5-block `SimpleCNN` | Binary (`D` – Diabetes) | 0.690 | 0.669 |
| Exercise 2 | 5-block `SimpleCNN` | Multi-label (7 classes) | 0.875 | 0.740 |
| Exercise 3 | Pretrained `ResNet18` (frozen backbone) | Multi-label (7 classes) | — | **0.800** |
| Exercise 4 | 5-block `SimpleCNN` + `pos_weight` | Multi-label (7 classes) | 0.690 | 0.724 |
| Exercise 5a | 5-block `SimpleCNN` + 3 augmentations | Multi-label (7 classes) | 0.880 | 0.742 |
| Exercise 5b | 5-block `SimpleCNN` + 5 augmentations | Multi-label (7 classes) | 0.876 | 0.726 |

### Per-Class Test AUC: Scratch CNN vs. ResNet-18 Transfer Learning

| Class | Scratch CNN (Ex. 2) | ResNet-18 Transfer (Ex. 3) |
| :--- | :---: | :---: |
| Normal (`N`) | 0.630 | **0.690** |
| Diabetes (`D`) | 0.665 | **0.679** |
| Glaucoma (`G`) | 0.778 | **0.869** |
| Cataract (`C`) | 0.904 | **0.930** |
| AMD (`A`) | 0.674 | **0.758** |
| Hypertension (`H`) | 0.625 | **0.741** |
| Pathological Myopia (`M`) | 0.905 | **0.936** |

### Key Takeaways

- **Transfer learning** (`ResNet18`) delivered the strongest improvement across every class—especially harder diagnoses (`H`, `A`, `G`)—while also training faster (~6 min for 10 epochs).
- **Class weighting** (`pos_weight` up to `31.08` for Hypertension) boosted rare-class AUC (`H`, `M`) but destabilized convergence within 10 epochs and reduced overall mean AUC.
- **Data augmentation** reduced the train–validation AUC gap from `0.086` (no augmentation) to `0.025` (3 transforms) and `-0.006` (5 transforms), showing a clear regularization vs. convergence-speed trade-off.

## Files

- `ocular_disease_recognition.py` — Standalone Python script with `OcularDataset`, `SimpleCNN`, and all five CNN experiments selectable via CLI.
- `ai_smart_health_portfolio_02_ocular_disease_recognition.ipynb` — Original Jupyter notebook with outputs, plots, and written discussion.

## Usage

Run all experiments or pick a single experiment (`binary`, `multilabel`, `transfer`, `weighted`, `augmented`):

```bash
python ocular_disease_recognition.py --data-dir /path/to/ocular_disease_recognition_processed --experiment transfer
```

## Requirements

- Python 3.10+
- `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`

> **Note:** The ODIR fundus images and CSV metadata are not included in this repository. To re-run the notebook, download the ODIR dataset and update the dataset path in the notebook.
