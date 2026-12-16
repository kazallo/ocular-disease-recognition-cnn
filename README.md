# Ocular Disease Recognition with CNNs (ODIR)

Deep learning portfolio project (*Intelligent Systems for Smart Health, 2026*) for classifying retinal fundus photographs from the **ODIR (Ocular Disease Intelligent Recognition)** dataset using PyTorch.

## Dataset & Leakage Prevention

The dataset contains `6,392` color fundus images from left and right eyes across patients with multi-label ophthalmic annotations:

- **Target classes (7)**: Normal (`N`), Diabetes (`D`), Glaucoma (`G`), Cataract (`C`), Age-related Macular Degeneration (`A`), Hypertension (`H`), Pathological Myopia (`M`).
- **Excluded class**: Other diseases/abnormalities (`O`) is omitted because it groups heterogeneous conditions without a shared visual signature.
- **Patient-level split**: Because left and right eye images of the same patient share identical labels (`3,034 / 3,034` multi-image patients), the dataset is split via `GroupShuffleSplit` by Patient ID (`70.3%` train / `15.0%` validation / `14.7%` test) with **zero patient overlap** to prevent data leakage.

## Experiments & Test Set Results

All models were trained for 10 epochs in PyTorch (`SimpleCNN` with 5 Conv+Pool blocks at `320 × 320` RGB; transfer learning with `ResNet18` at `224 × 224` with ImageNet normalization):

| Experiment | Model / Setup | Task | Test Loss | Test Accuracy | Test Mean AUC |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Exercise 1 | 5-block `SimpleCNN` | Binary (`D` – Diabetes) | 0.5906 | 0.693 | 0.676 |
| Exercise 2 | 5-block `SimpleCNN` | Multi-label (7 classes) | 0.2894 | 0.879 | 0.753 |
| Exercise 3 | Pretrained `ResNet18` (frozen backbone) | Multi-label (7 classes) | **0.2746** | **0.881** | **0.799** |
| Exercise 4 | 5-block `SimpleCNN` + `pos_weight` | Multi-label (7 classes) | 1.0533 | 0.707 | 0.736 |
| Exercise 5 | 5-block `SimpleCNN` + Data Augmentation (5 transforms) | Multi-label (7 classes) | 0.2916 | 0.878 | 0.746 |

### Per-Class Test AUC Comparison

| Class | Scratch CNN (Ex. 2) | ResNet-18 Transfer (Ex. 3) | Class Weights (Ex. 4) | Data Augmentation (Ex. 5) |
| :--- | :---: | :---: | :---: | :---: |
| Normal (`N`) | 0.641 | **0.682** | 0.554 | 0.632 |
| Diabetes (`D`) | **0.690** | 0.674 | 0.654 | 0.683 |
| Glaucoma (`G`) | 0.800 | **0.867** | 0.779 | 0.770 |
| Cataract (`C`) | 0.908 | **0.931** | 0.914 | 0.909 |
| AMD (`A`) | 0.630 | **0.747** | 0.690 | 0.654 |
| Hypertension (`H`) | 0.656 | **0.753** | 0.635 | 0.647 |
| Pathological Myopia (`M`) | **0.946** | 0.939 | 0.925 | 0.927 |

### Key Takeaways

- **Transfer learning** (`ResNet18`) achieved the strongest overall performance (`0.799` mean AUC, `0.881` accuracy, `0.2746` loss)—with the largest gains on harder diagnoses (`H`, `A`, `G`)—while also training faster (~6 min for 10 epochs).
- **Class weighting** (`pos_weight` up to `31.08` for Hypertension) raised AMD (`A`) and Cataract (`C`) slightly, but shifted the loss landscape heavily within 10 epochs, dropping overall accuracy to `0.707` and mean AUC to `0.736`.
- **Data augmentation** (horizontal/vertical flip, rotation, affine shift/scale, color jitter) sharply reduced overfitting—shrinking the Epoch-10 train–val AUC gap from `0.096` (`0.822` vs. `0.726`) to `0.009` (`0.745` vs. `0.736`)—at the cost of slower convergence within 10 epochs.

## Files

- `ocular_disease_recognition.py` — Standalone Python script with `OcularDataset`, `SimpleCNN`, and all five CNN experiments selectable via CLI.

## Usage

Run all experiments or pick a single experiment (`binary`, `multilabel`, `transfer`, `weighted`, `augmented`):

```bash
python ocular_disease_recognition.py --data-dir /path/to/ocular_disease_recognition_processed --experiment transfer
```

## Requirements

- Python 3.10+
- `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`

> **Note:** The ODIR fundus images and CSV metadata are not included in this repository. To run the script, download the ODIR dataset and pass its directory via `--data-dir`.
