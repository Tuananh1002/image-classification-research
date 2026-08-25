# Research: Lightweight CNN for General Image Classification

A research project designing a lightweight CNN (PyTorch) for general
multi-class image classification, under two mandatory design constraints:

- **Total trainable parameters < 100,000**
- **Overall Accuracy ≥ 90%** on the validation set

> Final project for the *Foundations and Applications of AI* course.

## 1. Problem

Multi-class leaf image classification (`num_classes` classes, automatically
inferred from the number of dataset subfolders) on `256×256` RGB images.

## 2. Dataset

- Source: Kaggle — [huynhthethien/data-clc-classification](https://www.kaggle.com/datasets/huynhthethien/data-clc-classification)
- `ImageFolder` structure (one subfolder per class)
- **4 classes** (`Class01`–`Class04`), **6,776 leaf images total**
- Roughly balanced across classes (max/min ratio 1.40):

  | Class | Images | Share |
  |---|---|---|
  | Class01 | 1,642 | 24.2% |
  | Class02 | 1,367 | 20.2% |
  | Class03 | 1,859 | 27.4% |
  | Class04 | 1,908 | 28.2% |

- All images are RGB, no corrupted files. Sizes vary (183×182 up to
  4000×3000), but the large majority (727 of 800 sampled) are already
  `256×256` — matching the pipeline's fixed input size.
- Split: **80% train / 20% validation** (5,420 / 1,356 images), fixed
  `seed=42` for reproducibility
- Augmentation (train set only, applied on-the-fly in RAM — the original
  dataset files are **never** modified or duplicated on disk):
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomRotation(±15°)`
  - `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)`
  - Normalize `mean=(0.5,0.5,0.5)`, `std=(0.5,0.5,0.5)`

> ⚠️ The dataset is **not** included in this repo (large size + already
> public on Kaggle). See [How to reproduce](#5-how-to-reproduce) to
> download it.

## 3. Model Architecture

A lightweight CNN built on **Depthwise Separable Convolutions** (as in
MobileNet) combined with **residual (skip) connections** (as in ResNet),
**Global Average Pooling** instead of a large fully-connected head, and
**Dropout** for regularization.

![BasicCNN architecture](assets/architecture.png)

```
Input (3×256×256)
   → Stem: Conv3x3 stride2 + BN + ReLU        (256 → 128, 32 channels)
   → SeparableConv stride2 (32→64) + Residual  (128 → 64)
   → SeparableConv stride2 (64→96) + Residual  (64 → 32)
   → SeparableConv stride2 (96→128) + Residual (32 → 16)
   → SeparableConv stride2 (128→160)           (16 → 8)
   → Global Average Pooling → Dropout(0.3) → FC(160, num_classes)
```

Each Separable block = Depthwise Conv (3×3, groups=cin) + BN + ReLU,
followed by a Pointwise Conv (1×1) + BN + ReLU — this drastically cuts
parameter count compared to a standard convolution while preserving
feature extraction capacity.

## 4. Training Configuration

| Hyperparameter | Value |
|---|---|
| Image size | 256×256 |
| Batch size | 32 |
| Epochs | 20 |
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| LR scheduler | CosineAnnealingLR |
| Loss | CrossEntropyLoss |
| Seed | 42 |

## 5. How to Reproduce

```bash
pip install -r requirements.txt
```

1. Download the dataset from Kaggle (`huynhthethien/data-clc-classification`)
   and place it at the path declared in `src/train.py` (the `data_dir`
   variable).
2. Run:
   ```bash
   python src/train.py
   ```
3. The script automatically saves 4 visualization files
   (`loss_curve.png`, `accuracy_curve.png`, `confusion_matrix_train.png`,
   `confusion_matrix_val.png`) — copy them into `results/` after the run.

## 6. Results

> Fill in actual numbers after training (from the console log or the
> `classification_report` output).

| Set | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Train | 98.80% | 98.92% | 98.78% | 98.84% |
| Validation | 99.26% | 99.34% | 99.26% | 99.29% |

**Total trainable parameters:** 80,388 (constraint: < 100,000) ✅
**Best validation accuracy during training:** 99.26% (epoch 12) — constraint of ≥90% met with margin ✅

Per-class breakdown (validation set, 1,356 images):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Class01 | 0.9970 | 0.9767 | 0.9867 | 343 |
| Class02 | 1.0000 | 0.9962 | 0.9981 | 263 |
| Class03 | 1.0000 | 1.0000 | 1.0000 | 376 |
| Class04 | 0.9764 | 0.9973 | 0.9868 | 374 |

![Loss curve](results/loss_curve.png)
![Accuracy curve](results/accuracy_curve.png)
![Confusion matrix - Validation](results/confusion_matrix_val.png)

## 7. Observations / Future Work

- Validation accuracy (99.26%) is slightly higher than train accuracy
  (98.80%) — expected here since train metrics are pulled down by
  augmentation noise seen during training, while validation is
  evaluated on clean images only. No sign of overfitting: train/val
  loss both keep decreasing together across the 20 epochs.
- **Class01** has the lowest recall on both splits (95.84% train,
  97.67% val) while Class02/Class03 reach near-perfect scores — check
  `confusion_matrix_val.png` to see which class Class01 samples are
  being misclassified as.
- *(Fill in after inspecting the confusion matrix images: the specific
  class pair that gets confused, and next steps — e.g. more
  augmentation targeted at Class01, longer training, architecture
  tweaks.)*

## 8. References

- Howard, A. et al. — *MobileNets: Efficient Convolutional Neural Networks
  for Mobile Vision Applications*
- He, K. et al. — *Deep Residual Learning for Image Recognition* (ResNet)

## Repository Structure

```
image-classification-research/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── train.py
│   └── analyze_dataset.py
├── results/
│   ├── loss_curve.png
│   ├── accuracy_curve.png
│   ├── confusion_matrix_train.png
│   └── confusion_matrix_val.png
├── assets/
│   └── architecture.png
└── docs/            (optional: pdf/docx report if available)
```
