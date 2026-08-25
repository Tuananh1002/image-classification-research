# -*- coding: utf-8 -*-
# =====================================================================
#  FINAL PROJECT - FOUNDATIONS AND APPLICATIONS OF AI
#  Task: General Image Classification
#  Framework: PyTorch
#
#  Proposed model: a lightweight CNN based on Depthwise Separable
#  Convolution combined with BatchNorm, residual (skip) connections,
#  Global Average Pooling, and Dropout. Designed to satisfy 2 core
#  constraints:
#       (1) Total trainable parameters < 100,000
#       (2) Overall Accuracy >= 90%
# =====================================================================

import os
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
import pathlib

import matplotlib
matplotlib.use("Agg")  # headless backend, for saving figures to disk
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)

# =====================================================================
# 0. REPRODUCIBILITY SETUP
#    Fix the seed for every source of randomness so reruns produce
#    the same results
# =====================================================================
SEED = 42

def set_seed(seed: int):
    random.seed(seed)                          # seed for Python's random module
    os.environ["PYTHONHASHSEED"] = str(seed)   # seed for the OS hash function
    np.random.seed(seed)                       # seed for numpy
    torch.manual_seed(seed)                    # seed for PyTorch (CPU)
    torch.cuda.manual_seed_all(seed)           # seed for all GPUs
    torch.backends.cudnn.deterministic = True  # force cudnn to be deterministic
    torch.backends.cudnn.benchmark = False

set_seed(SEED)

# =====================================================================
# 1. TRAINING HYPERPARAMETER CONFIGURATION
# =====================================================================
IMAGE_SIZE = 256          # FIXED: required input shape (3, 256, 256)
BATCH_SIZE = 32           # number of samples per training step
EPOCHS = 20               # number of training epochs
LEARNING_RATE = 1e-3      # initial learning rate for the optimizer
WEIGHT_DECAY = 1e-4       # L2 regularization coefficient against overfitting

# Use GPU if available
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU name:", torch.cuda.get_device_name(0))
    print("Number of GPUs:", torch.cuda.device_count())

# =====================================================================
# 2. PREPROCESSING + DATA AUGMENTATION PIPELINE
#    - Augmentation is applied ONLY to the training set (on-the-fly in RAM/GPU)
#    - The validation set is only resized + normalized, no augmentation
#    - The original dataset files are NEVER overwritten or duplicated
# =====================================================================
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)

# TRAIN transform: geometric + color augmentation to improve generalization
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),          # random horizontal flip
    transforms.RandomRotation(degrees=15),           # random rotation +/-15 degrees
    transforms.ColorJitter(brightness=0.2,           # brightness/contrast/saturation jitter
                           contrast=0.2,
                           saturation=0.2),
    transforms.ToTensor(),                           # PIL -> tensor [0,1]
    transforms.Normalize(MEAN, STD),                 # normalize to mean/std
])

# VALIDATION/EVAL transform: no augmentation, for an objective evaluation
eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# =====================================================================
# 3. LOAD DATASET (keeps the ImageFolder class-per-subfolder structure)
#    data-clc-classification/
#        Class01/ Class02/ Class03/ Class04/
# =====================================================================
# NOTE: fix the dataset path accordingly when adding it to Kaggle.
data_dir = pathlib.Path("/kaggle/input/datasets/huynhthethien/data-clc-classification")

# Load the dataset WITHOUT a transform here, so different transforms
# can be attached to the train/validation splits afterward.
base_dataset = datasets.ImageFolder(root=str(data_dir), transform=None)

num_classes = len(base_dataset.classes)   # inferred automatically from folder count
class_names = base_dataset.classes

# 80/20 split: training set / validation set (used for internal evaluation only)
train_size = int(0.8 * len(base_dataset))
val_size = len(base_dataset) - train_size
generator = torch.Generator().manual_seed(SEED)  # fixed seed for the split
train_subset, val_subset = random_split(
    base_dataset, [train_size, val_size], generator=generator
)


class TransformedSubset(torch.utils.data.Dataset):
    """Wraps a Subset and applies a transform on the fly at sample time.
    This lets train and val use two different transforms in RAM,
    without touching the original image files."""
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        image, label = self.subset[idx]   # image is PIL (base transform=None)
        if self.transform is not None:
            image = self.transform(image)
        return image, label


train_dataset = TransformedSubset(train_subset, train_transform)
val_dataset = TransformedSubset(val_subset, eval_transform)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=2, pin_memory=True
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=2, pin_memory=True
)

# Separate evaluation loader for the TRAIN set: uses clean images
# (eval_transform, NO augmentation) to measure train metrics fairly,
# without shuffling.
train_eval_dataset = TransformedSubset(train_subset, eval_transform)
train_eval_loader = DataLoader(
    train_eval_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=2, pin_memory=True
)

print("Total images:", len(base_dataset))
print("Train samples:", train_size)
print("Validation samples:", val_size)
print("Classes:", class_names)

# =====================================================================
# 4. DEEP LEARNING MODEL ARCHITECTURE DEFINITION
# =====================================================================

class SeparableConv(nn.Module):
    """Depthwise Separable Convolution block = Depthwise (3x3) + Pointwise (1x1).
    Each conv branch is followed by BatchNorm + ReLU.
    Benefit: drastically reduces parameter count/compute cost compared
    to a standard conv while retaining feature extraction ability
    (idea borrowed from MobileNet)."""
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        # Depthwise: each channel is convolved independently (groups = cin)
        self.dw = nn.Conv2d(cin, cin, kernel_size=3, stride=stride,
                            padding=1, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        # Pointwise: 1x1 conv mixes information across channels
        self.pw = nn.Conv2d(cin, cout, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class ResidualSep(nn.Module):
    """Separable block that preserves channel count (stride=1) with a
    residual (skip) connection. The skip connection helps gradients
    flow more stably, speeds up convergence, and reduces vanishing
    gradients (idea borrowed from ResNet)."""
    def __init__(self, c):
        super().__init__()
        self.block = SeparableConv(c, c, stride=1)

    def forward(self, x):
        return x + self.block(x)   # add the input (skip connection)


class BasicCNN(nn.Module):
    """The team's proposed CNN model (kept as class BasicCNN for
    compatibility with the standard export block). Data flow reduces
    resolution while increasing channel count:
        256 -> 128 -> 64 -> 32 -> 16 -> 8 -> GAP -> FC
    """
    def __init__(self, num_classes):
        super().__init__()
        # Stem: plain conv that quickly downsamples 256 -> 128
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # Stages: 1 downsampling block (channel change) + 1 residual refinement block
        self.s1 = SeparableConv(32, 64, stride=2)    # 128 -> 64
        self.r1 = ResidualSep(64)
        self.s2 = SeparableConv(64, 96, stride=2)    # 64 -> 32
        self.r2 = ResidualSep(96)
        self.s3 = SeparableConv(96, 128, stride=2)   # 32 -> 16
        self.r3 = ResidualSep(128)
        self.s4 = SeparableConv(128, 160, stride=2)  # 16 -> 8

        # Global Average Pooling: collapses the whole feature map into
        # a single vector (replaces a large FC layer, saving a
        # significant number of parameters and reducing overfitting)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.3)                  # random dropout against overfitting
        self.fc = nn.Linear(160, num_classes)        # final classification layer

    def forward(self, x):
        x = self.stem(x)
        x = self.r1(self.s1(x))
        x = self.r2(self.s2(x))
        x = self.r3(self.s3(x))
        x = self.s4(x)
        x = self.gap(x).flatten(1)
        x = self.drop(x)
        x = self.fc(x)
        return x   # returns raw logits, shape (batch_size, num_classes)


# Instantiate the model
model = BasicCNN(num_classes).to(DEVICE)

# Loss function for multi-class classification
criterion = nn.CrossEntropyLoss()
# AdamW optimizer (Adam with decoupled weight decay) for better regularization
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                        weight_decay=WEIGHT_DECAY)
# Cosine Annealing scheduler: smoothly decays the learning rate over epochs
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# Print the number of trainable parameters (checks the < 100,000 constraint)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Total trainable parameters:", total_params)
assert total_params < 100000, "VIOLATION: exceeds 100,000 parameters!"

# =====================================================================
# 5. TRAINING + PROGRESS TRACKING (log loss/acc every epoch)
# =====================================================================
history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val_acc = 0.0
best_state = None


def run_epoch(loader, train_mode):
    """Runs 1 epoch. train_mode=True -> updates weights; False -> eval only.
    Returns (average loss, accuracy)."""
    if train_mode:
        model.train()
    else:
        model.eval()

    running_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if train_mode:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train_mode:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return running_loss / total, correct / total


for epoch in range(EPOCHS):
    train_loss, train_acc = run_epoch(train_loader, train_mode=True)
    val_loss, val_acc = run_epoch(val_loader, train_mode=False)
    scheduler.step()

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    # Keep the best model state according to val accuracy
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(f"Epoch {epoch+1}/{EPOCHS}  "
          f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  "
          f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}")

# Reload the best weights for evaluation and export
if best_state is not None:
    model.load_state_dict(best_state)
print(f"Best Validation Accuracy: {best_val_acc:.4f}")

# =====================================================================
# 6. MODEL EVALUATION (Accuracy, Precision, Recall, F1, Confusion Matrix)
#    Measured on BOTH the train set (clean images) and the validation
#    set, as required.
# =====================================================================
def collect_predictions(loader):
    """Runs the model over the whole loader, returns (predicted labels, true labels)."""
    model.eval()
    preds, labels_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            preds.extend(predicted.cpu().numpy())
            labels_all.extend(labels.numpy())
    return np.array(preds), np.array(labels_all)


def report_metrics(loader, set_name):
    """Prints Accuracy, classification report, and macro P/R/F1 for a
    given dataset split. Returns (preds, labels) for plotting the
    confusion matrix."""
    preds, labels = collect_predictions(loader)
    acc = (preds == labels).mean()
    print(f"\n===== Evaluation on {set_name} set =====")
    print(f"Overall Accuracy ({set_name}): {acc:.4f}")
    print("Classification report (per-class):")
    print(classification_report(labels, preds,
                                target_names=class_names, digits=4))
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0)
    print(f"Macro Precision: {p:.4f}  Macro Recall: {r:.4f}  Macro F1: {f1:.4f}")
    return preds, labels


# Evaluate the TRAIN set (clean images, no augmentation) and the VALIDATION set
train_preds, train_labels = report_metrics(train_eval_loader, "TRAIN")
all_preds, all_labels = report_metrics(val_loader, "VALIDATION")

# =====================================================================
# 7. RESULTS VISUALIZATION (saved as PNG files for the report)
# =====================================================================
epochs_range = range(1, EPOCHS + 1)

# 7.1 Loss curve
plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_loss"], label="Train Loss")
plt.plot(epochs_range, history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.title("Training & Validation Loss")
plt.legend(); plt.grid(True)
plt.savefig("loss_curve.png", dpi=150, bbox_inches="tight")
plt.close()

# 7.2 Accuracy curve
plt.figure(figsize=(8, 5))
plt.plot(epochs_range, history["train_acc"], label="Train Accuracy")
plt.plot(epochs_range, history["val_acc"], label="Validation Accuracy")
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.title("Training & Validation Accuracy")
plt.legend(); plt.grid(True)
plt.savefig("accuracy_curve.png", dpi=150, bbox_inches="tight")
plt.close()

# 7.3 Confusion Matrix for the VALIDATION set
cm_val = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_val, display_labels=class_names)
fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(ax=ax, cmap="Blues", colorbar=True)
plt.title("Confusion Matrix (Validation)")
plt.savefig("confusion_matrix_val.png", dpi=150, bbox_inches="tight")
plt.close()

# 7.4 Confusion Matrix for the TRAIN set
cm_train = confusion_matrix(train_labels, train_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_train, display_labels=class_names)
fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(ax=ax, cmap="Blues", colorbar=True)
plt.title("Confusion Matrix (Train)")
plt.savefig("confusion_matrix_train.png", dpi=150, bbox_inches="tight")
plt.close()

print("Saved: loss_curve.png, accuracy_curve.png, "
      "confusion_matrix_val.png, confusion_matrix_train.png")

# =====================================================================
# ###########################################
# DO NOT MODIFY THIS SECTION
# ###########################################
model.eval()
example_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE).to(DEVICE)
traced_model = torch.jit.trace(model, example_input)

GroupID = "01"   # <-- CHANGE "01" to your group's number
model_name = f"{GroupID}_DeepLearningProject_TrainedModel.pt"
traced_model.save(model_name)
print("Model saved:", model_name)
