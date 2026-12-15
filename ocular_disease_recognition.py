import argparse
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.io import ImageReadMode, read_image
from torchvision.models import ResNet18_Weights, resnet18

warnings.simplefilter(action="ignore", category=FutureWarning)

PATH_DATA = "../../../Data/ocular_disease_recognition_processed/"
PATH_IMAGES = os.path.join(PATH_DATA, "preprocessed_images_small")

ALL_LABELS = ["N", "D", "G", "C", "A", "H", "M", "O"]
TARGET_LABELS = ["N", "D", "G", "C", "A", "H", "M"]

CLASS_NAME_DICT = {
    "N": "Normal",
    "D": "Diabetes",
    "G": "Glaucoma",
    "C": "Cataract",
    "A": "Age related Macular Degeneration",
    "H": "Hypertension",
    "M": "Pathological Myopia",
}

IMAGE_SIZE = 320
BATCH_SIZE = 32
NUM_EPOCHS = 10


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class OcularDataset(Dataset):
    """Dataset for ODIR retinal fundus images returning (image_tensor, label_vector)."""

    def __init__(self, dataframe: pd.DataFrame, image_dir: str, label_columns: list[str], transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.label_columns = label_columns
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, idx: int):
        row = self.dataframe.iloc[idx]
        image_path = os.path.join(self.image_dir, row["filename"])
        image = read_image(image_path, mode=ImageReadMode.RGB).float() / 255.0

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(row[self.label_columns].to_numpy(dtype="float32"))
        return image, label


class SimpleCNN(nn.Module):
    """5-block CNN followed by a 2-layer MLP classification head."""

    def __init__(self, num_outputs: int, in_channels: int = 3):
        super().__init__()
        channels = [in_channels, 16, 32, 64, 128, 256]
        blocks = []
        for c_in, c_out in zip(channels[:-1], channels[1:]):
            blocks += [
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.features = nn.Sequential(*blocks)  # 320x320 -> 10x10 after 5x MaxPool2d(2)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 10 * 10, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def load_and_split_metadata(path_data: str = PATH_DATA):
    metadata = pd.read_csv(os.path.join(path_data, "metadata.csv"))
    print("Metadata shape:", metadata.shape)
    print("\nLabel counts per class:")
    print(metadata[ALL_LABELS].sum(axis=0))

    rows_per_patient = metadata["ID"].value_counts()
    dup_ids = rows_per_patient[rows_per_patient > 1].index
    identical_labels = (
        metadata[metadata["ID"].isin(dup_ids)]
        .groupby("ID")[ALL_LABELS]
        .nunique()
        .max(axis=1)
        .eq(1)
    )
    print(
        f"\nPatients with >1 image where all images share the same label: "
        f"{identical_labels.sum()} / {len(identical_labels)}"
    )

    # Split by Patient ID so both eyes stay in the same split
    gss_train = GroupShuffleSplit(n_splits=1, train_size=0.7, random_state=42)
    train_idx, temp_idx = next(gss_train.split(metadata, groups=metadata["ID"]))
    train_df = metadata.iloc[train_idx].reset_index(drop=True)
    temp_df = metadata.iloc[temp_idx].reset_index(drop=True)

    gss_val = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=42)
    val_idx, test_idx = next(gss_val.split(temp_df, groups=temp_df["ID"]))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    for name, split_df in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        print(
            f"{name:10s}: {len(split_df):5d} images, {split_df['ID'].nunique():5d} patients "
            f"({len(split_df) / len(metadata):.1%} of images)"
        )

    assert set(train_df["ID"]).isdisjoint(val_df["ID"])
    assert set(train_df["ID"]).isdisjoint(test_df["ID"])
    assert set(val_df["ID"]).isdisjoint(test_df["ID"])
    print("No patient overlap between splits.")

    return metadata, train_df, val_df, test_df


def plot_sample_images(metadata: pd.DataFrame, path_images: str = PATH_IMAGES):
    np.random.seed(1)
    random_images = np.random.choice(metadata["filename"], 9)

    plt.figure(figsize=(10, 10))
    for i, filename in enumerate(random_images):
        plt.subplot(3, 3, i + 1)
        img = plt.imread(os.path.join(path_images, filename))
        plt.imshow(img)
        plt.axis("off")
    plt.tight_layout()
    plt.show()


def run_epoch_binary(model, loader, label_idx: int, criterion, device: torch.device, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, all_targets, all_preds = 0.0, [], []
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device)
            targets = labels[:, label_idx].unsqueeze(1).to(device)

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            all_targets.append(targets.detach().cpu())
            all_preds.append(torch.sigmoid(logits).detach().cpu())

    all_targets = torch.cat(all_targets).numpy()
    all_preds = torch.cat(all_preds).numpy()
    avg_loss = total_loss / len(loader.dataset)
    accuracy = ((all_preds > 0.5) == all_targets).mean()
    auc_score = roc_auc_score(all_targets, all_preds)
    return avg_loss, accuracy, auc_score


def run_epoch_multilabel(model, loader, criterion, device: torch.device, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, all_targets, all_preds = 0.0, [], []
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device)
            targets = labels.to(device)

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            all_targets.append(targets.detach().cpu())
            all_preds.append(torch.sigmoid(logits).detach().cpu())

    all_targets = torch.cat(all_targets).numpy()
    all_preds = torch.cat(all_preds).numpy()
    avg_loss = total_loss / len(loader.dataset)
    hamming_acc = ((all_preds > 0.5) == all_targets).mean()
    per_class_auc = {
        TARGET_LABELS[i]: roc_auc_score(all_targets[:, i], all_preds[:, i])
        for i in range(len(TARGET_LABELS))
    }
    mean_auc = float(np.mean(list(per_class_auc.values())))
    return avg_loss, hamming_acc, mean_auc, per_class_auc


def print_per_class_auc(test_loss, test_acc, test_auc, per_class_auc):
    print(f"\nTest: loss {test_loss:.4f} | accuracy {test_acc:.3f} | mean AUC {test_auc:.3f}")
    print("Per-class test AUC:")
    for name, score in per_class_auc.items():
        print(f"  {name} ({CLASS_NAME_DICT.get(name, name)}): {score:.3f}")


def train_multilabel(model, train_loader, val_loader, test_loader, criterion, optimizer, device, num_epochs=NUM_EPOCHS):
    for epoch in range(num_epochs):
        train_loss, train_acc, train_auc, _ = run_epoch_multilabel(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc, val_auc, _ = run_epoch_multilabel(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch + 1:2d}/{num_epochs} | train loss {train_loss:.4f} acc {train_acc:.3f} "
            f"mean-auc {train_auc:.3f} | val loss {val_loss:.4f} acc {val_acc:.3f} mean-auc {val_auc:.3f}"
        )

    test_loss, test_acc, test_auc, test_per_class_auc = run_epoch_multilabel(
        model, test_loader, criterion, device
    )
    print_per_class_auc(test_loss, test_acc, test_auc, test_per_class_auc)


def run_exercise_1_binary(train_loader, val_loader, test_loader, device, num_epochs=NUM_EPOCHS):
    print("\n=== Exercise 1: Binary CNN (Diabetes 'D') ===")
    label_idx_diabetes = TARGET_LABELS.index("D")
    model = SimpleCNN(num_outputs=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(num_epochs):
        train_loss, train_acc, train_auc = run_epoch_binary(
            model, train_loader, label_idx_diabetes, criterion, device, optimizer
        )
        val_loss, val_acc, val_auc = run_epoch_binary(
            model, val_loader, label_idx_diabetes, criterion, device
        )
        print(
            f"Epoch {epoch + 1:2d}/{num_epochs} | train loss {train_loss:.4f} acc {train_acc:.3f} "
            f"auc {train_auc:.3f} | val loss {val_loss:.4f} acc {val_acc:.3f} auc {val_auc:.3f}"
        )

    test_loss, test_acc, test_auc = run_epoch_binary(
        model, test_loader, label_idx_diabetes, criterion, device
    )
    print(f"\nTest: loss {test_loss:.4f} | accuracy {test_acc:.3f} | AUC {test_auc:.3f}")


def run_exercise_2_multilabel(train_loader, val_loader, test_loader, device, num_epochs=NUM_EPOCHS):
    print("\n=== Exercise 2: Multi-Label Scratch CNN (7 classes) ===")
    model = SimpleCNN(num_outputs=len(TARGET_LABELS)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    train_multilabel(model, train_loader, val_loader, test_loader, criterion, optimizer, device, num_epochs)


def run_exercise_3_transfer(train_df, val_df, test_df, path_images, device, num_epochs=NUM_EPOCHS):
    print("\n=== Exercise 3: ResNet-18 Transfer Learning (frozen backbone) ===")
    weights = ResNet18_Weights.DEFAULT
    transfer_transform = weights.transforms()

    train_loader_tl = DataLoader(
        OcularDataset(train_df, path_images, TARGET_LABELS, transform=transfer_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader_tl = DataLoader(
        OcularDataset(val_df, path_images, TARGET_LABELS, transform=transfer_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_loader_tl = DataLoader(
        OcularDataset(test_df, path_images, TARGET_LABELS, transform=transfer_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = resnet18(weights=weights)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(TARGET_LABELS))
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=1e-3)
    train_multilabel(model, train_loader_tl, val_loader_tl, test_loader_tl, criterion, optimizer, device, num_epochs)


def run_exercise_4_weighted(train_df, train_loader, val_loader, test_loader, device, num_epochs=NUM_EPOCHS):
    print("\n=== Exercise 4: Multi-Label CNN with Class Weights (pos_weight) ===")
    pos_counts = train_df[TARGET_LABELS].sum()
    neg_counts = len(train_df) - pos_counts
    pos_weight = torch.tensor((neg_counts / pos_counts).to_numpy(), dtype=torch.float32).to(device)
    print("pos_weight per class:", dict(zip(TARGET_LABELS, pos_weight.cpu().numpy().round(2))))

    model = SimpleCNN(num_outputs=len(TARGET_LABELS)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    train_multilabel(model, train_loader, val_loader, test_loader, criterion, optimizer, device, num_epochs)


def run_exercise_5_augmented(train_df, val_loader, test_loader, path_images, device, num_epochs=NUM_EPOCHS):
    print("\n=== Exercise 5: Multi-Label CNN with Data Augmentation ===")
    augmented_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ])

    train_loader_aug = DataLoader(
        OcularDataset(train_df, path_images, TARGET_LABELS, transform=augmented_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = SimpleCNN(num_outputs=len(TARGET_LABELS)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    train_multilabel(model, train_loader_aug, val_loader, test_loader, criterion, optimizer, device, num_epochs)


def main():
    parser = argparse.ArgumentParser(description="ODIR Ocular Disease Recognition CNN Experiments")
    parser.add_argument(
        "--experiment",
        choices=["all", "binary", "multilabel", "transfer", "weighted", "augmented"],
        default="all",
        help="Which experiment to run (default: all)",
    )
    parser.add_argument("--data-dir", default=PATH_DATA, help="Path to ODIR processed data directory")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Number of training epochs")
    args = parser.parse_args()

    path_images = os.path.join(args.data_dir, "preprocessed_images_small")
    device = get_device()
    print("Using device:", device)

    _, train_df, val_df, test_df = load_and_split_metadata(args.data_dir)

    base_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
    ])
    train_loader = DataLoader(
        OcularDataset(train_df, path_images, TARGET_LABELS, transform=base_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        OcularDataset(val_df, path_images, TARGET_LABELS, transform=base_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_loader = DataLoader(
        OcularDataset(test_df, path_images, TARGET_LABELS, transform=base_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    if args.experiment in ("all", "binary"):
        run_exercise_1_binary(train_loader, val_loader, test_loader, device, args.epochs)
    if args.experiment in ("all", "multilabel"):
        run_exercise_2_multilabel(train_loader, val_loader, test_loader, device, args.epochs)
    if args.experiment in ("all", "transfer"):
        run_exercise_3_transfer(train_df, val_df, test_df, path_images, device, args.epochs)
    if args.experiment in ("all", "weighted"):
        run_exercise_4_weighted(train_df, train_loader, val_loader, test_loader, device, args.epochs)
    if args.experiment in ("all", "augmented"):
        run_exercise_5_augmented(train_df, val_loader, test_loader, path_images, device, args.epochs)


if __name__ == "__main__":
    main()
