"""Data loading, augmentation, and splitting for HAM10000."""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from datasets import load_dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
from collections import Counter
import yaml


CLASS_NAMES = [
    "melanoma",
    "basal_cell_carcinoma",
    "benign_keratosis",
    "dermatofibroma",
    "melanocytic_nevi",
    "squamous_cell_carcinoma",
    "vascular_lesion",
]

LABEL_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

# HAM10000 on HuggingFace uses full class names in the dx column (with mixed case)
# keeping abbreviations too in case the schema changes
DX_TO_IDX = {
    "mel": 0, "melanoma": 0,
    "bcc": 1, "basal_cell_carcinoma": 1,
    "bkl": 2, "benign_keratosis": 2, "benign_keratosis-like_lesions": 2,
    "df":  3, "dermatofibroma": 3,
    "nv":  4, "melanocytic_nevi": 4,
    "sqcc": 5, "squamous_cell_carcinoma": 5, "actinic_keratoses": 5, "akiec": 5,
    "vasc": 6, "vascular_lesion": 6, "vascular_lesions": 6,
}


def dx_to_label(dx: str) -> int:
    key = dx.lower().replace("-", "_").replace(" ", "_")
    if key in DX_TO_IDX:
        return DX_TO_IDX[key]
    # fuzzy fallback — catches things like "melanocytic_Nevi"
    for k, v in DX_TO_IDX.items():
        if k in key or key in k:
            return v
    raise KeyError(f"Unknown dx value: {dx}")


def get_transforms(image_size: int, is_train: bool) -> A.Compose:
    if is_train:
        return A.Compose([
            A.RandomResizedCrop(size=(image_size, image_size), scale=(0.8, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.GaussNoise(p=0.2),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])


class HAM10000Dataset(Dataset):
    def __init__(self, hf_dataset, transform=None):
        self.data = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        image = sample["image"]
        if not isinstance(image, np.ndarray):
            image = np.array(image.convert("RGB"))

        dx = sample.get("dx") or sample.get("label")
        label = dx_to_label(dx) if isinstance(dx, str) else int(dx)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        return image, label


def make_weighted_sampler(dataset: HAM10000Dataset) -> WeightedRandomSampler:
    # HAM10000 is heavily skewed toward melanocytic nevi — need this or the model ignores rare classes
    labels = [dataset[i][1] for i in range(len(dataset))]
    class_counts = Counter(labels)
    weights = [1.0 / class_counts[label] for label in labels]
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )


def get_dataloaders(cfg: dict):
    """Load HAM10000, split into train/val/cal, return DataLoaders."""
    raw = load_dataset(cfg["data"]["dataset_name"])
    full = raw["train"]  # HAM10000 only ships with a "train" split

    n = len(full)
    indices = np.random.RandomState(cfg["training"]["seed"]).permutation(n)

    n_val = int(n * cfg["data"]["val_split"])
    n_cal = int(n * cfg["data"]["cal_split"])
    n_train = n - n_val - n_cal

    train_idx = indices[:n_train].tolist()
    val_idx = indices[n_train:n_train + n_val].tolist()
    cal_idx = indices[n_train + n_val:].tolist()

    image_size = cfg["data"]["image_size"]
    train_ds = HAM10000Dataset(full.select(train_idx), get_transforms(image_size, True))
    val_ds = HAM10000Dataset(full.select(val_idx), get_transforms(image_size, False))
    cal_ds = HAM10000Dataset(full.select(cal_idx), get_transforms(image_size, False))

    sampler = make_weighted_sampler(train_ds)

    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"],
        sampler=sampler, num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"]
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=False, num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"]
    )
    cal_loader = DataLoader(
        cal_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=False, num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"]
    )

    return train_loader, val_loader, cal_loader
