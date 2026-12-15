"""Leakage-safe metadata encoding and PyTorch Dataset with train-only augmentations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import Dataset
from torchvision import transforms

from turboq_link.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


class FoldMetadataEncoder:
    """Strictly fold-isolated preprocessor fitted ONLY on training patients."""

    def __init__(self) -> None:
        self.age_scaler = StandardScaler()
        self.cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.age_median_: float = 25.0
        self.feature_names_: list[str] = []
        self._fitted = False

    def fit(self, train_df: pd.DataFrame) -> "FoldMetadataEncoder":
        ages = train_df["age_years"].to_numpy(dtype=np.float32)
        self.age_median_ = float(np.nanmedian(ages))
        ages_filled = np.where(np.isnan(ages), self.age_median_, ages).reshape(-1, 1)
        self.age_scaler.fit(ages_filled)

        cats = train_df[["sex_clean", "macro_region", "location_clean"]].astype(str)
        self.cat_encoder.fit(cats)
        cat_names = self.cat_encoder.get_feature_names_out().tolist()
        self.feature_names_ = ["age_z"] + cat_names
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FoldMetadataEncoder must be fitted on training split before transform.")
        ages = df["age_years"].to_numpy(dtype=np.float32)
        ages_filled = np.where(np.isnan(ages), self.age_median_, ages).reshape(-1, 1)
        age_z = self.age_scaler.transform(ages_filled).astype(np.float32)

        cats = df[["sex_clean", "macro_region", "location_clean"]].astype(str)
        cat_ohe = self.cat_encoder.transform(cats).astype(np.float32)
        return np.hstack([age_z, cat_ohe]).astype(np.float32)


def build_transforms(is_train: bool, image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Create training (augmented) or evaluation (deterministic) image transform pipeline."""
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    image_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.25),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class SkinDisNetDataset(Dataset):
    """PyTorch Dataset returning (image_tensor, meta_vector, label_idx, patient_id, image_id)."""

    def __init__(
        self,
        df: pd.DataFrame,
        meta_features: np.ndarray,
        is_train: bool = False,
        preload_images: bool = False,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        self.image_paths = df["image_path"].tolist()
        self.labels = df["label_idx"].astype(int).tolist()
        self.patient_ids = df["Patient_id"].astype(str).tolist()
        self.image_ids = df["Image_id"].astype(str).tolist()
        self.meta = torch.from_numpy(np.asarray(meta_features, dtype=np.float32))
        self.transform = build_transforms(is_train=is_train, image_size=image_size)
        self.preload_images = preload_images
        self._cached_pils: list[Image.Image] | None = None
        if preload_images:
            self._cached_pils = []
            for p in self.image_paths:
                with Image.open(p) as im:
                    self._cached_pils.append(im.convert("RGB").resize((image_size + 32, image_size + 32)))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, str, str]:
        if self._cached_pils is not None:
            img = self._cached_pils[idx]
        else:
            with Image.open(self.image_paths[idx]) as im:
                img = im.convert("RGB")
        x_img = self.transform(img)
        return x_img, self.meta[idx], self.labels[idx], self.patient_ids[idx], self.image_ids[idx]
