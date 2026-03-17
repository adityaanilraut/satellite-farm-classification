"""
PyTorch Dataset classes for:
    1. FarmSequenceDataset — monthly feature vectors for GRU / 1D-CNN
    2. FarmImageSequenceDataset — monthly resized images for CNN+GRU (optional)
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import (
    BLACK_THRESHOLD,
    CNN_IMG_SIZE,
    CLASS_TO_IDX,
    FEATURES_PKL,
    METADATA_CSV,
    NUM_MONTHS,
    RAW_DATA_DIR,
)


class FarmSequenceDataset(Dataset):
    """
    Each sample is a (12, F) sequence of monthly feature vectors for one farm.
    Optionally returns a mask indicating which months are real vs imputed.
    """

    def __init__(self, seq_features: np.ndarray, labels: np.ndarray,
                 month_mask: np.ndarray | None = None):
        """
        Parameters
        ----------
        seq_features : (N, 12, F) float array
        labels       : (N,) int array
        month_mask   : (N, 12) bool array — True where month had real data
        """
        self.X = torch.tensor(seq_features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)
        if month_mask is not None:
            self.mask = torch.tensor(month_mask, dtype=torch.bool)
        else:
            self.mask = torch.ones(self.X.shape[0], self.X.shape[1], dtype=torch.bool)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.mask[idx]


class FarmImageSequenceDataset(Dataset):
    """
    Each sample: a sequence of 12 monthly RGB images (resized to CNN_IMG_SIZE)
    for one farm, plus the class label.

    Images are resized with aspect-ratio-preserving padding (black).
    """

    def __init__(self, sample_meta: list[dict], target_size: int = CNN_IMG_SIZE):
        """
        Parameters
        ----------
        sample_meta : list of dicts with keys:
            class_label, location_id, farm_id, image_paths_by_month (dict month->path)
        target_size : square resize target
        """
        self.samples = sample_meta
        self.target_size = target_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        label = CLASS_TO_IDX[sample["class_label"]]
        imgs = []
        for m in range(1, NUM_MONTHS + 1):
            path = sample["image_paths_by_month"].get(m)
            if path is not None:
                img = self._load_and_resize(path)
            else:
                img = np.zeros((self.target_size, self.target_size, 3), dtype=np.float32)
            imgs.append(img)

        # (12, H, W, 3) -> (12, 3, H, W)
        imgs = np.stack(imgs)
        imgs = imgs.transpose(0, 3, 1, 2) / 255.0
        return torch.tensor(imgs, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

    def _load_and_resize(self, path: str) -> np.ndarray:
        from PIL import Image

        img = Image.open(RAW_DATA_DIR / path).convert("RGB")
        w, h = img.size
        scale = self.target_size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.BILINEAR)

        padded = np.zeros((self.target_size, self.target_size, 3), dtype=np.float32)
        y_off = (self.target_size - new_h) // 2
        x_off = (self.target_size - new_w) // 2
        padded[y_off:y_off + new_h, x_off:x_off + new_w] = np.array(img, dtype=np.float32)
        return padded


def build_image_sequence_samples(meta: pd.DataFrame) -> list[dict]:
    """
    Build per-farm sample dicts from metadata for FarmImageSequenceDataset.
    Only uses known (non-unknown) images.
    """
    known = meta[~meta["is_unknown"]]
    groups = known.groupby(["class_label", "location_id", "farm_id"])

    samples = []
    for (cls, loc, fid), grp in groups:
        # For multi-year farms, keep the most recent year's images for each month
        by_month: dict[int, str] = {}
        for _, row in grp.sort_values("year").iterrows():
            by_month[row["month"]] = row["image_path"]

        samples.append({
            "class_label": cls,
            "location_id": loc,
            "farm_id": fid,
            "image_paths_by_month": by_month,
        })

    return samples
