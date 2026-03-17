"""
Feature extraction from masked satellite farm images.

Two stages:
    1. Per-image feature extraction  (extract_image_features)
    2. Temporal aggregation to per-farm vectors  (aggregate_to_farms)

Run as a script to generate data/features.pkl from data/metadata.csv.
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import uniform_filter

from config import (
    BLACK_THRESHOLD,
    CLASS_TO_IDX,
    DATA_DIR,
    FEATURES_PKL,
    HIST_BINS,
    METADATA_CSV,
    NUM_MONTHS,
    PERCENTILES,
    RAW_DATA_DIR,
    TEXTURE_KERNEL,
)

# ── Feature names (for interpretability) ──────────────────────────────────────

def _channel_stat_names() -> list[str]:
    stats = ["mean", "std", "median", "min", "max"] + [f"p{p}" for p in PERCENTILES]
    names = []
    for ch in ["R", "G", "B"]:
        for s in stats:
            names.append(f"{ch}_{s}")
    return names


def _channel_hist_names() -> list[str]:
    names = []
    for ch in ["R", "G", "B"]:
        for b in range(HIST_BINS):
            names.append(f"{ch}_hist{b}")
    return names


def feature_names_per_month() -> list[str]:
    names = _channel_stat_names()
    names += _channel_hist_names()
    names.append("coverage_ratio")
    names += ["ratio_R", "ratio_G"]
    names += ["texture_R", "texture_G", "texture_B"]
    return names


# ── Per-image extraction ──────────────────────────────────────────────────────

def extract_image_features(img_path: str | Path) -> np.ndarray:
    """
    Extract a fixed-length feature vector from a single masked RGB .tif.

    Returns
    -------
    1-D float32 array of length FEATURES_PER_MONTH (57).
    """
    img = np.array(Image.open(img_path), dtype=np.float32)  # (H, W, 3)

    mask = np.any(img > BLACK_THRESHOLD, axis=-1)  # True where non-black
    n_nonblack = mask.sum()
    total_px = mask.size

    feats: list[float] = []

    if n_nonblack < 3:
        # Degenerate image: return zeros
        return np.zeros(len(feature_names_per_month()), dtype=np.float32)

    pixels = img[mask]  # (N, 3)

    # Per-channel statistics
    for ch in range(3):
        vals = pixels[:, ch]
        feats.append(vals.mean())
        feats.append(vals.std())
        feats.append(np.median(vals))
        feats.append(vals.min())
        feats.append(vals.max())
        for p in PERCENTILES:
            feats.append(np.percentile(vals, p))

    # Per-channel histograms (normalised)
    for ch in range(3):
        vals = pixels[:, ch]
        hist, _ = np.histogram(vals, bins=HIST_BINS, range=(0, 255))
        hist = hist.astype(np.float32) / n_nonblack
        feats.extend(hist.tolist())

    # Coverage ratio
    feats.append(n_nonblack / total_px)

    # Color ratios (avoid division by zero)
    channel_sums = pixels.sum(axis=1).clip(min=1.0)
    feats.append((pixels[:, 0] / channel_sums).mean())  # R ratio
    feats.append((pixels[:, 1] / channel_sums).mean())  # G ratio

    # Simple texture: mean local variance per channel
    for ch in range(3):
        chan = img[:, :, ch]
        local_mean = uniform_filter(chan, size=TEXTURE_KERNEL)
        local_sq_mean = uniform_filter(chan ** 2, size=TEXTURE_KERNEL)
        local_var = local_sq_mean - local_mean ** 2
        if mask.sum() > 0:
            feats.append(local_var[mask].mean())
        else:
            feats.append(0.0)

    return np.array(feats, dtype=np.float32)


# ── Batch extraction ──────────────────────────────────────────────────────────

def extract_all_features(meta: pd.DataFrame) -> pd.DataFrame:
    """
    Extract features for every image row in the metadata DataFrame.
    Returns a DataFrame with the same index and one column per feature.
    """
    feat_names = feature_names_per_month()
    n = len(meta)
    matrix = np.empty((n, len(feat_names)), dtype=np.float32)

    for i, (_, row) in enumerate(meta.iterrows()):
        if i % 5000 == 0:
            print(f"  extracting {i:,}/{n:,} …")
        path = RAW_DATA_DIR / row["image_path"]
        matrix[i] = extract_image_features(path)

    return pd.DataFrame(matrix, columns=feat_names, index=meta.index)


# ── Temporal aggregation ──────────────────────────────────────────────────────

def aggregate_to_farms(
    meta: pd.DataFrame,
    img_feats: pd.DataFrame,
) -> dict:
    """
    Aggregate per-image features into per-farm representations.

    Returns a dict with keys:
        sample_ids   : list of (class_label, location_id, farm_id)
        labels       : int array  (n_samples,)
        locations    : str array  (n_samples,)  — for grouped splitting
        flat_features: float array (n_samples, 12*F + 4*F)
        seq_features : float array (n_samples, 12, F) — for GRU
        feature_names_flat : list of str
        feature_names_month: list of str
        img_widths   : int array
        img_heights  : int array
    """
    feat_names = feature_names_per_month()
    F = len(feat_names)

    known = meta[~meta["is_unknown"]].copy()
    known = known.join(img_feats, how="left")

    groups = known.groupby(["class_label", "location_id", "farm_id"])

    sample_ids = []
    labels = []
    locations = []
    seq_list = []
    widths = []
    heights = []

    for (cls, loc, fid), grp in groups:
        sample_ids.append((cls, loc, fid))
        labels.append(CLASS_TO_IDX[cls])
        locations.append(loc)
        widths.append(grp["img_width"].iloc[0])
        heights.append(grp["img_height"].iloc[0])

        # Build 12-month aligned matrix by averaging across years per calendar month
        monthly = np.full((NUM_MONTHS, F), np.nan, dtype=np.float32)
        for month_num in range(1, NUM_MONTHS + 1):
            month_rows = grp[grp["month"] == month_num]
            if len(month_rows) > 0:
                monthly[month_num - 1] = month_rows[feat_names].values.mean(axis=0)

        seq_list.append(monthly)

    seq_array = np.stack(seq_list)  # (N, 12, F)

    # Impute missing months with forward-fill then backward-fill along time
    for i in range(seq_array.shape[0]):
        df_tmp = pd.DataFrame(seq_array[i])
        df_tmp = df_tmp.ffill().bfill()
        if df_tmp.isna().any().any():
            df_tmp = df_tmp.fillna(0.0)
        seq_array[i] = df_tmp.values

    # Flat representation: concatenate months + temporal summary stats
    flat_monthly = seq_array.reshape(seq_array.shape[0], -1)  # (N, 12*F)

    # Temporal summaries: mean, std, range, linear slope across 12 months per feature
    t_mean = seq_array.mean(axis=1)
    t_std = seq_array.std(axis=1)
    t_range = seq_array.max(axis=1) - seq_array.min(axis=1)

    x_t = np.arange(NUM_MONTHS, dtype=np.float32)
    x_t_centered = x_t - x_t.mean()
    denom = (x_t_centered ** 2).sum()
    t_slope = np.einsum("ntf,t->nf", seq_array - seq_array.mean(axis=1, keepdims=True), x_t_centered) / denom

    temporal_summary = np.concatenate([t_mean, t_std, t_range, t_slope], axis=1)
    flat_all = np.concatenate([flat_monthly, temporal_summary], axis=1)

    # Build flat feature names
    flat_names = []
    for m in range(1, 13):
        for fn in feat_names:
            flat_names.append(f"m{m:02d}_{fn}")
    for prefix in ["tmean", "tstd", "trange", "tslope"]:
        for fn in feat_names:
            flat_names.append(f"{prefix}_{fn}")

    return {
        "sample_ids": sample_ids,
        "labels": np.array(labels, dtype=np.int64),
        "locations": np.array(locations),
        "flat_features": flat_all.astype(np.float32),
        "seq_features": seq_array,
        "feature_names_flat": flat_names,
        "feature_names_month": feat_names,
        "img_widths": np.array(widths),
        "img_heights": np.array(heights),
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Loading metadata …")
    meta = pd.read_csv(METADATA_CSV)
    print(f"  {len(meta):,} image rows")

    print("Extracting per-image features …")
    img_feats = extract_all_features(meta)

    print("Aggregating to per-farm representations …")
    farm_data = aggregate_to_farms(meta, img_feats)

    n = len(farm_data["labels"])
    flat_dim = farm_data["flat_features"].shape[1]
    seq_shape = farm_data["seq_features"].shape
    print(f"  {n:,} farm samples")
    print(f"  flat features: {flat_dim}")
    print(f"  sequence shape: {seq_shape}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(FEATURES_PKL, "wb") as f:
        pickle.dump(farm_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved → {FEATURES_PKL}")


if __name__ == "__main__":
    main()
