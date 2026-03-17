"""
Leakage diagnostics: train classifiers on geometry-only and size-only features
to verify the main model isn't exploiting mask shape or image dimensions.

Four baselines:
    1. mask-only   — non-black count, coverage ratio, w, h, aspect, area
    2. size-only   — w, h, area, perimeter estimate
    3. color-only  — global mean R, G, B averaged across all months
    4. eroded-mask — full feature pipeline but with 2px mask erosion
"""

import pickle
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
from sklearn.ensemble import HistGradientBoostingClassifier

from config import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DATA_DIR,
    FEATURES_PKL,
    HISTGBM_LEARNING_RATE,
    HISTGBM_MAX_DEPTH,
    HISTGBM_MAX_ITER,
    METADATA_CSV,
    NUM_MONTHS,
    RAW_DATA_DIR,
    RANDOM_SEED,
    BLACK_THRESHOLD,
)
from evaluate import (
    aggregate_cv_predictions,
    compute_metrics,
    ensure_results_dir,
    per_fold_summary,
    plot_confusion_matrix,
    print_metrics,
    save_results,
)
from features import extract_image_features, feature_names_per_month
from utils import compute_class_weights, location_grouped_kfold, seed_everything


def _train_eval_hgbm(X, y, locations, tag: str) -> dict:
    """Run grouped CV with HistGBM and return aggregated metrics."""
    folds = location_grouped_kfold(y, locations)
    cw = compute_class_weights(y)
    sample_weight = cw[y]

    all_true, all_pred = [], []
    fold_metrics = []

    for i, (tr, te) in enumerate(folds):
        clf = HistGradientBoostingClassifier(
            max_iter=HISTGBM_MAX_ITER,
            max_depth=HISTGBM_MAX_DEPTH,
            learning_rate=HISTGBM_LEARNING_RATE,
            random_state=RANDOM_SEED,
            class_weight="balanced",
        )
        clf.fit(X[tr], y[tr], sample_weight=sample_weight[tr])
        preds = clf.predict(X[te])
        all_true.append(y[te])
        all_pred.append(preds)
        fold_metrics.append(compute_metrics(y[te], preds))

    overall = aggregate_cv_predictions(all_true, all_pred)
    fold_summary = per_fold_summary(fold_metrics)

    print_metrics(overall, title=f"Leakage check: {tag}")
    print(f"  CV mean macro F1: {fold_summary['macro_f1_mean']:.4f} "
          f"± {fold_summary['macro_f1_std']:.4f}")

    out_dir = ensure_results_dir("leakage")
    plot_confusion_matrix(
        np.concatenate(all_true), np.concatenate(all_pred),
        save_path=out_dir / f"cm_{tag}.png",
        title=f"Leakage: {tag}",
    )
    return {"overall": overall, "fold_summary": fold_summary}


# ── 1. Mask-only baseline ─────────────────────────────────────────────────────

def mask_only_features(farm_data: dict) -> np.ndarray:
    w = farm_data["img_widths"].astype(np.float32)
    h = farm_data["img_heights"].astype(np.float32)
    area = w * h

    # Coverage ratio is already in seq_features — grab month-averaged coverage
    seq = farm_data["seq_features"]  # (N, 12, F)
    feat_names = farm_data["feature_names_month"]
    cov_idx = feat_names.index("coverage_ratio")
    avg_coverage = np.nanmean(seq[:, :, cov_idx], axis=1)

    nonblack_count = avg_coverage * area
    aspect = w / h.clip(min=1)

    return np.column_stack([nonblack_count, avg_coverage, w, h, aspect, area])


# ── 2. Size-only baseline ─────────────────────────────────────────────────────

def size_only_features(farm_data: dict) -> np.ndarray:
    w = farm_data["img_widths"].astype(np.float32)
    h = farm_data["img_heights"].astype(np.float32)
    area = w * h
    perim = 2 * (w + h)
    return np.column_stack([w, h, area, perim])


# ── 3. Color-summary-only baseline ────────────────────────────────────────────

def color_summary_features(farm_data: dict) -> np.ndarray:
    seq = farm_data["seq_features"]  # (N, 12, F)
    feat_names = farm_data["feature_names_month"]
    r_idx = feat_names.index("R_mean")
    g_idx = feat_names.index("G_mean")
    b_idx = feat_names.index("B_mean")
    global_r = np.nanmean(seq[:, :, r_idx], axis=1)
    global_g = np.nanmean(seq[:, :, g_idx], axis=1)
    global_b = np.nanmean(seq[:, :, b_idx], axis=1)
    return np.column_stack([global_r, global_g, global_b])


# ── 4. Eroded-mask features ───────────────────────────────────────────────────

def extract_eroded_features(meta: pd.DataFrame, erosion_px: int = 2) -> dict:
    """
    Re-extract features from eroded masks to check boundary dependence.
    Only processes known images, then aggregates like features.py.
    """
    from PIL import Image as PILImage

    feat_names = feature_names_per_month()
    F = len(feat_names)
    known = meta[~meta["is_unknown"]].copy()

    struct = np.ones((2 * erosion_px + 1, 2 * erosion_px + 1), dtype=bool)
    feat_matrix = np.empty((len(known), F), dtype=np.float32)

    for i, (_, row) in enumerate(known.iterrows()):
        if i % 5000 == 0:
            print(f"  eroded extraction {i:,}/{len(known):,} …")
        img = np.array(PILImage.open(RAW_DATA_DIR / row["image_path"]), dtype=np.float32)
        mask = np.any(img > BLACK_THRESHOLD, axis=-1)

        eroded_mask = binary_erosion(mask, structure=struct)
        if eroded_mask.sum() < 3:
            eroded_mask = mask

        eroded_img = img.copy()
        eroded_img[~eroded_mask] = 0.0
        # Write temporarily and extract (reuse existing function via temp path)
        # Actually, faster to inline the extraction with eroded image
        feat_matrix[i] = _extract_from_array(eroded_img, eroded_mask, feat_names)

    known_feats = pd.DataFrame(feat_matrix, columns=feat_names, index=known.index)

    # Aggregate to farms (same logic as features.py)
    groups = known.groupby(["class_label", "location_id", "farm_id"])
    labels, locations, seq_list = [], [], []
    for (cls, loc, fid), grp in groups:
        labels.append(CLASS_TO_IDX[cls])
        locations.append(loc)
        monthly = np.full((NUM_MONTHS, F), np.nan, dtype=np.float32)
        for month_num in range(1, NUM_MONTHS + 1):
            rows = grp[grp["month"] == month_num]
            if len(rows) > 0:
                monthly[month_num - 1] = known_feats.loc[rows.index].values.mean(axis=0)
        seq_list.append(monthly)

    seq = np.stack(seq_list)
    for i in range(seq.shape[0]):
        df_tmp = pd.DataFrame(seq[i])
        df_tmp = df_tmp.ffill().bfill().fillna(0.0)
        seq[i] = df_tmp.values

    flat_monthly = seq.reshape(seq.shape[0], -1)
    t_mean = seq.mean(axis=1)
    t_std = seq.std(axis=1)
    t_range = seq.max(axis=1) - seq.min(axis=1)
    x_t = np.arange(NUM_MONTHS, dtype=np.float32)
    x_c = x_t - x_t.mean()
    denom = (x_c ** 2).sum()
    t_slope = np.einsum("ntf,t->nf", seq - seq.mean(axis=1, keepdims=True), x_c) / denom
    flat_all = np.concatenate([flat_monthly, t_mean, t_std, t_range, t_slope], axis=1)

    return {
        "flat_features": flat_all.astype(np.float32),
        "labels": np.array(labels, dtype=np.int64),
        "locations": np.array(locations),
    }


def _extract_from_array(img: np.ndarray, mask: np.ndarray, feat_names: list) -> np.ndarray:
    """Inline feature extraction from pre-masked array."""
    from scipy.ndimage import uniform_filter
    from config import HIST_BINS, PERCENTILES, TEXTURE_KERNEL

    n_nonblack = mask.sum()
    total_px = mask.size
    feats: list[float] = []

    if n_nonblack < 3:
        return np.zeros(len(feat_names), dtype=np.float32)

    pixels = img[mask]

    for ch in range(3):
        vals = pixels[:, ch]
        feats.append(vals.mean())
        feats.append(vals.std())
        feats.append(np.median(vals))
        feats.append(vals.min())
        feats.append(vals.max())
        for p in PERCENTILES:
            feats.append(np.percentile(vals, p))

    for ch in range(3):
        vals = pixels[:, ch]
        hist, _ = np.histogram(vals, bins=HIST_BINS, range=(0, 255))
        hist = hist.astype(np.float32) / n_nonblack
        feats.extend(hist.tolist())

    feats.append(n_nonblack / total_px)

    channel_sums = pixels.sum(axis=1).clip(min=1.0)
    feats.append((pixels[:, 0] / channel_sums).mean())
    feats.append((pixels[:, 1] / channel_sums).mean())

    for ch in range(3):
        chan = img[:, :, ch]
        local_mean = uniform_filter(chan, size=TEXTURE_KERNEL)
        local_sq_mean = uniform_filter(chan ** 2, size=TEXTURE_KERNEL)
        local_var = local_sq_mean - local_mean ** 2
        feats.append(local_var[mask].mean() if mask.sum() > 0 else 0.0)

    return np.array(feats, dtype=np.float32)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    seed_everything()

    print("Loading features …")
    with open(FEATURES_PKL, "rb") as f:
        farm_data = pickle.load(f)

    y = farm_data["labels"]
    locs = farm_data["locations"]

    results = {}

    # 1. Mask-only
    print("\n[1/4] Mask-only baseline …")
    X_mask = mask_only_features(farm_data)
    results["mask_only"] = _train_eval_hgbm(X_mask, y, locs, "mask_only")

    # 2. Size-only
    print("\n[2/4] Size-only baseline …")
    X_size = size_only_features(farm_data)
    results["size_only"] = _train_eval_hgbm(X_size, y, locs, "size_only")

    # 3. Color-summary-only
    print("\n[3/4] Color-summary-only baseline …")
    X_color = color_summary_features(farm_data)
    results["color_summary"] = _train_eval_hgbm(X_color, y, locs, "color_summary")

    # 4. Eroded-mask features (re-extracts from images — slowest)
    print("\n[4/4] Eroded-mask baseline …")
    meta = pd.read_csv(METADATA_CSV)
    eroded = extract_eroded_features(meta)
    results["eroded_mask"] = _train_eval_hgbm(
        eroded["flat_features"], eroded["labels"], eroded["locations"], "eroded_mask"
    )

    # Compare with full model baseline
    print("\n[REF] Full features (for comparison) …")
    X_full = farm_data["flat_features"]
    results["full_features"] = _train_eval_hgbm(X_full, y, locs, "full_features")

    # Summary
    print("\n" + "=" * 60)
    print("  LEAKAGE CHECK SUMMARY")
    print("=" * 60)
    for tag, res in results.items():
        f1 = res["overall"]["macro_f1"]
        print(f"  {tag:25s}  macro_f1 = {f1:.4f}")

    print("\nInterpretation:")
    mask_f1 = results["mask_only"]["overall"]["macro_f1"]
    size_f1 = results["size_only"]["overall"]["macro_f1"]
    full_f1 = results["full_features"]["overall"]["macro_f1"]
    eroded_f1 = results["eroded_mask"]["overall"]["macro_f1"]

    if mask_f1 > 0.45:
        print("  WARNING: mask-only F1 > 0.45 — geometry leakage likely!")
    else:
        print("  OK: mask-only F1 is low — geometry alone is not predictive.")

    if size_f1 > 0.45:
        print("  WARNING: size-only F1 > 0.45 — image dimensions leak class info!")
    else:
        print("  OK: size-only F1 is low — dimensions alone are not predictive.")

    if abs(full_f1 - eroded_f1) > 0.05:
        print(f"  NOTE: eroded-mask F1 differs from full by {abs(full_f1 - eroded_f1):.3f} "
              "— boundary pixels may carry important signal or leakage.")
    else:
        print("  OK: eroded-mask ≈ full — boundary pixels are not disproportionately important.")

    save_results(results, "leakage_checks", subdir="leakage")


if __name__ == "__main__":
    main()
