"""
Shared utilities: reproducibility, splitting, and metric helpers.
"""

import random
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import N_FOLDS, RANDOM_SEED


# ── Reproducibility ────────────────────────────────────────────────────────────

def seed_everything(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ── Location-grouped stratified K-fold ─────────────────────────────────────────

def location_grouped_kfold(
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int = N_FOLDS,
    seed: int = RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Split *samples* so that all samples sharing a group (location_id) stay in
    the same fold, stratified by label as well as possible.

    Parameters
    ----------
    labels  : 1-D array of integer class labels, one per sample.
    groups  : 1-D array of group ids (location_id strings), one per sample.
    n_splits: number of folds.
    seed    : random state.

    Returns
    -------
    List of (train_indices, test_indices) tuples.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.zeros(len(labels)), labels, groups))
    return folds


def print_fold_summary(
    labels: np.ndarray,
    groups: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    class_names: list[str],
) -> None:
    for i, (train_idx, test_idx) in enumerate(folds):
        train_counts = Counter(labels[train_idx])
        test_counts = Counter(labels[test_idx])
        train_locs = len(set(groups[train_idx]))
        test_locs = len(set(groups[test_idx]))
        overlap = set(groups[train_idx]) & set(groups[test_idx])
        print(f"Fold {i}: train={len(train_idx)} ({train_locs} locs)  "
              f"test={len(test_idx)} ({test_locs} locs)  "
              f"location overlap={len(overlap)}")
        for c_idx, c_name in enumerate(class_names):
            print(f"    {c_name:20s}  train={train_counts.get(c_idx, 0):5d}  "
                  f"test={test_counts.get(c_idx, 0):5d}")


# ── Class weights ──────────────────────────────────────────────────────────────

def compute_class_weights(labels: np.ndarray) -> np.ndarray:
    """Inverse-frequency weights normalised so they sum to num_classes."""
    counts = np.bincount(labels)
    weights = 1.0 / counts
    weights = weights / weights.sum() * len(counts)
    return weights
