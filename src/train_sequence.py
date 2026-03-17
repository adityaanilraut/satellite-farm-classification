"""
Train and evaluate temporal sequence models (GRU, 1D-CNN) on monthly feature
vectors with location-grouped cross-validation.

Also supports the optional CNN+GRU on raw images when --mode=cnn_gru.
"""

import argparse
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from config import (
    CLASS_NAMES,
    FEATURES_PKL,
    METADATA_CSV,
    NUM_CLASSES,
    RANDOM_SEED,
    SEQ_BATCH_SIZE,
    SEQ_DROPOUT,
    SEQ_EPOCHS,
    SEQ_HIDDEN,
    SEQ_LAYERS,
    SEQ_LR,
    SEQ_PATIENCE,
    SEQ_WEIGHT_DECAY,
)
from datasets import FarmSequenceDataset, FarmImageSequenceDataset, build_image_sequence_samples
from evaluate import (
    aggregate_cv_predictions,
    compute_metrics,
    ensure_results_dir,
    metrics_by_size_quartile,
    per_fold_summary,
    plot_confusion_matrix,
    print_metrics,
    save_results,
)
from models import CNNGRUClassifier, Conv1DClassifier, GRUClassifier
from utils import compute_class_weights, location_grouped_kfold, seed_everything


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, n = 0.0, 0
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        mask = batch[2].to(device) if len(batch) > 2 else None
        optimizer.zero_grad()
        logits = model(x, mask)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        n += y.size(0)
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    all_preds, all_true = [], []
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        mask = batch[2].to(device) if len(batch) > 2 else None
        logits = model(x, mask)
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.append(preds)
        all_true.append(y.cpu().numpy())
    return np.concatenate(all_true), np.concatenate(all_preds)


def train_with_early_stopping(
    model, train_loader, val_loader, class_weights, device,
    lr=SEQ_LR, weight_decay=SEQ_WEIGHT_DECAY,
    epochs=SEQ_EPOCHS, patience=SEQ_PATIENCE,
):
    """Train with early stopping on validation macro F1."""
    cw_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=cw_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6,
    )

    best_f1 = -1.0
    best_state = None
    wait = 0

    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        y_true, y_pred = evaluate_model(model, val_loader, device)
        from sklearn.metrics import f1_score
        val_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        scheduler.step(val_f1)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if epoch % 10 == 0 or wait == 0:
            print(f"    epoch {epoch:3d}  loss={loss:.4f}  val_f1={val_f1:.4f}  "
                  f"best={best_f1:.4f}  patience={wait}/{patience}")

        if wait >= patience:
            print(f"    Early stop at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_f1


# ── Feature-based sequence CV ─────────────────────────────────────────────────

def run_sequence_cv(model_type: str = "gru"):
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading features …")
    with open(FEATURES_PKL, "rb") as f:
        data = pickle.load(f)

    seq = data["seq_features"]         # (N, 12, F)
    y = data["labels"]
    locs = data["locations"]
    areas = data["img_widths"].astype(float) * data["img_heights"].astype(float)
    input_dim = seq.shape[-1]

    cw = compute_class_weights(y)
    folds = location_grouped_kfold(y, locs)

    all_true, all_pred, all_areas = [], [], []
    fold_metrics = []

    for fold_i, (train_idx, test_idx) in enumerate(folds):
        print(f"\n--- Fold {fold_i + 1}/{len(folds)} ---")

        # Split train into train/val (80/20 within fold, by location)
        train_locs = locs[train_idx]
        train_labels = y[train_idx]
        unique_locs = np.unique(train_locs)
        rng = np.random.RandomState(RANDOM_SEED + fold_i)
        rng.shuffle(unique_locs)
        val_split = int(0.2 * len(unique_locs))
        val_locs_set = set(unique_locs[:val_split])
        is_val = np.array([l in val_locs_set for l in train_locs])

        actual_train = train_idx[~is_val]
        actual_val = train_idx[is_val]

        ds_full = FarmSequenceDataset(seq, y)
        train_loader = DataLoader(Subset(ds_full, actual_train),
                                  batch_size=SEQ_BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(Subset(ds_full, actual_val),
                                batch_size=SEQ_BATCH_SIZE)
        test_loader = DataLoader(Subset(ds_full, test_idx),
                                 batch_size=SEQ_BATCH_SIZE)

        if model_type == "gru":
            model = GRUClassifier(input_dim).to(device)
        elif model_type == "conv1d":
            model = Conv1DClassifier(input_dim).to(device)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        best_f1 = train_with_early_stopping(model, train_loader, val_loader, cw, device)
        print(f"  Best val F1: {best_f1:.4f}")

        y_true, y_pred = evaluate_model(model, test_loader, device)
        all_true.append(y_true)
        all_pred.append(y_pred)
        all_areas.append(areas[test_idx])
        fold_metrics.append(compute_metrics(y_true, y_pred))

    tag = f"sequence_{model_type}"
    overall = aggregate_cv_predictions(all_true, all_pred)
    fold_summ = per_fold_summary(fold_metrics)

    print_metrics(overall, title=tag)
    print(f"  CV macro F1: {fold_summ['macro_f1_mean']:.4f} ± {fold_summ['macro_f1_std']:.4f}")

    out_dir = ensure_results_dir("sequence")
    plot_confusion_matrix(
        np.concatenate(all_true), np.concatenate(all_pred),
        save_path=out_dir / f"cm_{tag}.png", title=tag,
    )

    size_metrics = metrics_by_size_quartile(
        np.concatenate(all_true), np.concatenate(all_pred), np.concatenate(all_areas),
    )
    print("  Performance by farm area quartile:")
    for q, info in size_metrics.items():
        print(f"    {q}: n={info['n']}, macro_f1={info['macro_f1']:.4f}")

    result = {"overall": overall, "fold_summary": fold_summ, "by_size_quartile": size_metrics}
    save_results(result, tag, subdir="sequence")


# ── CNN+GRU image-based CV ─────────────────────────────────────────────────────

def run_cnn_gru_cv():
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading metadata …")
    meta = pd.read_csv(METADATA_CSV)
    samples = build_image_sequence_samples(meta)

    labels_arr = np.array([CLASS_TO_IDX[s["class_label"]] for s in samples])
    locs_arr = np.array([s["location_id"] for s in samples])
    areas_arr = np.zeros(len(samples))  # approximate from location name
    for i, s in enumerate(samples):
        parts = s["location_id"].split("_")
        if len(parts) == 2:
            try:
                areas_arr[i] = float(parts[0]) * float(parts[1])
            except ValueError:
                pass

    cw = compute_class_weights(labels_arr)
    folds = location_grouped_kfold(labels_arr, locs_arr)

    ds_full = FarmImageSequenceDataset(samples)

    all_true, all_pred, all_areas = [], [], []
    fold_metrics = []

    for fold_i, (train_idx, test_idx) in enumerate(folds):
        print(f"\n--- Fold {fold_i + 1}/{len(folds)} ---")

        train_locs = locs_arr[train_idx]
        unique_locs = np.unique(train_locs)
        rng = np.random.RandomState(RANDOM_SEED + fold_i)
        rng.shuffle(unique_locs)
        val_split = int(0.2 * len(unique_locs))
        val_locs_set = set(unique_locs[:val_split])
        is_val = np.array([l in val_locs_set for l in train_locs])

        actual_train = train_idx[~is_val]
        actual_val = train_idx[is_val]

        train_loader = DataLoader(Subset(ds_full, actual_train),
                                  batch_size=16, shuffle=True, num_workers=0)
        val_loader = DataLoader(Subset(ds_full, actual_val),
                                batch_size=16, num_workers=0)
        test_loader = DataLoader(Subset(ds_full, test_idx),
                                 batch_size=16, num_workers=0)

        model = CNNGRUClassifier().to(device)
        best_f1 = train_with_early_stopping(
            model, train_loader, val_loader, cw, device,
            lr=5e-4, epochs=80, patience=10,
        )
        print(f"  Best val F1: {best_f1:.4f}")

        y_true, y_pred = evaluate_model(model, test_loader, device)
        all_true.append(y_true)
        all_pred.append(y_pred)
        all_areas.append(areas_arr[test_idx])
        fold_metrics.append(compute_metrics(y_true, y_pred))

    tag = "cnn_gru"
    overall = aggregate_cv_predictions(all_true, all_pred)
    fold_summ = per_fold_summary(fold_metrics)

    print_metrics(overall, title=tag)
    print(f"  CV macro F1: {fold_summ['macro_f1_mean']:.4f} ± {fold_summ['macro_f1_std']:.4f}")

    out_dir = ensure_results_dir("cnn_gru")
    plot_confusion_matrix(
        np.concatenate(all_true), np.concatenate(all_pred),
        save_path=out_dir / f"cm_{tag}.png", title=tag,
    )

    result = {"overall": overall, "fold_summary": fold_summ}
    save_results(result, tag, subdir="cnn_gru")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train temporal sequence models")
    parser.add_argument("--mode", choices=["gru", "conv1d", "cnn_gru", "all"],
                        default="all", help="Which model(s) to train")
    args = parser.parse_args()

    if args.mode in ("gru", "all"):
        print("\n" + "=" * 60)
        print("  Training GRU on monthly feature sequences")
        print("=" * 60)
        run_sequence_cv("gru")

    if args.mode in ("conv1d", "all"):
        print("\n" + "=" * 60)
        print("  Training 1D-CNN on monthly feature sequences")
        print("=" * 60)
        run_sequence_cv("conv1d")

    if args.mode in ("cnn_gru", "all"):
        print("\n" + "=" * 60)
        print("  Training CNN+GRU on monthly image sequences")
        print("=" * 60)
        print("  WARNING: This is slow and may overfit to geometry.")
        print("  Only run after validating feature-based models.")
        run_cnn_gru_cv()


if __name__ == "__main__":
    main()
