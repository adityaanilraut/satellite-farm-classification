"""
Evaluation utilities: metrics, confusion matrices, feature importance, and
performance stratified by farm size.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from config import CLASS_NAMES, RESULTS_DIR


def ensure_results_dir(subdir: str = "") -> Path:
    d = RESULTS_DIR / subdir if subdir else RESULTS_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── Core metrics ───────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class": classification_report(
            y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
    }


def print_metrics(metrics: dict, title: str = "") -> None:
    if title:
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  Macro F1 : {metrics['macro_f1']:.4f}")
    print(f"  Per-class:")
    for cls in CLASS_NAMES:
        info = metrics["per_class"].get(cls, {})
        print(f"    {cls:20s}  P={info.get('precision',0):.3f}  "
              f"R={info.get('recall',0):.3f}  F1={info.get('f1-score',0):.3f}  "
              f"n={info.get('support',0):.0f}")


# ── Cross-validation aggregator ────────────────────────────────────────────────

def aggregate_cv_predictions(
    all_y_true: list[np.ndarray],
    all_y_pred: list[np.ndarray],
) -> dict:
    """Concatenate fold predictions and compute overall metrics."""
    y_true = np.concatenate(all_y_true)
    y_pred = np.concatenate(all_y_pred)
    return compute_metrics(y_true, y_pred)


def per_fold_summary(fold_metrics: list[dict]) -> dict:
    accs = [m["accuracy"] for m in fold_metrics]
    f1s = [m["macro_f1"] for m in fold_metrics]
    return {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s)),
    }


# ── Confusion matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path | str | None = None,
    title: str = "Confusion Matrix",
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(CLASS_NAMES))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(CLASS_NAMES)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved confusion matrix → {save_path}")
    plt.close()


# ── Feature importance ─────────────────────────────────────────────────────────

def plot_feature_importance(
    importances: np.ndarray,
    feature_names: list[str],
    top_k: int = 30,
    save_path: Path | str | None = None,
    title: str = "Feature Importances",
) -> None:
    idx = np.argsort(importances)[::-1][:top_k]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(top_k), importances[idx][::-1])
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([feature_names[i] for i in idx][::-1], fontsize=8)
    ax.set_xlabel("Importance")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved feature importance → {save_path}")
    plt.close()


# ── Performance by farm size ───────────────────────────────────────────────────

def metrics_by_size_quartile(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    areas: np.ndarray,
) -> dict:
    """Report macro F1 per area quartile to check size bias."""
    quartiles = np.percentile(areas, [25, 50, 75])
    bins = np.digitize(areas, quartiles)
    results = {}
    labels = ["Q1 (smallest)", "Q2", "Q3", "Q4 (largest)"]
    for q in range(4):
        mask = bins == q
        if mask.sum() == 0:
            continue
        f1 = f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)
        results[labels[q]] = {"n": int(mask.sum()), "macro_f1": float(f1)}
    return results


def save_results(results: dict, name: str, subdir: str = "") -> None:
    d = ensure_results_dir(subdir)
    path = d / f"{name}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Saved results → {path}")
