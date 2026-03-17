"""
Train and evaluate classical ML baselines on flat (concatenated monthly) features.

Models:
    1. Logistic Regression (L2, class-weighted)
    2. Random Forest (class-weighted)
    3. HistGradientBoosting (scikit-learn built-in)
    4. XGBoost (optional, if installed)

All evaluated via location-grouped stratified 5-fold CV.
"""

import pickle
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from config import (
    CLASS_NAMES,
    FEATURES_PKL,
    HISTGBM_LEARNING_RATE,
    HISTGBM_MAX_DEPTH,
    HISTGBM_MAX_ITER,
    RANDOM_SEED,
    RF_N_ESTIMATORS,
)
from evaluate import (
    aggregate_cv_predictions,
    compute_metrics,
    ensure_results_dir,
    metrics_by_size_quartile,
    per_fold_summary,
    plot_confusion_matrix,
    plot_feature_importance,
    print_metrics,
    save_results,
)
from utils import compute_class_weights, location_grouped_kfold, seed_everything


def _run_cv(clf_factory, X, y, locations, tag, feature_names=None,
            scale=False, areas=None):
    """Run grouped CV, print metrics, save artifacts."""
    folds = location_grouped_kfold(y, locations)
    cw = compute_class_weights(y)
    sample_weight = cw[y]

    all_true, all_pred, all_areas = [], [], []
    fold_metrics = []
    importances_accum = None

    for i, (tr, te) in enumerate(folds):
        X_tr, X_te = X[tr], X[te]

        if scale:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

        clf = clf_factory()
        fit_kw = {}
        if hasattr(clf, "fit") and "sample_weight" in clf.fit.__code__.co_varnames:
            fit_kw["sample_weight"] = sample_weight[tr]
        clf.fit(X_tr, y[tr], **fit_kw)

        preds = clf.predict(X_te)
        all_true.append(y[te])
        all_pred.append(preds)
        if areas is not None:
            all_areas.append(areas[te])
        fold_metrics.append(compute_metrics(y[te], preds))

        if hasattr(clf, "feature_importances_"):
            imp = clf.feature_importances_
            if importances_accum is None:
                importances_accum = np.zeros_like(imp)
            importances_accum += imp

    overall = aggregate_cv_predictions(all_true, all_pred)
    fold_summ = per_fold_summary(fold_metrics)

    print_metrics(overall, title=tag)
    print(f"  CV macro F1: {fold_summ['macro_f1_mean']:.4f} ± {fold_summ['macro_f1_std']:.4f}")

    out_dir = ensure_results_dir("baselines")
    plot_confusion_matrix(
        np.concatenate(all_true), np.concatenate(all_pred),
        save_path=out_dir / f"cm_{tag}.png", title=tag,
    )

    if importances_accum is not None and feature_names is not None:
        importances_accum /= len(folds)
        plot_feature_importance(
            importances_accum, feature_names, top_k=30,
            save_path=out_dir / f"importance_{tag}.png", title=f"{tag} importances",
        )

    result = {"overall": overall, "fold_summary": fold_summ}

    if areas is not None:
        size_metrics = metrics_by_size_quartile(
            np.concatenate(all_true), np.concatenate(all_pred), np.concatenate(all_areas),
        )
        result["by_size_quartile"] = size_metrics
        print(f"  Performance by farm area quartile:")
        for q, info in size_metrics.items():
            print(f"    {q}: n={info['n']}, macro_f1={info['macro_f1']:.4f}")

    save_results(result, tag, subdir="baselines")
    return result


def main() -> None:
    seed_everything()

    print("Loading features …")
    with open(FEATURES_PKL, "rb") as f:
        data = pickle.load(f)

    X = data["flat_features"]
    y = data["labels"]
    locs = data["locations"]
    feat_names = data["feature_names_flat"]
    areas = data["img_widths"].astype(float) * data["img_heights"].astype(float)

    # Replace any remaining NaN/inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")

    results = {}

    # 1. Logistic Regression
    print("\n[1/4] Logistic Regression …")
    results["logistic_regression"] = _run_cv(
        lambda: LogisticRegression(
            C=1.0, max_iter=2000, class_weight="balanced",
            solver="lbfgs", random_state=RANDOM_SEED,
        ),
        X, y, locs, "logistic_regression",
        feature_names=feat_names, scale=True, areas=areas,
    )

    # 2. Random Forest
    print("\n[2/4] Random Forest …")
    results["random_forest"] = _run_cv(
        lambda: RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS, class_weight="balanced",
            n_jobs=-1, random_state=RANDOM_SEED,
        ),
        X, y, locs, "random_forest",
        feature_names=feat_names, areas=areas,
    )

    # 3. HistGradientBoosting
    print("\n[3/4] HistGradientBoosting …")
    results["histgbm"] = _run_cv(
        lambda: HistGradientBoostingClassifier(
            max_iter=HISTGBM_MAX_ITER, max_depth=HISTGBM_MAX_DEPTH,
            learning_rate=HISTGBM_LEARNING_RATE,
            class_weight="balanced", random_state=RANDOM_SEED,
        ),
        X, y, locs, "histgbm",
        areas=areas,
    )

    # 4. XGBoost (optional)
    try:
        import xgboost as xgb

        print("\n[4/4] XGBoost …")
        n_classes = len(CLASS_NAMES)
        cw = compute_class_weights(y)
        sw = cw[y]

        results["xgboost"] = _run_cv(
            lambda: xgb.XGBClassifier(
                n_estimators=HISTGBM_MAX_ITER, max_depth=HISTGBM_MAX_DEPTH,
                learning_rate=HISTGBM_LEARNING_RATE,
                use_label_encoder=False, eval_metric="mlogloss",
                random_state=RANDOM_SEED,
            ),
            X, y, locs, "xgboost",
            feature_names=feat_names, areas=areas,
        )
    except ImportError:
        print("\n[4/4] XGBoost not installed — skipping.")

    # Summary
    print("\n" + "=" * 60)
    print("  BASELINE SUMMARY")
    print("=" * 60)
    for tag, res in results.items():
        f1_mean = res["fold_summary"]["macro_f1_mean"]
        f1_std = res["fold_summary"]["macro_f1_std"]
        print(f"  {tag:25s}  macro_f1 = {f1_mean:.4f} ± {f1_std:.4f}")


if __name__ == "__main__":
    main()
