from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score
)
from sklearn.base import clone


@dataclass
class TrainResult:
    pipeline: Pipeline
    metrics: Dict[str, float]
    oof: np.ndarray  # Out-of-fold predicted probabilities


def make_classifier(cfg: Dict[str, Any]):
    """Return a classifier instance based on config."""
    model_type = cfg["model"]["type"]

    if model_type == "logreg":
        return LogisticRegression(
            C=cfg["model"]["logreg"].get("C", 1.0),
            max_iter=cfg["model"]["logreg"].get("max_iter", 2000),
            class_weight="balanced",
            solver="lbfgs"
        )
    elif model_type == "gb":
        return GradientBoostingClassifier(
            n_estimators=cfg["model"]["gb"].get("n_estimators", 300),
            learning_rate=cfg["model"]["gb"].get("learning_rate", 0.05),
            max_depth=cfg["model"]["gb"].get("max_depth", 3)
        )
    else:
        raise ValueError(f"❌ Unknown model type: {model_type}")


def _find_best_threshold(y_true, y_prob, metric="f1"):
    """Find best threshold for given metric."""
    best_thr, best_score = 0.5, -1
    for thr in np.linspace(0, 1, 101):
        preds = (y_prob >= thr).astype(int)
        if metric == "f1":
            score = f1_score(y_true, preds)
        elif metric == "acc":
            score = accuracy_score(y_true, preds)
        else:
            raise ValueError(f"Unsupported metric: {metric}")
        if score > best_score:
            best_thr, best_score = thr, score
    return best_thr, best_score


def train(X, y, groups, cfg, cv):
    """Train model using cross-validation and return metrics."""
    clf = make_classifier(cfg)
    pipeline = Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    oof = np.zeros(len(y), dtype=float)

    # Cross-validation loop
    for train_idx, valid_idx in cv.split(X, y, groups):
        model_fold = clone(pipeline)
        model_fold.fit(X[train_idx], y.iloc[train_idx])
        oof[valid_idx] = model_fold.predict_proba(X[valid_idx])[:, 1]

    # Compute metrics
    roc_auc = roc_auc_score(y, oof)
    pr_auc = average_precision_score(y, oof)
    best_thr_f1, best_f1 = _find_best_threshold(y, oof, metric="f1")
    best_thr_acc, best_acc = _find_best_threshold(y, oof, metric="acc")

    metrics = {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "f1_opt": float(best_f1),
        "acc_opt": float(best_acc),
        "optimal_threshold": float(best_thr_f1)
    }

    # Train final model on all data
    pipeline.fit(X, y)

    return TrainResult(pipeline=pipeline, metrics=metrics, oof=oof)
