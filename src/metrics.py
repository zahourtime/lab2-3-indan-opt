"""
ML quality, calibration, and uncertainty metrics (Participant 1).

Evaluates manual InDan baseline, unconstrained solutions, and Participant 2's
constrained solutions with identical metrics and 95% bootstrap confidence intervals.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .problem import LogisticScoringProblem, softplus


def log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(np.asarray(y_prob, dtype=float), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    return float(np.mean((p - y) ** 2))


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    y = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    return {
        "tn": int(np.sum((y == 0) & (yp == 0))),
        "fp": int(np.sum((y == 0) & (yp == 1))),
        "fn": int(np.sum((y == 1) & (yp == 0))),
        "tp": int(np.sum((y == 1) & (yp == 1))),
    }


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    yp = (p >= threshold).astype(int)
    cm = confusion_counts(y, yp)
    tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]

    acc = (tp + tn) / max(1, len(y))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    auc = roc_auc(y, p)
    ll = log_loss(y, p)
    br = brier_score(y, p)

    return {
        "log_loss": float(ll),
        "brier": float(br),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(auc),
        "confusion_matrix": cm,
    }


def roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (handles ties cleanly)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=float)
    p_sorted = p[order]
    i = 0
    while i < len(p_sorted):
        j = i
        while j + 1 < len(p_sorted) and p_sorted[j + 1] == p_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1

    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 5,
) -> dict[str, Any]:
    """Equal-width reliability diagram bins + Expected Calibration Error (ECE)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_p = float(np.mean(p[mask]))
            frac_pos = float(np.mean(y[mask]))
            ece += (cnt / len(y)) * abs(frac_pos - mean_p)
            bins.append({
                "bin": f"[{lo:.1f}, {hi:.1f}]",
                "count": cnt,
                "mean_pred": mean_p,
                "frac_pos": frac_pos,
            })
    return {"ece": float(ece), "bins": bins}


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """95% bootstrap confidence intervals for log_loss, brier, f1, and roc_auc."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    n = len(y)

    stats: dict[str, list[float]] = {"log_loss": [], "brier": [], "f1": [], "roc_auc": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, pb = y[idx], p[idx]
        if len(np.unique(yb)) < 2:
            continue
        m = classification_metrics(yb, pb)
        stats["log_loss"].append(m["log_loss"])
        stats["brier"].append(m["brier"])
        stats["f1"].append(m["f1"])
        stats["roc_auc"].append(m["roc_auc"])

    cis = {}
    for k, vals in stats.items():
        if vals:
            cis[k] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
        else:
            cis[k] = (float("nan"), float("nan"))
    return cis


def evaluate_theta(
    label: str,
    theta: np.ndarray,
    problem: LogisticScoringProblem,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_real: np.ndarray | None = None,
    y_real: np.ndarray | None = None,
) -> dict[str, Any]:
    """Full evaluation package for any parameter vector theta."""
    p_train = problem.predict_proba(X_train, theta)
    p_test = problem.predict_proba(X_test, theta)
    eq_v, ineq_v = problem.constraint_violations(theta)

    res: dict[str, Any] = {
        "label": label,
        "theta": np.asarray(theta, dtype=float).tolist(),
        "eq_violation": eq_v,
        "ineq_violation": ineq_v,
        "train": classification_metrics(y_train, p_train),
        "test": classification_metrics(y_test, p_test),
        "test_calibration": calibration_bins(y_test, p_test, n_bins=5),
        "test_ci_95": bootstrap_ci(y_test, p_test, n_boot=1000, seed=42),
    }
    if X_real is not None and y_real is not None:
        p_real = problem.predict_proba(X_real, theta)
        res["real_8"] = classification_metrics(y_real, p_real)
    return res
