"""
Run full Participant 1 pipeline for Lab 2-3 (InDan scoring weight calibration):
1. Dataset audit (shape, nulls, balance, real vs scenario breakdown, correlations)
2. Analytical gradient/Hessian verification (finite differences) & convexity check (MO_9)
3. 5-fold stratified CV on train split to select L2 regularization parameter lambda
4. Benchmark all unconstrained course methods (MO_5, MO_7, MO_8, MO_9) from identical x0
5. External sanity check with SciPy L-BFGS-B and scikit-learn LogisticRegression
6. ML quality, calibration (ECE / Brier / reliability bins), bootstrap 95% CIs,
   and slice evaluation on the 8 REAL InDan vendors
7. Save CSV/JSON tables under ../results/ and crisp PNG charts under ../plots/
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.metrics import (
    calibration_bins,
    classification_metrics,
    evaluate_theta,
)
from src.problem import (
    DEFAULT_SCALE,
    DEFAULT_X0,
    FEATURES,
    INDAN_MANUAL_THETA,
    INDAN_MANUAL_WEIGHTS,
    N_WEIGHTS,
    LogisticScoringProblem,
    extract_xy,
    load_splits,
    project_simplex,
)
from src.unconstrained import (
    dfp,
    fletcher_reeves,
    gradient_descent_const,
    marquardt,
    newton,
    steepest_descent,
)

RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = ROOT_DIR / "plots"

# Clean visual styling
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def stratified_kfold_indices(y: np.ndarray, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    pos_folds = np.array_split(pos, k)
    neg_folds = np.array_split(neg, k)
    folds = []
    all_idx = np.arange(len(y))
    for i in range(k):
        val_idx = np.sort(np.concatenate([pos_folds[i], neg_folds[i]]))
        tr_idx = np.setdiff1d(all_idx, val_idx)
        folds.append((tr_idx, val_idx))
    return folds


def run_cv_lambda(X_train: np.ndarray, y_train: np.ndarray, lambdas: list[float]) -> pd.DataFrame:
    folds = stratified_kfold_indices(y_train, k=5, seed=42)
    rows = []
    for lam in lambdas:
        val_lls, val_briers, val_accs, val_aucs, val_f1s = [], [], [], [], []
        for tr_idx, va_idx in folds:
            prob = LogisticScoringProblem(X_train[tr_idx], y_train[tr_idx], lam=lam, scale=DEFAULT_SCALE)
            res = marquardt(prob, DEFAULT_X0, mu0=1.0, eps1=1e-8, max_iter=200)
            p_val = prob.predict_proba(X_train[va_idx], res.theta)
            m = classification_metrics(y_train[va_idx], p_val)
            val_lls.append(m["log_loss"])
            val_briers.append(m["brier"])
            val_accs.append(m["accuracy"])
            val_aucs.append(m["roc_auc"])
            val_f1s.append(m["f1"])
        rows.append({
            "lambda": lam,
            "cv_log_loss_mean": float(np.mean(val_lls)),
            "cv_log_loss_std": float(np.std(val_lls)),
            "cv_brier_mean": float(np.mean(val_briers)),
            "cv_accuracy_mean": float(np.mean(val_accs)),
            "cv_f1_mean": float(np.mean(val_f1s)),
            "cv_roc_auc_mean": float(np.mean(val_aucs)),
        })
    return pd.DataFrame(rows)


def run_unconstrained_suite(problem: LogisticScoringProblem, x0: np.ndarray, eps1: float = 1e-6) -> tuple[list, dict]:
    """Run all 6 core unconstrained course methods + Polak-Ribiere + Newton-Raphson."""
    results = []
    results.append(gradient_descent_const(problem, x0, step=0.05, eps1=eps1, max_iter=15000))
    results.append(steepest_descent(problem, x0, eps1=eps1, max_iter=10000, ls_tol=1e-7))
    results.append(fletcher_reeves(problem, x0, eps1=eps1, max_iter=2000, restart_every=9, variant="fr", ls_tol=1e-8))
    results.append(fletcher_reeves(problem, x0, eps1=eps1, max_iter=2000, restart_every=9, variant="pr", ls_tol=1e-8))
    results.append(dfp(problem, x0, eps1=eps1, max_iter=1000, ls_tol=1e-8))
    results.append(newton(problem, x0, eps1=eps1, max_iter=200, use_line_search=False))
    results.append(newton(problem, x0, eps1=eps1, max_iter=200, use_line_search=True))
    results.append(marquardt(problem, x0, mu0=1.0, eps1=eps1, max_iter=200))

    # Reference check via SciPy L-BFGS-B
    problem.reset_counters()
    t0 = time.perf_counter()
    sp_res = minimize(
        lambda th: problem.f(th),
        x0,
        jac=lambda th: problem.grad(th),
        method="L-BFGS-B",
        options={"gtol": 1e-10, "ftol": 1e-15},
    )
    sp_elapsed = time.perf_counter() - t0
    nf, ng, nh = problem.get_counters()
    sp_info = {
        "method": "SciPy L-BFGS-B (reference)",
        "theta": sp_res.x.tolist(),
        "f_val": float(sp_res.fun),
        "grad_norm": float(np.linalg.norm(sp_res.jac)),
        "iterations": int(sp_res.nit),
        "n_f_evals": nf,
        "n_grad_evals": ng,
        "n_hess_evals": nh,
        "elapsed_sec": float(sp_elapsed),
        "converged": bool(sp_res.success),
    }

    return results, sp_info


def make_plots(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    best_lam: float,
    opt_results: list,
    f_star: float,
    eval_manual: dict,
    eval_opt: dict,
    eval_norm: dict,
    problem: LogisticScoringProblem,
    theta_opt: np.ndarray,
    theta_norm: np.ndarray,
) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. EDA: feature means by class + correlation matrix
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    buy_means = full_df[full_df["y_buy"] == 1][FEATURES].mean()
    not_means = full_df[full_df["y_buy"] == 0][FEATURES].mean()
    x_pos = np.arange(len(FEATURES))
    w = 0.36
    axes[0].bar(x_pos - w / 2, buy_means, w, label="Buy (y=1)", color="#10B981")
    axes[0].bar(x_pos + w / 2, not_means, w, label="Hold / Avoid (y=0)", color="#F59E0B")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(FEATURES, rotation=28, ha="right")
    axes[0].set_ylim(1.0, 5.0)
    axes[0].set_ylabel("Средний балл (1..5)")
    axes[0].set_title("Средние оценки критериев по классам (N=120)")
    axes[0].legend()

    corr = full_df[FEATURES + ["y_buy"]].corr()
    im = axes[1].imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axes[1].grid(False)
    cols = FEATURES + ["y_buy"]
    axes[1].set_xticks(np.arange(len(cols)))
    axes[1].set_yticks(np.arange(len(cols)))
    axes[1].set_xticklabels(cols, rotation=32, ha="right", fontsize=8.5)
    axes[1].set_yticklabels(cols, fontsize=8.5)
    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.values[i, j]
            axes[1].text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                         color="white" if abs(val) > 0.6 else "#0F172A")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_title("Матрица корреляций признаков и целевого класса")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "p1_eda_distributions.png")
    plt.close(fig)

    # 2. CV lambda curve
    fig, ax1 = plt.subplots(figsize=(8.2, 4.6))
    lams = cv_df["lambda"].values
    ax1.errorbar(lams, cv_df["cv_log_loss_mean"], yerr=cv_df["cv_log_loss_std"],
                 marker="o", color="#2563EB", linewidth=2, capsize=4, label="CV Log-Loss (±std)")
    ax1.plot(lams, cv_df["cv_brier_mean"], marker="s", color="#10B981", linewidth=2, label="CV Brier Score")
    ax1.axvline(best_lam, color="#EF4444", linestyle="--", linewidth=1.5, label=f"Выбранный λ = {best_lam}")
    ax1.set_xscale("log")
    ax1.set_xlabel("Коэффициент L2-регуляризации λ (лог. шкала)")
    ax1.set_ylabel("Ошибка на 5-fold CV")
    ax1.set_title("Подбор λ по 5-fold стратифицированной кросс-валидации (train, n=96)")
    ax1.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "p1_cv_lambda.png")
    plt.close(fig)

    # 3. Convergence plots (f - f* and ||grad||)
    palette = {
        "GD (const step, MO_7)": "#64748B",
        "Steepest Descent (MO_7 + MO_5)": "#0EA5E9",
        "Fletcher-Reeves CG (MO_8)": "#8B5CF6",
        "Polak-Ribiere CG (MO_8)": "#A855F7",
        "DFP (MO_8)": "#F59E0B",
        "Newton (MO_9)": "#10B981",
        "Newton-Raphson (MO_9)": "#059669",
        "Marquardt (MO_9)": "#EF4444",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for r in opt_results:
        c = palette.get(r.method, "#334155")
        iters = np.arange(len(r.f_history))
        gap = np.maximum(np.array(r.f_history) - f_star, 1e-16)
        axes[0].semilogy(iters, gap, label=f"{r.method} ({r.iterations} ит.)", color=c, linewidth=1.8)
        axes[1].semilogy(iters, np.maximum(r.grad_norm_history, 1e-16), label=r.method, color=c, linewidth=1.8)
    axes[0].set_xlabel("Итерация k")
    axes[0].set_ylabel("f(θᵏ) − f*")
    axes[0].set_title(f"Сходимость целевой функции (λ={best_lam}, лог. шкала)")
    axes[0].set_xlim(left=0, right=min(max(r.iterations for r in opt_results), 350))
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Итерация k")
    axes[1].set_ylabel("‖∇f(θᵏ)‖₂")
    axes[1].axhline(1e-6, color="#0F172A", linestyle=":", linewidth=1.2, label="Порог ε₁ = 1e-6")
    axes[1].set_title("Убывание нормы градиента ‖∇f(θᵏ)‖₂")
    axes[1].set_xlim(left=0, right=min(max(r.iterations for r in opt_results), 350))
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "p1_convergence.png")
    plt.close(fig)

    # 4. Weights comparison (manual vs unconstrained vs simplex-normalized)
    w_opt = theta_opt[:N_WEIGHTS]
    w_opt_sum_norm = w_opt / np.sum(w_opt) if np.sum(w_opt) > 0 else w_opt
    w_proj = theta_norm[:N_WEIGHTS]

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    x_pos = np.arange(N_WEIGHTS)
    bw = 0.26
    ax.bar(x_pos - bw, INDAN_MANUAL_WEIGHTS, bw, label="Ручные веса InDan (50/50)", color="#94A3B8")
    ax.bar(x_pos, w_opt, bw, label="Обученные веса (без ограничений, Ridge)", color="#2563EB")
    ax.bar(x_pos + bw, w_proj, bw, label="Проекция на симплекс (w≥0, Σw=1)", color="#10B981")
    ax.axhline(0.0, color="#0F172A", linewidth=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(FEATURES, rotation=20, ha="right")
    ax.set_ylabel("Вес критерия wⱼ")
    ax.set_title("Сравнение весов InDan: ручные vs безусловный оптимум vs проекция на симплекс")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "p1_weights_comparison.png")
    plt.close(fig)

    # 5. Calibration curve + Confusion matrices (test set)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    axes[0].plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.2, label="Идеальная калибровка")
    for label, ev, col, mk in [
        ("InDan ручные", eval_manual, "#64748B", "s"),
        ("Ridge безусл.", eval_opt, "#2563EB", "o"),
        ("Проекция симпл.", eval_norm, "#10B981", "^"),
    ]:
        bins = ev["test_calibration"]["bins"]
        if bins:
            mx = [b["mean_pred"] for b in bins]
            fy = [b["frac_pos"] for b in bins]
            ece = ev["test_calibration"]["ece"]
            axes[0].plot(mx, fy, marker=mk, color=col, linewidth=1.8, label=f"{label} (ECE={ece:.3f})")
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_xlabel("Средняя предсказанная вероятность")
    axes[0].set_ylabel("Фактическая доля Buy (y=1)")
    axes[0].set_title("Кривая калибровки (test, n=24)")
    axes[0].legend(fontsize=8)

    for ax, title, cm in [
        (axes[1], "Confusion Matrix: ручные веса", eval_manual["test"]["confusion_matrix"]),
        (axes[2], "Confusion Matrix: Ridge (обученные)", eval_opt["test"]["confusion_matrix"]),
    ]:
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(int(mat.max()), 1))
        ax.grid(False)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Not Buy (0)", "Buy (1)"])
        ax.set_yticklabels(["Not Buy (0)", "Buy (1)"])
        ax.set_xlabel("Предсказание")
        ax.set_ylabel("Истина")
        ax.set_title(title)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=14, fontweight="bold",
                        color="white" if mat[i, j] > mat.max() * 0.55 else "#0F172A")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "p1_calibration_and_cm.png")
    plt.close(fig)

    # 6. All 8 REAL InDan vendors: probability comparison
    real_df = full_df[full_df["source_type"] == "real"].copy()
    X_r, _ = extract_xy(real_df)
    real_df["p_manual"] = problem.predict_proba(X_r, INDAN_MANUAL_THETA)
    real_df["p_opt"] = problem.predict_proba(X_r, theta_opt)
    real_df["p_proj"] = problem.predict_proba(X_r, theta_norm)
    real_df = real_df.sort_values("p_opt", ascending=True)

    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    yp = np.arange(len(real_df))
    bh = 0.26
    ax.barh(yp - bh, real_df["p_manual"], bh, label="Ручные InDan (50/50, b=-3.5)", color="#94A3B8")
    ax.barh(yp, real_df["p_opt"], bh, label="Обученные Ridge (безусл.)", color="#2563EB")
    ax.barh(yp + bh, real_df["p_proj"], bh, label="Проекция на симплекс", color="#10B981")
    ax.axvline(0.5, color="#EF4444", linestyle="--", linewidth=1.4, label="Порог решения p=0.5")

    ylabels = [f"{r['name']} [{r['verdict'].upper()}]" for _, r in real_df.iterrows()]
    ax.set_yticks(yp)
    ax.set_yticklabels(ylabels)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Оценённая вероятность вердикта Buy")
    ax.set_title("8 реальных вендоров InDan: исправление перекоса по Dfns и Fordefi")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "p1_real_vendors_scores.png")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    full_df, train_df, test_df = load_splits()
    real_df = full_df[full_df["source_type"] == "real"].copy()

    print("=== [1] DATASET AUDIT ===")
    print(f"Total rows: {len(full_df)} | Real: {(full_df['source_type']=='real').sum()} | Scenario: {(full_df['source_type']=='scenario').sum()}")
    print(f"Missing values: {int(full_df.isna().sum().sum())}")
    print(f"Train: {len(train_df)} (y=1: {int(train_df['y_buy'].sum())}, y=0: {int((train_df['y_buy']==0).sum())})")
    print(f"Test : {len(test_df)} (y=1: {int(test_df['y_buy'].sum())}, y=0: {int((test_df['y_buy']==0).sum())})")

    X_train, y_train = extract_xy(train_df)
    X_test, y_test = extract_xy(test_df)
    X_real, y_real = extract_xy(real_df)

    # CV lambda selection
    print("\n=== [2] 5-FOLD STRATIFIED CV FOR LAMBDA ===")
    lambdas = [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
    cv_df = run_cv_lambda(X_train, y_train, lambdas)
    cv_df.to_csv(RESULTS_DIR / "participant1_cv_lambda.csv", index=False)
    print(cv_df.to_string(index=False))

    best_idx = int(cv_df["cv_log_loss_mean"].idxmin())
    best_lam = float(cv_df.loc[best_idx, "lambda"])
    print(f"--> Selected best lambda = {best_lam} (min CV Log-Loss = {cv_df.loc[best_idx, 'cv_log_loss_mean']:.5f})")

    # Build shared problem with selected lambda
    problem = LogisticScoringProblem(X_train, y_train, lam=best_lam, scale=DEFAULT_SCALE)

    # Derivative & convexity verification (MO_9)
    print("\n=== [3] DERIVATIVE & CONVEXITY CHECK (MO_9) ===")
    deriv_err_x0 = problem.verify_derivatives(DEFAULT_X0)
    conv_x0 = problem.check_convexity(DEFAULT_X0)
    print("FD check at x0:", deriv_err_x0)
    print(f"Hessian at x0: PD={conv_x0['is_positive_definite']}, "
          f"lambda_min={conv_x0['lambda_min']:.5f}, lambda_max={conv_x0['lambda_max']:.5f}, "
          f"cond={conv_x0['condition_number']:.2f}")

    # Run all unconstrained course methods
    print("\n=== [4] UNCONSTRAINED OPTIMIZERS BENCHMARK (eps1=1e-6) ===")
    opt_results, sp_info = run_unconstrained_suite(problem, DEFAULT_X0, eps1=1e-6)

    # Verify with sklearn LogisticRegression (same C = 1 / (N * lam / scale^2) check)
    # Note: sklearn minimizes sum logloss + (1/(2C)) ||w||^2 where logit = X w_sk + b_sk,
    # so w_sk = scale * w, meaning (lam / 2) * ||w_sk/scale||^2 * N = (N * lam / (2 * scale^2)) ||w_sk||^2.
    # Therefore C_equiv = scale^2 / (N * lam).
    C_equiv = (DEFAULT_SCALE ** 2) / (len(X_train) * best_lam)
    sk = LogisticRegression(C=C_equiv, max_iter=5000, tol=1e-10)
    sk.fit(X_train, y_train.astype(int))
    sk_theta = np.concatenate([sk.coef_[0] / DEFAULT_SCALE, [sk.intercept_[0] / DEFAULT_SCALE]])
    sk_diff = float(np.max(np.abs(sk_theta - np.array(sp_info["theta"]))))
    print(f"Sanity check vs sklearn LogisticRegression (C={C_equiv:.4f}): max |theta_sk - theta_scipy| = {sk_diff:.2e}")

    f_star = min(min(r.f_val for r in opt_results), sp_info["f_val"])

    methods_rows = []
    for r in opt_results:
        diff_star = float(np.linalg.norm(r.theta - np.array(sp_info["theta"])))
        methods_rows.append({
            "method": r.method,
            "converged": r.converged,
            "stop_reason": r.stop_reason,
            "iterations": r.iterations,
            "n_f_evals": r.n_f_evals,
            "n_grad_evals": r.n_grad_evals,
            "n_hess_evals": r.n_hess_evals,
            "elapsed_ms": round(r.elapsed_sec * 1000.0, 3),
            "f_val": r.f_val,
            "f_gap": max(0.0, r.f_val - f_star),
            "grad_norm": r.grad_norm,
            "dist_to_ref": diff_star,
        })
    methods_rows.append({
        "method": sp_info["method"],
        "converged": sp_info["converged"],
        "stop_reason": "scipy_gtol",
        "iterations": sp_info["iterations"],
        "n_f_evals": sp_info["n_f_evals"],
        "n_grad_evals": sp_info["n_grad_evals"],
        "n_hess_evals": sp_info["n_hess_evals"],
        "elapsed_ms": round(sp_info["elapsed_sec"] * 1000.0, 3),
        "f_val": sp_info["f_val"],
        "f_gap": max(0.0, sp_info["f_val"] - f_star),
        "grad_norm": sp_info["grad_norm"],
        "dist_to_ref": 0.0,
    })
    methods_df = pd.DataFrame(methods_rows)
    methods_df.to_csv(RESULTS_DIR / "participant1_methods.csv", index=False)
    print(methods_df.to_string(index=False))

    # Best solution from our Marquardt (MO_9)
    mq_res = [r for r in opt_results if "Marquardt" in r.method][0]
    theta_opt = mq_res.theta
    conv_opt = problem.check_convexity(theta_opt)
    print(f"\nHessian at optimum: PD={conv_opt['is_positive_definite']}, "
          f"lambda_min={conv_opt['lambda_min']:.5f}, lambda_max={conv_opt['lambda_max']:.5f}, "
          f"cond={conv_opt['condition_number']:.2f}")

    # Simple naive projection of unconstrained optimum onto simplex (preview before Participant 2's true constrained optimum!)
    w_proj = project_simplex(theta_opt[:N_WEIGHTS], total=1.0)
    # Note: scale bias appropriately to keep average score comparable when projecting
    theta_proj = np.concatenate([w_proj, [theta_opt[N_WEIGHTS]]])

    # Naive majority baseline
    p_prior = float(np.mean(y_train))
    b_naive = float(np.log(p_prior / (1.0 - p_prior)) / DEFAULT_SCALE)
    theta_naive = np.concatenate([np.zeros(N_WEIGHTS), [b_naive]])

    # ML Evaluation
    print("\n=== [5] ML QUALITY, CALIBRATION & REAL-8 SLICE ===")
    eval_naive = evaluate_theta("Majority baseline (constant p)", theta_naive, problem, X_train, y_train, X_test, y_test, X_real, y_real)
    eval_manual = evaluate_theta("InDan manual (50/50, thr=3.5)", INDAN_MANUAL_THETA, problem, X_train, y_train, X_test, y_test, X_real, y_real)
    eval_opt = evaluate_theta("Learned Ridge (unconstrained, MO_9)", theta_opt, problem, X_train, y_train, X_test, y_test, X_real, y_real)
    eval_proj = evaluate_theta("Naive simplex projection (preview)", theta_proj, problem, X_train, y_train, X_test, y_test, X_real, y_real)

    # Also compute exact simplex-shifted bias sanity note for real-8 slice
    metrics_rows = []
    for ev in [eval_naive, eval_manual, eval_opt, eval_proj]:
        metrics_rows.append({
            "model": ev["label"],
            "eq_viol": round(ev["eq_violation"], 6),
            "ineq_viol": round(ev["ineq_violation"], 6),
            "train_logloss": round(ev["train"]["log_loss"], 4),
            "test_logloss": round(ev["test"]["log_loss"], 4),
            "test_brier": round(ev["test"]["brier"], 4),
            "test_ece": round(ev["test_calibration"]["ece"], 4),
            "test_acc": round(ev["test"]["accuracy"], 4),
            "test_f1": round(ev["test"]["f1"], 4),
            "test_roc_auc": round(ev["test"]["roc_auc"], 4),
            "real8_logloss": round(ev["real_8"]["log_loss"], 4),
            "real8_acc": round(ev["real_8"]["accuracy"], 4),
            "real8_f1": round(ev["real_8"]["f1"], 4),
            "real8_roc_auc": round(ev["real_8"]["roc_auc"], 4),
        })
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(RESULTS_DIR / "participant1_metrics.csv", index=False)
    print(metrics_df.to_string(index=False))

    # Weights table
    weights_df = pd.DataFrame({
        "parameter": FEATURES + ["bias_b"],
        "indan_manual": INDAN_MANUAL_THETA,
        "learned_unconstrained": theta_opt,
        "sklearn_check": sk_theta,
        "naive_simplex_proj": theta_proj,
    })
    weights_df.to_csv(RESULTS_DIR / "participant1_weights.csv", index=False)
    print("\n=== [6] LEARNED WEIGHTS ===")
    print(weights_df.to_string(index=False))
    print(f"Sum(w_opt) = {float(np.sum(theta_opt[:N_WEIGHTS])):.4f} (violates simplex constraint -> Participant 2 fixes this!)")
    print(f"Min(w_opt) = {float(np.min(theta_opt[:N_WEIGHTS])):.4f}")

    # Real 8 vendors table
    real_rows_out = []
    for _, r in real_df.iterrows():
        xr = np.array([r[c] for c in FEATURES], dtype=float)[None, :]
        real_rows_out.append({
            "id": r["id"],
            "name": r["name"],
            "split": r["split"],
            "verdict_true": r["verdict"],
            "indan_exec": r["indan_exec"],
            "indan_vision": r["indan_vision"],
            "p_manual": round(float(problem.predict_proba(xr, INDAN_MANUAL_THETA)[0]), 4),
            "p_learned_unconstr": round(float(problem.predict_proba(xr, theta_opt)[0]), 4),
            "p_naive_proj": round(float(problem.predict_proba(xr, theta_proj)[0]), 4),
        })
    real_out_df = pd.DataFrame(real_rows_out).sort_values("p_learned_unconstr", ascending=False)
    real_out_df.to_csv(RESULTS_DIR / "participant1_real8_predictions.csv", index=False)
    print("\n=== [7] 8 REAL INDAN VENDORS PREDICTIONS ===")
    print(real_out_df.to_string(index=False))

    # Plots
    make_plots(
        full_df=full_df,
        train_df=train_df,
        cv_df=cv_df,
        best_lam=best_lam,
        opt_results=opt_results,
        f_star=f_star,
        eval_manual=eval_manual,
        eval_opt=eval_opt,
        eval_norm=eval_proj,
        problem=problem,
        theta_opt=theta_opt,
        theta_norm=theta_proj,
    )

    # Full JSON bundle (for Participant 2's experiments.ipynb & report)
    summary_json = {
        "best_lambda": best_lam,
        "scale": DEFAULT_SCALE,
        "lam_b": problem.lam_b,
        "eps1": 1e-6,
        "x0": DEFAULT_X0.tolist(),
        "derivative_check_x0": deriv_err_x0,
        "convexity_x0": conv_x0,
        "convexity_opt": conv_opt,
        "sklearn_max_abs_diff": sk_diff,
        "scipy_reference": sp_info,
        "f_star_unconstrained": float(f_star),
        "theta_opt_unconstrained": theta_opt.tolist(),
        "theta_manual_indan": INDAN_MANUAL_THETA.tolist(),
        "sum_w_unconstrained": float(np.sum(theta_opt[:N_WEIGHTS])),
        "min_w_unconstrained": float(np.min(theta_opt[:N_WEIGHTS])),
        "methods": methods_rows,
        "evaluations": {
            "naive_majority": eval_naive,
            "indan_manual": eval_manual,
            "learned_unconstrained": eval_opt,
            "naive_simplex_proj": eval_proj,
        },
        "real_8_predictions": real_rows_out,
    }
    with open(RESULTS_DIR / "participant1_results.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)

    print(f"\nSaved all results to {RESULTS_DIR} and plots to {PLOTS_DIR}.")


if __name__ == "__main__":
    main()
