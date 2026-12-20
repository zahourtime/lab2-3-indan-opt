"""
Unconstrained optimization methods from the course (Participant 1).

Implemented from scratch strictly following course lecture notes:
- MO_5 (`MO_5_1D_methods.ipynb` / `МО_5.pdf`): Svenn bracketing + Golden Section search
- MO_7 (`MO_7.ipynb`): Gradient Descent (constant step), Steepest Gradient Descent
- MO_8 (`MO_8.ipynb`): Fletcher-Reeves (and Polak-Ribiere restart option), DFP quasi-Newton
- MO_9 (`MO_9 2 порядок.ipynb`): Newton, Newton-Raphson (with line search), Marquardt (LM)

All solvers accept `LogisticScoringProblem` and return `OptimizationResult`.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from .problem import LogisticScoringProblem, OptimizationResult

PHI = (math.sqrt(5.0) - 1.0) / 2.0  # 0.6180339887...


# ── 1D line search helpers (MO_5: Svenn + Golden Section) ──────────────────

def svenn_bracket(
    phi: Callable[[float], float],
    t0: float = 0.0,
    delta: float = 0.05,
    max_steps: int = 30,
) -> tuple[float, float]:
    """
    Svenn algorithm (MO_5 5.1.1) for finding an interval [a, b] containing a 1D minimum
    for t >= 0 (clamped at 0 because descent direction requires t > 0).
    """
    f0 = phi(t0)
    f_plus = phi(t0 + delta)
    if f_plus >= f0:
        # Minimum is already inside [0, t0 + delta]
        return t0, t0 + delta

    a = t0
    t_prev = t0
    t_curr = t0 + delta
    f_prev = f0
    f_curr = f_plus
    step = delta

    for _ in range(max_steps):
        step *= 2.0
        t_next = t_curr + step
        f_next = phi(t_next)
        if f_next >= f_curr:
            return max(0.0, t_prev), t_next
        t_prev, f_prev = t_curr, f_curr
        t_curr, f_curr = t_next, f_next

    return max(0.0, t_prev), t_curr


def golden_section(
    phi: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-6,
    max_iter: int = 80,
) -> float:
    """Golden section search (MO_5 5.1.5) minimizing unimodal phi on [a, b]."""
    y = a + (1.0 - PHI) * (b - a)
    z = a + PHI * (b - a)
    fy = phi(y)
    fz = phi(z)

    for _ in range(max_iter):
        if (b - a) <= tol:
            break
        if fy <= fz:
            b = z
            z = y
            fz = fy
            y = a + (1.0 - PHI) * (b - a)
            fy = phi(y)
        else:
            a = y
            y = z
            fy = fz
            z = a + PHI * (b - a)
            fz = phi(z)

    return 0.5 * (a + b)


def line_search_golden(
    problem: LogisticScoringProblem,
    x: np.ndarray,
    d: np.ndarray,
    delta: float = 0.05,
    tol: float = 1e-6,
) -> tuple[float, float]:
    """Combine Svenn bracketing + Golden Section along x + t*d (t >= 0)."""
    def phi(t: float) -> float:
        return problem.f(x + t * d)

    a, b = svenn_bracket(phi, t0=0.0, delta=delta)
    t_opt = golden_section(phi, a, b, tol=tol)
    f_opt = problem.f(x + t_opt * d)
    return t_opt, f_opt


def _is_pos_def_sylvester(H: np.ndarray) -> bool:
    """Check H > 0 via leading principal minors (Sylvester criterion, MO_9)."""
    try:
        for k in range(1, H.shape[0] + 1):
            if np.linalg.det(H[:k, :k]) <= 1e-14:
                return False
        return True
    except np.linalg.LinAlgError:
        return False


def _record(
    f_hist: list[float],
    g_hist: list[float],
    t_hist: list[float],
    x_hist: list[np.ndarray],
    f_val: float,
    g_norm: float,
    t0: float,
    x: np.ndarray,
) -> None:
    f_hist.append(float(f_val))
    g_hist.append(float(g_norm))
    t_hist.append(float(time.perf_counter() - t0))
    x_hist.append(x.copy())


# ── MO_7: Gradient Descent with constant step ──────────────────────────────

def gradient_descent_const(
    problem: LogisticScoringProblem,
    x0: np.ndarray,
    step: float = 0.1,
    eps1: float = 1e-6,
    eps2: float = 1e-9,
    max_iter: int = 5000,
    shrink_on_increase: bool = True,
) -> OptimizationResult:
    """
    MO_7: x^{k+1} = x^k - t_k * grad f(x^k).
    Keeps constant step `t_k = step` while f decreases; if f fails to decrease
    and `shrink_on_increase=True`, halves `t_k` (per MO_7 monotonicity control).
    """
    problem.reset_counters()
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float)
    tk = float(step)
    f_val = problem.f(x)
    g = problem.grad(x)
    g_norm = float(np.linalg.norm(g))

    f_hist, g_hist, t_hist, x_hist = [], [], [], []
    _record(f_hist, g_hist, t_hist, x_hist, f_val, g_norm, t0, x)

    stop_reason = "max_iter"
    converged = False
    small_count = 0
    k = 0
    shrinks = 0

    for k in range(1, max_iter + 1):
        if g_norm <= eps1:
            converged = True
            stop_reason = "grad_norm <= eps1"
            k -= 1
            break

        x_new = x - tk * g
        f_new = problem.f(x_new)
        if shrink_on_increase:
            tries = 0
            while f_new >= f_val and tries < 40:
                tk *= 0.5
                shrinks += 1
                x_new = x - tk * g
                f_new = problem.f(x_new)
                tries += 1

        dx_norm = float(np.linalg.norm(x_new - x))
        df_abs = abs(f_new - f_val)
        x, f_val = x_new, f_new
        g = problem.grad(x)
        g_norm = float(np.linalg.norm(g))
        _record(f_hist, g_hist, t_hist, x_hist, f_val, g_norm, t0, x)

        if g_norm <= eps1:
            converged = True
            stop_reason = "grad_norm <= eps1"
            break
        if dx_norm < eps2 and df_abs < eps2:
            small_count += 1
            if small_count >= 2:
                converged = True
                stop_reason = "dx, df < eps2 (twice)"
                break
        else:
            small_count = 0

    elapsed = time.perf_counter() - t0
    nf, ng, nh = problem.get_counters()
    return OptimizationResult(
        method="GD (const step, MO_7)",
        theta=x,
        f_val=f_val,
        grad_norm=g_norm,
        iterations=k,
        n_f_evals=nf,
        n_grad_evals=ng,
        n_hess_evals=nh,
        elapsed_sec=elapsed,
        converged=converged,
        stop_reason=stop_reason,
        f_history=f_hist,
        grad_norm_history=g_hist,
        time_history=t_hist,
        theta_history=x_hist,
        extra={"init_step": step, "final_step": tk, "step_shrinks": shrinks},
    )


# ── MO_7 + MO_5: Steepest Gradient Descent ─────────────────────────────────

def steepest_descent(
    problem: LogisticScoringProblem,
    x0: np.ndarray,
    eps1: float = 1e-6,
    eps2: float = 1e-9,
    max_iter: int = 5000,
    ls_tol: float = 1e-7,
) -> OptimizationResult:
    """
    MO_7: x^{k+1} = x^k - t_k * grad f(x^k), where
    t_k = argmin_{t>=0} f(x^k - t * grad f(x^k)) via Svenn + Golden Section (MO_5).
    """
    problem.reset_counters()
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float)
    f_val = problem.f(x)
    g = problem.grad(x)
    g_norm = float(np.linalg.norm(g))

    f_hist, g_hist, t_hist, x_hist = [], [], [], []
    _record(f_hist, g_hist, t_hist, x_hist, f_val, g_norm, t0, x)

    stop_reason = "max_iter"
    converged = False
    small_count = 0
    k = 0

    for k in range(1, max_iter + 1):
        if g_norm <= eps1:
            converged = True
            stop_reason = "grad_norm <= eps1"
            k -= 1
            break

        d = -g
        tk, f_new = line_search_golden(problem, x, d, delta=0.05, tol=ls_tol)
        x_new = x + tk * d
        dx_norm = float(np.linalg.norm(x_new - x))
        df_abs = abs(f_new - f_val)
        x, f_val = x_new, f_new
        g = problem.grad(x)
        g_norm = float(np.linalg.norm(g))
        _record(f_hist, g_hist, t_hist, x_hist, f_val, g_norm, t0, x)

        if g_norm <= eps1:
            converged = True
            stop_reason = "grad_norm <= eps1"
            break
        if dx_norm < eps2 and df_abs < eps2:
            small_count += 1
            if small_count >= 2:
                converged = True
                stop_reason = "dx, df < eps2 (twice)"
                break
        else:
            small_count = 0

    elapsed = time.perf_counter() - t0
    nf, ng, nh = problem.get_counters()
    return OptimizationResult(
        method="Steepest Descent (MO_7 + MO_5)",
        theta=x,
        f_val=f_val,
        grad_norm=g_norm,
        iterations=k,
        n_f_evals=nf,
        n_grad_evals=ng,
        n_hess_evals=nh,
        elapsed_sec=elapsed,
        converged=converged,
        stop_reason=stop_reason,
        f_history=f_hist,
        grad_norm_history=g_hist,
        time_history=t_hist,
        theta_history=x_hist,
    )


# ── MO_8: Fletcher-Reeves (and Polak-Ribiere) Conjugate Gradient ───────────

def fletcher_reeves(
    problem: LogisticScoringProblem,
    x0: np.ndarray,
    eps1: float = 1e-6,
    eps2: float = 1e-9,
    max_iter: int = 2000,
    restart_every: int | None = None,
    variant: str = "fr",
    ls_tol: float = 1e-8,
) -> OptimizationResult:
    """
    MO_8: Conjugate gradient method:
        d^0 = -grad f(x^0)
        beta_{k-1} = ||g^k||^2 / ||g^{k-1}||^2                  (Fletcher-Reeves)
        beta_{k-1} = max(0, (g^k)^T (g^k - g^{k-1}) / ||g^{k-1}||^2)  (Polak-Ribiere)
        d^k = -g^k + beta_{k-1} d^{k-1}
    Restarts every `restart_every` steps (defaults to n = dim(x), standard for non-quadratic f).
    """
    problem.reset_counters()
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float)
    n = len(x)
    if restart_every is None:
        restart_every = n

    f_val = problem.f(x)
    g = problem.grad(x)
    g_norm = float(np.linalg.norm(g))
    d = -g.copy()

    f_hist, g_hist, t_hist, x_hist = [], [], [], []
    _record(f_hist, g_hist, t_hist, x_hist, f_val, g_norm, t0, x)

    stop_reason = "max_iter"
    converged = False
    small_count = 0
    k = 0
    restarts = 0

    for k in range(1, max_iter + 1):
        if g_norm <= eps1:
            converged = True
            stop_reason = "grad_norm <= eps1"
            k -= 1
            break

        # Ensure d is a descent direction
        if float(np.dot(g, d)) >= 0.0:
            d = -g.copy()
            restarts += 1

        tk, f_new = line_search_golden(problem, x, d, delta=0.05, tol=ls_tol)
        x_new = x + tk * d
        g_new = problem.grad(x_new)
        g_new_norm = float(np.linalg.norm(g_new))

        dx_norm = float(np.linalg.norm(x_new - x))
        df_abs = abs(f_new - f_val)

        if (k % restart_every == 0) or (g_norm == 0.0):
            beta = 0.0
            restarts += 1
        elif variant == "pr":
            beta = max(0.0, float(np.dot(g_new, g_new - g)) / (g_norm ** 2))
        else:
            beta = (g_new_norm ** 2) / (g_norm ** 2)

        d = -g_new + beta * d
        x, f_val, g, g_norm = x_new, f_new, g_new, g_new_norm
        _record(f_hist, g_hist, t_hist, x_hist, f_val, g_norm, t0, x)

        if g_norm <= eps1:
            converged = True
            stop_reason = "grad_norm <= eps1"
            break
        if dx_norm < eps2 and df_abs < eps2:
            small_count += 1
            if small_count >= 2:
                converged = True
                stop_reason = "dx, df < eps2 (twice)"
                break
        else:
            small_count = 0

    label = "Polak-Ribiere CG (MO_8)" if variant == "pr" else "Fletcher-Reeves CG (MO_8)"
    elapsed = time.perf_counter() - t0
    nf, ng, nh = problem.get_counters()
    return OptimizationResult(
        method=label,
        theta=x,
        f_val=f_val,
        grad_norm=g_norm,
        iterations=k,
        n_f_evals=nf,
        n_grad_evals=ng,
        n_hess_evals=nh,
        elapsed_sec=elapsed,
        converged=converged,
        stop_reason=stop_reason,
        f_history=f_hist,
        grad_norm_history=g_hist,
        time_history=t_hist,
        theta_history=x_hist,
        extra={"restart_every": restart_every, "restarts": restarts},
    )


# ── MO_8: Davidon-Fletcher-Powell (DFP) Quasi-Newton ───────────────────────

def dfp(
    problem: LogisticScoringProblem,
    x0: np.ndarray,
    eps1: float = 1e-6,
    eps2: float = 1e-9,
    max_iter: int = 1000,
    ls_tol: float = 1e-8,
) -> OptimizationResult:
    """
    MO_8 §2: DFP quasi-Newton method:
        A^0 = E
        x^{k+1} = x^k - t_k A^k grad f(x^k)
        A^k = A^{k-1} + (dx dx^T)/(dx^T dg) - (A^{k-1} dg dg^T A^{k-1})/(dg^T A^{k-1} dg)
    """
    problem.reset_counters()
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float)
    n = len(x)
    A = np.eye(n)

    f_val = problem.f(x)
    g = problem.grad(x)
    g_norm = float(np.linalg.norm(g))

    f_hist, g_hist, t_hist, x_hist = [], [], [], []
    _record(f_hist, g_hist, t_hist, x_hist, f_val, g_norm, t0, x)

    stop_reason = "max_iter"
    converged = False
    small_count = 0
    k = 0
    resets = 0

    for k in range(1, max_iter + 1):
        if g_norm <= eps1:
            converged = True
            stop_reason = "grad_norm <= eps1"
            k -= 1
            break

        d = -(A @ g)
        if float(np.dot(g, d)) >= 0.0:
            A = np.eye(n)
            d = -g.copy()
            resets += 1

        tk, f_new = line_search_golden(problem, x, d, delta=0.1, tol=ls_tol)
        x_new = x + tk * d
        g_new = problem.grad(x_new)
        g_new_norm = float(np.linalg.norm(g_new))

        dx = x_new - x
        dg = g_new - g
        dx_norm = float(np.linalg.norm(dx))
        df_abs = abs(f_new - f_val)

        # DFP update (MO_8 formula) with curvature safeguard
        denom1 = float(np.dot(dx, dg))
        Adg = A @ dg
        denom2 = float(np.dot(dg, Adg))
        if denom1 > 1e-14 and denom2 > 1e-14:
            A = A + np.outer(dx, dx) / denom1 - np.outer(Adg, Adg) / denom2
        else:
            A = np.eye(n)
            resets += 1

        x, f_val, g, g_norm = x_new, f_new, g_new, g_new_norm
        _record(f_hist, g_hist, t_hist, x_hist, f_val, g_norm, t0, x)

        if g_norm <= eps1:
            converged = True
            stop_reason = "grad_norm <= eps1"
            break
        if dx_norm < eps2 and df_abs < eps2:
            small_count += 1
            if small_count >= 2:
                converged = True
                stop_reason = "dx, df < eps2 (twice)"
                break
        else:
            small_count = 0

    elapsed = time.perf_counter() - t0
    nf, ng, nh = problem.get_counters()
    return OptimizationResult(
        method="DFP (MO_8)",
        theta=x,
        f_val=f_val,
        grad_norm=g_norm,
        iterations=k,
        n_f_evals=nf,
        n_grad_evals=ng,
        n_hess_evals=nh,
        elapsed_sec=elapsed,
        converged=converged,
        stop_reason=stop_reason,
        f_history=f_hist,
        grad_norm_history=g_hist,
        time_history=t_hist,
        theta_history=x_hist,
        extra={"matrix_resets": resets},
    )


# ── MO_9: Newton & Newton-Raphson ──────────────────────────────────────────

def newton(
    problem: LogisticScoringProblem,
    x0: np.ndarray,
    eps1: float = 1e-6,
    eps2: float = 1e-9,
    max_iter: int = 200,
    use_line_search: bool = False,
    ls_tol: float = 1e-8,
) -> OptimizationResult:
    """
    MO_9 §1:
        use_line_search=False -> Classic Newton (t_k = 1 when H(x^k) > 0)
        use_line_search=True  -> Newton-Raphson (t_k = argmin f(x^k + t d^k))
    Per MO_9 Step 8: verifies H(x^k) > 0 (Sylvester); falls back to d^k = -grad f(x^k).
    """
    problem.reset_counters()
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float)
    f_val = problem.f(x)
    g = problem.grad(x)
    g_norm = float(np.linalg.norm(g))

    f_hist, g_hist, t_hist, x_hist = [], [], [], []
    _record(f_hist, g_hist, t_hist, x_hist, f_val, g_norm, t0, x)

    stop_reason = "max_iter"
    converged = False
    small_count = 0
    k = 0
    fallbacks = 0

    for k in range(1, max_iter + 1):
        if g_norm <= eps1:
            converged = True
            stop_reason = "grad_norm <= eps1"
            k -= 1
            break

        H = problem.hess(x)
        if _is_pos_def_sylvester(H):
            d = -np.linalg.solve(H, g)
            is_newton_step = True
        else:
            d = -g.copy()
            is_newton_step = False
            fallbacks += 1

        if use_line_search or not is_newton_step:
            tk, f_new = line_search_golden(problem, x, d, delta=0.2, tol=ls_tol)
            x_new = x + tk * d
        else:
            x_new = x + d
            f_new = problem.f(x_new)
            # Note: safeguard against rare far-from-minimum overshoot only if strictly non-finite
            if not np.isfinite(f_new):
                tk, f_new = line_search_golden(problem, x, d, delta=0.1, tol=ls_tol)
                x_new = x + tk * d
                fallbacks += 1

        dx_norm = float(np.linalg.norm(x_new - x))
        df_abs = abs(f_new - f_val)
        x, f_val = x_new, f_new
        g = problem.grad(x)
        g_norm = float(np.linalg.norm(g))
        _record(f_hist, g_hist, t_hist, x_hist, f_val, g_norm, t0, x)

        if g_norm <= eps1:
            converged = True
            stop_reason = "grad_norm <= eps1"
            break
        if dx_norm < eps2 and df_abs < eps2:
            small_count += 1
            if small_count >= 2:
                converged = True
                stop_reason = "dx, df < eps2 (twice)"
                break
        else:
            small_count = 0

    label = "Newton-Raphson (MO_9)" if use_line_search else "Newton (MO_9)"
    elapsed = time.perf_counter() - t0
    nf, ng, nh = problem.get_counters()
    return OptimizationResult(
        method=label,
        theta=x,
        f_val=f_val,
        grad_norm=g_norm,
        iterations=k,
        n_f_evals=nf,
        n_grad_evals=ng,
        n_hess_evals=nh,
        elapsed_sec=elapsed,
        converged=converged,
        stop_reason=stop_reason,
        f_history=f_hist,
        grad_norm_history=g_hist,
        time_history=t_hist,
        theta_history=x_hist,
        extra={"fallbacks": fallbacks},
    )


# ── MO_9: Marquardt Method ─────────────────────────────────────────────────

def marquardt(
    problem: LogisticScoringProblem,
    x0: np.ndarray,
    mu0: float = 1.0,
    eps1: float = 1e-6,
    max_iter: int = 200,
) -> OptimizationResult:
    """
    MO_9 §2: Marquardt algorithm:
        x^{k+1} = x^k - (H(x^k) + mu^k * E)^{-1} grad f(x^k)
        if f(x^{k+1}) < f(x^k): accept, mu^{k+1} = mu^k / 2
        else: mu^k = 2 * mu^k and retry
    """
    problem.reset_counters()
    t0 = time.perf_counter()
    x = np.array(x0, dtype=float)
    n = len(x)
    E = np.eye(n)
    mu = float(mu0)

    f_val = problem.f(x)
    g = problem.grad(x)
    g_norm = float(np.linalg.norm(g))

    f_hist, g_hist, t_hist, x_hist = [], [], [], []
    _record(f_hist, g_hist, t_hist, x_hist, f_val, g_norm, t0, x)

    stop_reason = "max_iter"
    converged = False
    k = 0
    mu_increases = 0

    for k in range(1, max_iter + 1):
        if g_norm <= eps1:
            converged = True
            stop_reason = "grad_norm <= eps1"
            k -= 1
            break

        H = problem.hess(x)
        accepted = False
        for _ in range(40):
            try:
                d = -np.linalg.solve(H + mu * E, g)
            except np.linalg.LinAlgError:
                mu *= 2.0
                mu_increases += 1
                continue

            x_cand = x + d
            f_cand = problem.f(x_cand)
            if f_cand < f_val:
                x, f_val = x_cand, f_cand
                mu = max(mu * 0.5, 1e-12)
                accepted = True
                break
            mu *= 2.0
            mu_increases += 1

        if not accepted:
            stop_reason = "line_step_stalled"
            break

        g = problem.grad(x)
        g_norm = float(np.linalg.norm(g))
        _record(f_hist, g_hist, t_hist, x_hist, f_val, g_norm, t0, x)

        if g_norm <= eps1:
            converged = True
            stop_reason = "grad_norm <= eps1"
            break

    elapsed = time.perf_counter() - t0
    nf, ng, nh = problem.get_counters()
    return OptimizationResult(
        method="Marquardt (MO_9)",
        theta=x,
        f_val=f_val,
        grad_norm=g_norm,
        iterations=k,
        n_f_evals=nf,
        n_grad_evals=ng,
        n_hess_evals=nh,
        elapsed_sec=elapsed,
        converged=converged,
        stop_reason=stop_reason,
        f_history=f_hist,
        grad_norm_history=g_hist,
        time_history=t_hist,
        theta_history=x_hist,
        extra={"mu0": mu0, "mu_final": mu, "mu_increases": mu_increases},
    )
