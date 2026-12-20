"""
Interface template for Participant 2 (Constrained Optimization: MO_4, MO_10, MO_11, MO_12).

Copy/rename to `src/constrained.py` and implement each method strictly using the
course lecture algorithms and the shared `LogisticScoringProblem` from `src/problem.py`.
Every solver MUST return an `OptimizationResult` with eq_violation & ineq_violation filled.
"""

from __future__ import annotations

import numpy as np

from .problem import LogisticScoringProblem, OptimizationResult


def external_penalty(
    problem: LogisticScoringProblem,
    x0: np.ndarray,
    r0: float = 1.0,
    C: float = 5.0,
    eps: float = 1e-6,
    max_outer: int = 12,
) -> OptimizationResult:
    """
    MO_10: External quadratic penalty method.
    F(theta, r^k) = f(theta) + (r^k / 2) * sum g_eq(theta)^2
                             + (r^k / 2) * sum max(0, g_ineq(theta))^2
    Solve inner unconstrained subproblem using Participant 1's `marquardt` or `dfp`
    (starting from the previous outer solution theta^{k}).
    """
    raise NotImplementedError("Task of Participant 2 (see HANDOFF_PARTICIPANT_2.md)")


def log_barrier_frisch(
    problem: LogisticScoringProblem,
    x0_strict: np.ndarray,
    r0: float = 0.5,
    C: float = 0.2,
    eps: float = 1e-6,
    max_outer: int = 12,
) -> OptimizationResult:
    """
    MO_10: Logarithmic barrier function (Frisch) for inequality constraints
    + external quadratic penalty for equality constraint sum(w) - 1 = 0 (mixed case):
    F(theta, r^k) = f(theta) - r^k * sum ln(-g_ineq_j(theta))
                             + (1 / (2 * r^k)) * sum g_eq(theta)^2
    Requires strictly feasible start g_ineq(x0_strict) < 0 (e.g., w_i = 1/8).
    """
    raise NotImplementedError("Task of Participant 2 (see HANDOFF_PARTICIPANT_2.md)")


def augmented_lagrangian(
    problem: LogisticScoringProblem,
    x0: np.ndarray,
    r0: float = 2.0,
    C: float = 3.0,
    eps: float = 1e-6,
    max_outer: int = 20,
) -> OptimizationResult:
    """
    MO_11: Method of Multipliers (Modified Lagrangian):
    L(theta, lam^k, mu^k, r^k) = f(theta)
        + lam^T g_eq(theta) + (r^k/2) ||g_eq(theta)||^2
        + (1/(2*r^k)) * sum( max(0, mu_j + r^k g_ineq_j(theta))^2 - mu_j^2 )
    Update multipliers each outer step:
        lam^{k+1} = lam^k + r^k * g_eq(theta*)
        mu_j^{k+1} = max(0, mu_j^k + r^k * g_ineq_j(theta*))
    """
    raise NotImplementedError("Task of Participant 2 (see HANDOFF_PARTICIPANT_2.md)")


def projected_gradient_rosen(
    problem: LogisticScoringProblem,
    x0: np.ndarray,
    eps: float = 1e-6,
    max_iter: int = 2000,
) -> OptimizationResult:
    """
    MO_12: Projected Gradient Descent (Rosen / PGD) on the InDan simplex.
    Can implement Rosen active-set projection matrix P = E - A_k^T (A_k A_k^T)^{-1} A_k
    AND/OR Euclidean projection `project_theta_feasible` with line search (Armijo / Golden Section).
    """
    raise NotImplementedError("Task of Participant 2 (see HANDOFF_PARTICIPANT_2.md)")


def scipy_slsqp_baseline(
    problem: LogisticScoringProblem,
    x0: np.ndarray,
    eps: float = 1e-9,
    max_iter: int = 500,
) -> OptimizationResult:
    """MO_12 reference solver: `scipy.optimize.minimize(..., method='SLSQP')`."""
    raise NotImplementedError("Task of Participant 2 (see HANDOFF_PARTICIPANT_2.md)")


def check_kkt(
    problem: LogisticScoringProblem,
    theta: np.ndarray,
    lam_eq: np.ndarray,
    mu_ineq: np.ndarray,
    tol: float = 1e-4,
) -> dict:
    """
    MO_4 (PDF): Verify Karush-Kuhn-Tucker necessary & sufficient conditions:
        1. Stationarity: ||grad f + J_eq^T lam_eq + J_ineq^T mu_ineq|| <= tol
        2. Primal feasibility: ||g_eq||_inf <= tol and max(g_ineq) <= tol
        3. Dual feasibility: min(mu_ineq) >= -tol
        4. Complementary slackness: max |mu_ineq_j * g_ineq_j| <= tol
    """
    raise NotImplementedError("Task of Participant 2 (see HANDOFF_PARTICIPANT_2.md)")
