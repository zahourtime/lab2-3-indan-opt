"""
Shared optimization problem contract for Lab 2-3 (InDan weight calibration).

Both Participant 1 (unconstrained methods: MO_5, MO_7, MO_8, MO_9) and
Participant 2 (constrained methods: MO_4, MO_10, MO_11, MO_12) MUST use this
module so all methods optimize the EXACT SAME objective function f(theta)
with identical gradients, Hessians, starting points, and constraint definitions.

Parameter vector theta in R^9:
    theta = [w_0, w_1, ..., w_7, b]
where:
    w_0..w_7 — weights of the 8 InDan scoring criteria:
        0: license, 1: audit, 2: sla, 3: api       (Execution group)
        4: mpc, 5: multichain, 6: policy, 7: pqc   (Vision group)
    b        — intercept / negative decision threshold (baseline b = -3.5)

Objective (L2-regularized Logistic Loss — strictly convex on R^9):
    z_i(theta) = scale * (x_i^T w + b)
    f(theta)   = (1/N) * sum_{i=1}^N [ log(1 + exp(z_i)) - y_i * z_i ]
                 + (lam / 2) * ||w||_2^2 + (lam_b / 2) * b^2

Constraints for Stage B (InDan simplex interpretability):
    Equality:   g_eq(theta)   = sum_{j=0}^7 w_j - 1 = 0
    Inequality: g_ineq(theta) = -w_j <= 0   (j = 0..7)
    Optional regulatory floor (variant `with_reg_floor=True`):
                g_reg_0(theta) = 0.15 - w_0 <= 0   (license >= 15%)
                g_reg_1(theta) = 0.10 - w_1 <= 0   (audit   >= 10%)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FEATURES = [
    "license",
    "audit",
    "sla",
    "api",
    "mpc",
    "multichain",
    "policy",
    "pqc",
]
N_WEIGHTS = len(FEATURES)
N_PARAMS = N_WEIGHTS + 1  # 8 weights + intercept b

# Exact InDan baseline from portal-data.json: 50% Execution + 50% Vision, threshold = 3.5
INDAN_EXEC_WEIGHTS = np.array([0.30, 0.25, 0.25, 0.20, 0.0, 0.0, 0.0, 0.0])
INDAN_VIS_WEIGHTS = np.array([0.0, 0.0, 0.0, 0.0, 0.35, 0.25, 0.20, 0.20])
INDAN_MANUAL_WEIGHTS = 0.5 * INDAN_EXEC_WEIGHTS + 0.5 * INDAN_VIS_WEIGHTS
INDAN_MANUAL_THRESHOLD = 3.5
INDAN_MANUAL_THETA = np.concatenate([INDAN_MANUAL_WEIGHTS, [-INDAN_MANUAL_THRESHOLD]])

# Uniform feasible starting point w^0 = (1/8, ..., 1/8, -3.5)
DEFAULT_X0 = np.concatenate([np.full(N_WEIGHTS, 1.0 / N_WEIGHTS), [-3.5]])
DEFAULT_SCALE = 3.0
DEFAULT_LAMBDA = 0.01
DEFAULT_LAMBDA_B = 1e-4

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-np.minimum(z[pos], 500.0)))
    ez = np.exp(np.maximum(z[neg], -500.0))
    out[neg] = ez / (1.0 + ez)
    return out


def softplus(z: np.ndarray) -> np.ndarray:
    """Numerically stable log(1 + exp(z))."""
    return np.logaddexp(0.0, z)


@dataclass
class OptimizationResult:
    """Unified return object for BOTH unconstrained and constrained methods."""

    method: str
    theta: np.ndarray
    f_val: float
    grad_norm: float
    iterations: int
    n_f_evals: int
    n_grad_evals: int
    n_hess_evals: int
    elapsed_sec: float
    converged: bool
    stop_reason: str
    eq_violation: float = 0.0
    ineq_violation: float = 0.0
    f_history: list[float] = field(default_factory=list)
    grad_norm_history: list[float] = field(default_factory=list)
    time_history: list[float] = field(default_factory=list)
    theta_history: list[np.ndarray] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def weights(self) -> np.ndarray:
        return self.theta[:N_WEIGHTS]

    @property
    def bias(self) -> float:
        return float(self.theta[N_WEIGHTS])


def load_splits(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load full dataset, train split, and test split."""
    d = data_dir or DATA_DIR
    full_df = pd.read_csv(d / "indan_vendors_dataset.csv")
    train_df = pd.read_csv(d / "train.csv")
    test_df = pd.read_csv(d / "test.csv")
    return full_df, train_df, test_df


def extract_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Extract feature matrix X in [1, 5]^{N x 8} and binary target y in {0, 1}^N."""
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["y_buy"].to_numpy(dtype=float)
    return X, y


class LogisticScoringProblem:
    """
    Strictly convex L2-regularized logistic regression over the 8 InDan criteria.

    Tracks evaluation counts (f, grad, hess) automatically so every method is
    compared fairly on computational cost as well as wall-clock time.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lam: float = DEFAULT_LAMBDA,
        lam_b: float = DEFAULT_LAMBDA_B,
        scale: float = DEFAULT_SCALE,
        with_reg_floor: bool = False,
        license_min: float = 0.15,
        audit_min: float = 0.10,
    ) -> None:
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.n_samples, self.n_features = self.X.shape
        assert self.n_features == N_WEIGHTS, f"Expected {N_WEIGHTS} features, got {self.n_features}"

        # Design matrix [X, 1] for concise vectorized gradient & Hessian
        self.Xa = np.hstack([self.X, np.ones((self.n_samples, 1))])
        self.lam = float(lam)
        self.lam_b = float(lam_b)
        self.scale = float(scale)
        self.with_reg_floor = bool(with_reg_floor)
        self.license_min = float(license_min)
        self.audit_min = float(audit_min)

        self.reg_diag = np.concatenate([np.full(N_WEIGHTS, self.lam), [self.lam_b]])
        self.reset_counters()

    def reset_counters(self) -> None:
        self.n_f_evals = 0
        self.n_grad_evals = 0
        self.n_hess_evals = 0

    def get_counters(self) -> tuple[int, int, int]:
        return self.n_f_evals, self.n_grad_evals, self.n_hess_evals

    def _linear(self, theta: np.ndarray) -> np.ndarray:
        return self.scale * (self.Xa @ theta)

    def f(self, theta: np.ndarray, count: bool = True) -> float:
        """Objective value f(theta) = mean LogLoss + L2 penalty."""
        theta = np.asarray(theta, dtype=float)
        if count:
            self.n_f_evals += 1
        z = self._linear(theta)
        loss = float(np.mean(softplus(z) - self.y * z))
        reg = 0.5 * float(np.dot(self.reg_diag, theta * theta))
        return loss + reg

    def grad(self, theta: np.ndarray, count: bool = True) -> np.ndarray:
        """Exact analytical gradient grad f(theta) in R^9."""
        theta = np.asarray(theta, dtype=float)
        if count:
            self.n_grad_evals += 1
        p = sigmoid(self._linear(theta))
        g_loss = (self.scale / self.n_samples) * (self.Xa.T @ (p - self.y))
        return g_loss + self.reg_diag * theta

    def hess(self, theta: np.ndarray, count: bool = True) -> np.ndarray:
        """Exact analytical Hessian H(theta) in R^{9 x 9}."""
        theta = np.asarray(theta, dtype=float)
        if count:
            self.n_hess_evals += 1
        p = sigmoid(self._linear(theta))
        s = p * (1.0 - p)  # logistic curvature weights in (0, 0.25]
        coeff = (self.scale ** 2) / self.n_samples
        H_loss = coeff * (self.Xa.T * s) @ self.Xa
        return H_loss + np.diag(self.reg_diag)

    def predict_proba(self, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        z = self.scale * (X @ theta[:N_WEIGHTS] + theta[N_WEIGHTS])
        return sigmoid(z)

    def predict(self, X: np.ndarray, theta: np.ndarray, prob_threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X, theta) >= prob_threshold).astype(int)

    # ── Convexity check (MO_9: Sylvester criterion + eigenvalues) ──────────
    def check_convexity(self, theta: np.ndarray) -> dict[str, Any]:
        H = self.hess(theta, count=False)
        minors = [float(np.linalg.det(H[:k, :k])) for k in range(1, H.shape[0] + 1)]
        eigvals = np.linalg.eigvalsh(H)
        is_pd = all(m > 0.0 for m in minors) and float(eigvals.min()) > 0.0
        cond_num = float(eigvals.max() / eigvals.min()) if eigvals.min() > 0 else float("inf")
        return {
            "is_positive_definite": bool(is_pd),
            "leading_minors": minors,
            "eigvals": eigvals.tolist(),
            "lambda_min": float(eigvals.min()),
            "lambda_max": float(eigvals.max()),
            "condition_number": cond_num,
        }

    # ── Finite-difference check for analytical grad & hess ─────────────────
    def verify_derivatives(self, theta: np.ndarray, eps: float = 1e-6) -> dict[str, float]:
        g_exact = self.grad(theta, count=False)
        H_exact = self.hess(theta, count=False)
        n = len(theta)

        g_fd = np.zeros(n)
        for i in range(n):
            e = np.zeros(n)
            e[i] = eps
            g_fd[i] = (self.f(theta + e, count=False) - self.f(theta - e, count=False)) / (2.0 * eps)

        H_fd = np.zeros((n, n))
        for i in range(n):
            e = np.zeros(n)
            e[i] = eps
            H_fd[:, i] = (self.grad(theta + e, count=False) - self.grad(theta - e, count=False)) / (2.0 * eps)

        return {
            "grad_max_abs_err": float(np.max(np.abs(g_exact - g_fd))),
            "hess_max_abs_err": float(np.max(np.abs(H_exact - H_fd))),
        }

    # ── Constraint interface for Participant 2 (standard form: g_eq=0, g_ineq<=0) ──
    def g_eq(self, theta: np.ndarray) -> np.ndarray:
        """Equality constraints g_j(theta) = 0: sum(w_0..w_7) - 1 = 0."""
        return np.array([float(np.sum(theta[:N_WEIGHTS]) - 1.0)])

    def J_eq(self, theta: np.ndarray) -> np.ndarray:
        """Jacobian of equality constraints, shape (1, 9)."""
        J = np.zeros((1, N_PARAMS))
        J[0, :N_WEIGHTS] = 1.0
        return J

    def g_ineq(self, theta: np.ndarray) -> np.ndarray:
        """
        Inequality constraints g_j(theta) <= 0:
            -w_0 <= 0, ..., -w_7 <= 0
            (optional) 0.15 - w_0 <= 0, 0.10 - w_1 <= 0
        """
        w = theta[:N_WEIGHTS]
        ineq = -w
        if self.with_reg_floor:
            ineq = np.concatenate([ineq, [self.license_min - w[0], self.audit_min - w[1]]])
        return ineq

    def J_ineq(self, theta: np.ndarray) -> np.ndarray:
        """Jacobian of inequality constraints, shape (m_ineq, 9)."""
        rows = []
        for j in range(N_WEIGHTS):
            r = np.zeros(N_PARAMS)
            r[j] = -1.0
            rows.append(r)
        if self.with_reg_floor:
            r0 = np.zeros(N_PARAMS)
            r0[0] = -1.0
            r1 = np.zeros(N_PARAMS)
            r1[1] = -1.0
            rows.extend([r0, r1])
        return np.vstack(rows)

    def constraint_violations(self, theta: np.ndarray) -> tuple[float, float]:
        """Return (max |g_eq|, max(0, max g_ineq))."""
        eq_v = float(np.max(np.abs(self.g_eq(theta))))
        ineq_v = float(np.max(np.maximum(0.0, self.g_ineq(theta))))
        return eq_v, ineq_v


def project_simplex(w: np.ndarray, total: float = 1.0) -> np.ndarray:
    """Exact Euclidean projection onto {w >= 0 : sum(w) = total} (Duchi et al., 2008)."""
    v = np.asarray(w, dtype=float)
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - total
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    tau = cssv[cond][-1] / float(rho)
    return np.maximum(v - tau, 0.0)


def project_theta_feasible(theta: np.ndarray, with_reg_floor: bool = False,
                           license_min: float = 0.15, audit_min: float = 0.10) -> np.ndarray:
    """Project parameter vector theta = [w, b] onto the InDan feasible set (b is free)."""
    w = theta[:N_WEIGHTS]
    b = theta[N_WEIGHTS]
    if not with_reg_floor:
        w_proj = project_simplex(w, total=1.0)
    else:
        # Shift lower bounds l = [license_min, audit_min, 0..0], project remainder onto simplex
        lb = np.zeros(N_WEIGHTS)
        lb[0] = license_min
        lb[1] = audit_min
        rem = 1.0 - float(np.sum(lb))
        w_proj = lb + project_simplex(w - lb, total=rem)
    return np.concatenate([w_proj, [b]])
