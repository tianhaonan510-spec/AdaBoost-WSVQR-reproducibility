from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import osqp
from scipy import sparse

from .core import rbf


@dataclass
class TSVQRModel:
    x: np.ndarray
    lower_coef: np.ndarray
    upper_coef: np.ndarray
    lower_intercept: float
    upper_intercept: float
    variance: float

    def predict_bounds(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        kernel = rbf(x, self.x, self.variance)
        lower = kernel @ self.lower_coef + self.lower_intercept
        upper = kernel @ self.upper_coef + self.upper_intercept
        return lower, upper

    def predict(self, x: np.ndarray) -> np.ndarray:
        lower, upper = self.predict_bounds(x)
        return 0.5 * (lower + upper)


def _box_qp(
    matrix: np.ndarray, linear: np.ndarray, upper: np.ndarray,
    solver_ridge: float = 1e-8,
) -> np.ndarray:
    n = len(linear)
    solver = osqp.OSQP()
    solver.setup(
        P=sparse.csc_matrix((matrix + matrix.T) / 2 + np.eye(n) * solver_ridge),
        q=linear,
        A=sparse.eye(n, format="csc"),
        l=np.zeros(n),
        u=upper,
        verbose=False,
        polishing=False,
    )
    result = solver.solve()
    if result.info.status_val not in (1, 2):
        raise RuntimeError(f"TSVQR QP failed: {result.info.status}")
    return result.x


def fit_weighted_tsvqr(
    x: np.ndarray,
    y: np.ndarray,
    tau: float,
    c1: float,
    c2: float,
    variance: float,
    epsilon1: float = 0.01,
    epsilon2: float = 0.01,
    sample_weight: np.ndarray | None = None,
    solver_ridge: float = 1e-8,
) -> TSVQRModel:
    """Weighted extension of Ye et al. (2024), equations (8)--(12).

    Probability weights enter both empirical terms. There is no equality
    constraint because the intercept is part of the regularized vector u.
    """
    n = len(y)
    # Ye et al. (2024), Eqs. (16)--(17), use e (not e/n) for ordinary
    # TSVQR.  The manuscript's adaptive extension instead uses probability
    # weights q_i and the box constraint C q_i; keep those definitions
    # distinct rather than silently applying one normalization to both.
    q = np.ones(n) if sample_weight is None else sample_weight / sample_weight.sum()
    kernel = rbf(x, x, variance)
    # Ye et al. (2024), Eq. (16)--(17): H H^T = K(A,A^T) + ee^T.
    # K is already the feature-space Gram matrix; multiplying K @ K would
    # incorrectly apply the feature map twice.
    gram = kernel + np.ones((n, n))
    d_lower = c1 * tau * (gram @ q) - y + epsilon1
    d_upper = c2 * (1 - tau) * (gram @ q) + y + epsilon2
    alpha = _box_qp(gram, -d_lower, c1 * q, solver_ridge)
    alpha_star = _box_qp(gram, -d_upper, c2 * q, solver_ridge)
    lower_coef = c1 * tau * q - alpha
    upper_coef = alpha_star - c2 * (1 - tau) * q
    return TSVQRModel(
        x=x.copy(),
        lower_coef=lower_coef,
        upper_coef=upper_coef,
        lower_intercept=float(lower_coef.sum()),
        upper_intercept=float(upper_coef.sum()),
        variance=variance,
    )


def fit_ada_tsvqr(
    x: np.ndarray,
    y: np.ndarray,
    tau: float,
    c1: float,
    c2: float,
    variance: float,
    rounds: int = 10,
    loss_scale_quantile: float = 0.90,
    solver_ridge: float = 1e-8,
) -> list[tuple[float, TSVQRModel]]:
    weights = np.full(len(y), 1.0 / len(y))
    ensemble: list[tuple[float, TSVQRModel]] = []
    for _ in range(rounds):
        model = fit_weighted_tsvqr(
            x, y, tau, c1, c2, variance, sample_weight=weights,
            solver_ridge=solver_ridge,
        )
        residual = y - model.predict(x)
        loss = np.maximum(tau * residual, (tau - 1) * residual)
        scale = max(float(np.quantile(loss, loss_scale_quantile)), 1e-12)
        normalized = np.minimum(loss / scale, 1.0)
        risk = float(weights @ normalized)
        if risk >= 0.5:
            if not ensemble:
                ensemble.append((0.0, model))
            break
        risk = max(risk, 1e-12)
        beta = risk / (1 - risk)
        learner_weight = min(max(np.log(1 / beta), 0.0), 10.0)
        ensemble.append((learner_weight, model))
        weights *= beta ** (1 - normalized)
        weights = np.maximum(weights, 1e-12)
        weights /= weights.sum()
    return ensemble


def predict_tsvqr_ensemble(ensemble, x):
    predictions = np.column_stack([model.predict(x) for _, model in ensemble])
    weights = np.array([weight for weight, _ in ensemble])
    return predictions[:, -1] if weights.sum() == 0 else predictions @ (weights / weights.sum())
