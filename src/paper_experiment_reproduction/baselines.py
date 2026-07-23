"""Literature-aligned baseline quantile regressors."""

from __future__ import annotations

import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import linprog, minimize_scalar

from .core import KernelQuantileModel, fit_svqr, rbf


def fit_epsilon_svqr(
    x: np.ndarray,
    y: np.ndarray,
    tau: float,
    c: float,
    variance: float,
    epsilon: float,
) -> KernelQuantileModel:
    """Anand et al. (2020), asymmetric epsilon-SVQR, Eq. (29)."""
    if epsilon < 0:
        raise ValueError("epsilon must be nonnegative")
    n = len(y)
    kernel = rbf(x, x, variance)
    block = np.block([[kernel, -kernel], [-kernel, kernel]])
    linear = np.r_[
        -y + (1.0 - tau) * epsilon,
        y + tau * epsilon,
    ]
    equality = np.r_[np.ones(n), -np.ones(n)][None, :]
    constraints = sparse.vstack([sparse.eye(2 * n), equality], format="csc")
    lower = np.r_[np.zeros(2 * n), 0.0]
    upper = np.r_[
        np.full(n, c * tau),
        np.full(n, c * (1.0 - tau)),
        0.0,
    ]
    solver = osqp.OSQP()
    solver.setup(
        P=sparse.csc_matrix((block + block.T) / 2 + np.eye(2 * n) * 1e-8),
        q=linear,
        A=constraints,
        l=lower,
        u=upper,
        verbose=False,
        polishing=False,
    )
    result = solver.solve()
    if result.info.status_val not in (1, 2):
        raise RuntimeError(f"epsilon-SVQR QP failed: {result.info.status}")
    alpha, beta = result.x[:n], result.x[n:]
    coef = alpha - beta
    without_intercept = kernel @ coef
    residual_base = y - without_intercept
    breakpoints = np.r_[
        residual_base - (1 - tau) * epsilon,
        residual_base + tau * epsilon,
    ]

    def intercept_loss(intercept_value: float) -> float:
        residual = residual_base - intercept_value
        below = tau * np.maximum(residual - (1 - tau) * epsilon, 0.0)
        above = (1 - tau) * np.maximum(-residual - tau * epsilon, 0.0)
        return float(np.sum(below + above))

    margin = max(float(np.ptp(breakpoints)), 1.0)
    optimum = minimize_scalar(
        intercept_loss,
        bounds=(float(breakpoints.min() - margin), float(breakpoints.max() + margin)),
        method="bounded",
        options={"xatol": 1e-10},
    )
    intercept = float(optimum.x)
    return KernelQuantileModel(x.copy(), coef, intercept, variance)


def ascending_weights(n: int, gamma: float) -> np.ndarray:
    """Xu et al. (2015), Eq. (19); weights retain their original scale."""
    if gamma < 0:
        raise ValueError("gamma must be nonnegative")
    index = np.arange(1, n + 1, dtype=float)
    return 2.0 / (1.0 + np.exp(gamma - 2.0 * gamma * index / n))


def fit_svwqr(
    x: np.ndarray,
    y: np.ndarray,
    tau: float,
    c: float,
    variance: float,
    gamma: float,
) -> KernelQuantileModel:
    """Xu et al. (2015) SVWQR with the paper's ascending lag weights."""
    weights = ascending_weights(len(y), gamma)
    # fit_svqr's mean_one representation divides by mean(q); multiplying C
    # by mean(q) restores the exact box bounds C*tau*q_i.
    return fit_svqr(
        x, y, tau, c=c * float(weights.mean()), variance=variance,
        sample_weight=weights, weight_scale="mean_one",
    )


def fit_online_svqr(
    x: np.ndarray,
    y: np.ndarray,
    tau: float,
    c: float,
    variance: float,
    epsilon_ratio: float,
    batch_size: int,
) -> KernelQuantileModel:
    """Incremental Online-SVQR: retain SVs and add each new data block.

    This follows Ye et al. (2021)'s stated incremental sample-selection rule.
    Input row order is consequently part of the model definition.
    """
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2")
    active_x = np.empty((0, x.shape[1]))
    active_y = np.empty(0)
    model = None
    for start in range(0, len(y), batch_size):
        active_x = np.vstack([active_x, x[start:start + batch_size]])
        active_y = np.r_[active_y, y[start:start + batch_size]]
        epsilon = epsilon_ratio * max(float(np.std(active_y, ddof=1)), 1e-8)
        model = fit_epsilon_svqr(active_x, active_y, tau, c, variance, epsilon)
        residual = active_y - model.predict(active_x)
        tolerance = 1e-6 * max(float(np.std(active_y, ddof=1)), 1.0)
        support = (residual >= (1 - tau) * epsilon - tolerance) | (
            residual <= -tau * epsilon + tolerance
        )
        # Preserve at least two points for the next update.
        if support.sum() < 2:
            support[np.argsort(np.abs(residual))[-2:]] = True
        active_x, active_y = active_x[support], active_y[support]
    if model is None:
        raise ValueError("empty training data")
    return model


def predict_local_linear_qr(
    x: np.ndarray,
    y: np.ndarray,
    x_new: np.ndarray,
    tau: float,
    bandwidth: float,
) -> np.ndarray:
    """Multivariate local-linear quantile regression with Gaussian weights."""
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive")
    n = len(y)
    predictions = np.empty(len(x_new))
    for index, target in enumerate(x_new):
        centered = x - target
        # A positive floor prevents effectively unpenalized residual variables
        # from making narrow-bandwidth HiGHS problems numerically singular.
        weights = np.maximum(
            np.exp(-0.5 * np.sum((centered / bandwidth) ** 2, axis=1)), 1e-12
        )
        design = np.column_stack([np.ones(n), centered])
        # y - X beta = positive - negative.
        equality = np.column_stack([design, np.eye(n), -np.eye(n)])
        coefficient_count = design.shape[1]
        objective = np.r_[
            np.zeros(coefficient_count), tau * weights, (1 - tau) * weights
        ]
        bounds = [(None, None)] * coefficient_count + [(0, None)] * (2 * n)
        result = linprog(
            objective, A_eq=equality, b_eq=y, bounds=bounds, method="highs"
        )
        if not result.success:
            # HiGHS' automatic strategy occasionally reports a numerical
            # solve error for extreme local quantiles; the IPM strategy is a
            # stable fallback for the same, unchanged linear program.
            result = linprog(
                objective, A_eq=equality, b_eq=y, bounds=bounds,
                method="highs-ipm", options={"presolve": False},
            )
        if not result.success:
            raise RuntimeError(f"LPQR linear program failed: {result.message}")
        predictions[index] = result.x[0]
    return predictions
