from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.distance import cdist


TAUS = (0.10, 0.25, 0.50, 0.75, 0.90)


def rbf(x: np.ndarray, z: np.ndarray, variance: float) -> np.ndarray:
    return np.exp(-(cdist(x, z, metric="sqeuclidean")) / (2.0 * variance))


def metrics(y: np.ndarray, pred: np.ndarray, tau: float) -> dict[str, float]:
    error = y - pred
    return {
        "risk": float(np.mean(np.maximum(tau * error, (tau - 1) * error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "mape": float(np.mean(np.abs(error) / (np.abs(y) + 1e-8))),
    }


@dataclass
class KernelQuantileModel:
    x: np.ndarray
    coef: np.ndarray
    intercept: float
    variance: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return rbf(x, self.x, self.variance) @ self.coef + self.intercept


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, tau: float) -> float:
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    return float(values[np.searchsorted(np.cumsum(weights) / weights.sum(), tau)])


def fit_svqr(
    x: np.ndarray,
    y: np.ndarray,
    tau: float,
    c: float = 128.0,
    variance: float = 0.3,
    sample_weight: np.ndarray | None = None,
    weight_scale: str = "probability",
) -> KernelQuantileModel:
    """Kernel SVQR dual, solved with OSQP; weights alter sample box bounds."""
    n = len(y)
    # Standard SVQR uses unit box weights.  Ada-WSVQR uses the normalized
    # probability vector q exactly as stated in the manuscript (sum(q)=1).
    if sample_weight is None:
        weights = np.ones(n)
    else:
        weights = sample_weight / sample_weight.sum()
        if weight_scale == "mean_one":
            weights = weights * n
        elif weight_scale != "probability":
            raise ValueError("weight_scale must be 'probability' or 'mean_one'")
    kernel = rbf(x, x, variance)
    p = sparse.csc_matrix((kernel + kernel.T) / 2 + np.eye(n) * 1e-7)
    q = -y.astype(float)
    a = sparse.vstack([sparse.eye(n), np.ones((1, n))], format="csc")
    lower = np.r_[-c * (1 - tau) * weights, 0.0]
    upper = np.r_[c * tau * weights, 0.0]
    solver = osqp.OSQP()
    solver.setup(P=p, q=q, A=a, l=lower, u=upper, verbose=False, polishing=False)
    result = solver.solve()
    if result.info.status_val not in (1, 2):
        raise RuntimeError(f"OSQP failed: {result.info.status}")
    coef = result.x
    residual = y - kernel @ coef
    intercept = _weighted_quantile(residual, weights, tau)
    return KernelQuantileModel(x=x.copy(), coef=coef, intercept=intercept, variance=variance)


def fit_ada_wsvqr(
    x: np.ndarray,
    y: np.ndarray,
    tau: float,
    c: float = 128.0,
    variance: float = 0.3,
    rounds: int = 5,
    loss_scale_quantile: float = 0.90,
    epsilon_min: float = 1e-12,
    learner_weight_clip: float = 10.0,
    weight_floor: float = 1e-12,
    weight_scale: str = "probability",
) -> list[tuple[float, KernelQuantileModel]]:
    """Algorithm 1 in the manuscript (AdaBoost.R2 with pinball loss)."""
    weights = np.full(len(y), 1.0 / len(y))
    ensemble: list[tuple[float, KernelQuantileModel]] = []
    for _ in range(rounds):
        model = fit_svqr(x, y, tau, c, variance, weights, weight_scale=weight_scale)
        residual = y - model.predict(x)
        loss = np.maximum(tau * residual, (tau - 1) * residual)
        scale = max(float(np.quantile(loss, loss_scale_quantile)), epsilon_min)
        normalized_error = np.minimum(loss / scale, 1.0)
        risk = float(np.dot(weights, normalized_error))
        if risk >= 0.5:
            # Algorithm 1 returns the last weak predictor when no positive
            # ensemble weight is available.
            if not ensemble:
                ensemble.append((0.0, model))
            break
        risk = max(risk, epsilon_min)
        update_factor = risk / max(1.0 - risk, epsilon_min)
        learner_weight = min(max(np.log(1.0 / update_factor), 0.0), learner_weight_clip)
        ensemble.append((learner_weight, model))
        weights *= update_factor ** (1.0 - normalized_error)
        weights = np.maximum(weights, weight_floor)
        weights /= weights.sum()
    return ensemble


def predict_ensemble(ensemble: list[tuple[float, KernelQuantileModel]], x: np.ndarray) -> np.ndarray:
    if not ensemble:
        raise RuntimeError("Ada-WSVQR did not produce a weak learner")
    alpha = np.array([item[0] for item in ensemble])
    predictions = np.column_stack([item[1].predict(x) for item in ensemble])
    if float(alpha.sum()) == 0.0:
        return predictions[:, -1]
    return predictions @ (alpha / alpha.sum())
