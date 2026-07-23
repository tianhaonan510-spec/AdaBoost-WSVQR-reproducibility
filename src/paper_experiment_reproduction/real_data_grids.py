"""Stable variance grids used by the formal real-data experiments."""

from __future__ import annotations

from itertools import product

from .real_data_common import LPQR_GRID, grid_for as original_grid_for


SINGLE_VARIANCES = (
    0.0625, 0.125, 0.25, 0.5, 1.0, 2.0,
    4.0, 8.0, 16.0, 32.0, 64.0,
)
TWIN_VARIANCES = SINGLE_VARIANCES[:-1]
TWIN_METHODS = {"TSVQR", "Ada-TSVQR"}


def stable_grid(method: str):
    if method == "LPQR-local-linear":
        return tuple((value,) for value in LPQR_GRID)
    original = original_grid_for(method)
    variances = TWIN_VARIANCES if method in TWIN_METHODS else SINGLE_VARIANCES
    other_values = sorted({tuple((*params[:1], *params[2:])) for params in original})
    return tuple(
        (other[0], variance, *other[1:])
        for other, variance in product(other_values, variances)
    )
