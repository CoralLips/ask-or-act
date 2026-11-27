"""One-parameter temperature calibration for finite probability distributions."""

import numpy as np


DEFAULT_TEMPERATURE_GRID = (
    0.15, 0.20, 0.25, 0.35, 0.50, 0.65, 0.80, 1.00, 1.25, 1.60, 2.00, 2.50, 3.00
)


def calibrate_probs(probs, temperature):
    """Apply temperature scaling to a 1D or 2D array of finite probability vectors.

    Preserves exact zero entries (e.g. masked non-candidates) and renormalizes
    strictly positive support so every output row sums to 1.
    """
    t = float(temperature)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError("temperature must be finite and positive")
    arr = np.asarray(probs, dtype=float)
    if arr.ndim not in (1, 2) or not arr.size or not np.isfinite(arr).all() or (arr < 0.0).any():
        raise ValueError("probs must be a finite nonnegative 1D or 2D array")
    is_1d = arr.ndim == 1
    mat = arr[None, :] if is_1d else arr
    if not np.allclose(mat.sum(axis=1), 1.0, rtol=0.0, atol=1e-9):
        raise ValueError("each probability distribution must sum to one")
    if t == 1.0:
        out = mat.copy()
    else:
        mask = mat > 0.0
        if not np.all(mask.any(axis=1)):
            raise ValueError("each probability distribution must have positive support")
        out = np.zeros_like(mat)
        # Scale log-probabilities strictly on active support to avoid leaking mass into zeros.
        log_p = np.where(mask, np.log(np.where(mask, mat, 1.0)) / t, -np.inf)
        row_max = np.max(log_p, axis=1, keepdims=True)
        weights = np.where(mask, np.exp(log_p - row_max), 0.0)
        out = weights / weights.sum(axis=1, keepdims=True)
    return out[0] if is_1d else out


class TemperatureCalibrator:
    """Fits a single positive temperature minimizing negative log-likelihood."""

    def __init__(self, temperature=1.0, grid=DEFAULT_TEMPERATURE_GRID):
        t = float(temperature)
        if not np.isfinite(t) or t <= 0.0:
            raise ValueError("temperature must be finite and positive")
        g = tuple(float(x) for x in grid)
        if not g or any((not np.isfinite(x)) or x <= 0.0 for x in g):
            raise ValueError("grid must contain finite positive temperatures")
        self.temperature = t
        self.grid = g

    def fit(self, probs, targets):
        """Select the grid temperature minimizing mean NLL on (probs, targets)."""
        mat = np.asarray(probs, dtype=float)
        idx = np.asarray(targets, dtype=int)
        if mat.ndim != 2 or not len(mat):
            raise ValueError("probs must be a nonempty 2D array")
        if idx.ndim != 1 or len(idx) != len(mat) or (idx < 0).any() or (idx >= mat.shape[1]).any():
            raise ValueError("targets must be valid 1D column indices matching probs")
        rows = np.arange(len(mat))
        best_t, best_nll = self.grid[0], float("inf")
        for candidate in self.grid:
            scaled = calibrate_probs(mat, candidate)
            nll = float(-np.log(np.maximum(scaled[rows, idx], 1e-300)).mean())
            if nll < best_nll - 1e-12:
                best_t, best_nll = candidate, nll
        self.temperature = best_t
        return self

    def transform(self, probs):
        """Return temperature-calibrated probability distribution(s)."""
        return calibrate_probs(probs, self.temperature)
