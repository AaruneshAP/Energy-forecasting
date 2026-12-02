"""Forecast metrics: MASE, pinball loss, quantile-approximated CRPS, interval coverage.

All functions take numpy-like arrays of equal length (one entry per scored hour) and ignore nothing:
callers must drop missing hours first (the backtest scores only hours where every model has a value).
"""
from __future__ import annotations

import numpy as np

PINBALL_TAUS = (0.1, 0.5, 0.9)


def mase_scale(y, m: int = 24) -> float:
    """In-sample MAE of the seasonal-naive forecast with period `m`: mean |y_t - y_{t-m}|.

    Pairs where either value is NaN are excluded (not filled). Raises if no pair is usable.
    """
    y = np.asarray(y, dtype=float)
    if len(y) <= m:
        raise ValueError("history shorter than the seasonal period")
    d = np.abs(y[m:] - y[:-m])
    d = d[~np.isnan(d)]
    if d.size == 0:
        raise ValueError("no usable pairs for the MASE scale")
    return float(d.mean())


def mase(y, f, scale) -> float:
    """Mean over hours of |y - f| / scale. `scale` is a scalar or a per-hour array (each hour carries the
    in-sample seasonal-naive MAE of its own forecast origin)."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.mean(np.abs(y - f) / np.asarray(scale, float)))


def pinball_loss(y, q, tau: float) -> float:
    """Mean pinball (quantile) loss of quantile forecast `q` at level `tau`."""
    e = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(np.maximum(tau * e, (tau - 1.0) * e)))


def avg_pinball(y, quantiles: dict, taus=PINBALL_TAUS) -> float:
    """Average of the pinball loss over `taus` (default 0.1, 0.5, 0.9). `quantiles` maps tau -> forecast."""
    return float(np.mean([pinball_loss(y, quantiles[t], t) for t in taus]))


def crps_weights(taus) -> dict:
    """Midpoint-rule weights on [0, 1]: each level owns the interval between the midpoints to its neighbours
    (the outermost levels extend to 0 and 1). Weights sum to 1."""
    t = np.sort(np.asarray(list(taus), float))
    edges = np.concatenate([[0.0], (t[:-1] + t[1:]) / 2.0, [1.0]])
    return dict(zip(t.tolist(), np.diff(edges).tolist()))


def crps_quantile(y, quantiles: dict) -> float:
    """CRPS approximated from quantile forecasts.

    CRPS(F, y) = 2 * integral_0^1 pinball_tau(F^-1(tau), y) dtau. The integral is replaced by a midpoint-rule sum
    over the available quantile levels, CRPS ~= 2 * sum_i w_i * pinball_{tau_i}, with weights from `crps_weights`.
    For a point forecast (all quantiles equal) this equals the MAE exactly.
    """
    w = crps_weights(quantiles.keys())
    return float(2.0 * sum(w[t] * pinball_loss(y, quantiles[t], t) for t in w))


def coverage(y, lo, hi) -> float:
    """Share of observations inside the closed interval [lo, hi]."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))
