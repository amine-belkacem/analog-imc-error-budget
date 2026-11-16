"""Map signed weights onto a differential pair of conductances.

A device can only hold a positive conductance, so each weight w uses two
devices and w is proportional to G+ - G-. For w = 0 both devices sit at g_min.
The positive part of w raises G+ and the negative part raises G-, so at most one
device of the pair is above g_min. That keeps the total conductance, and with it
the read power, as low as this mapping allows.

Layout convention: weights follow PyTorch, shape (out_features, in_features).
The crossbar has one row per input and one column per output, so the
conductance matrices have shape (in_features, out_features), i.e. W transposed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Relative slack when checking |w| <= w_max, so that w_max = max(|w|) computed
# in float64 never trips the check because of rounding.
_W_MAX_RTOL = 1e-12


@dataclass(frozen=True)
class ConductanceRange:
    """Programmable conductance window of one device, in siemens."""

    g_min: float
    g_max: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.g_min) and np.isfinite(self.g_max)):
            raise ValueError(f"g_min and g_max must be finite, got {self.g_min}, {self.g_max}")
        if self.g_min < 0.0:
            raise ValueError(f"g_min must be >= 0 S, got {self.g_min}")
        if self.g_max <= self.g_min:
            raise ValueError(f"g_max ({self.g_max}) must be larger than g_min ({self.g_min})")

    @property
    def span(self) -> float:
        return self.g_max - self.g_min


@dataclass(frozen=True)
class DifferentialWeights:
    """Conductances of a programmed layer.

    g_pos - g_neg == scale * W.T, with scale in siemens per weight unit.
    """

    g_pos: np.ndarray
    g_neg: np.ndarray
    scale: float

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, cols) = (in_features, out_features)."""
        return self.g_pos.shape


def quantize_to_levels(x: np.ndarray, full_scale: float, n_levels: int) -> np.ndarray:
    """Snap values in [0, full_scale] to n_levels evenly spaced levels (0 and full_scale included).

    The error is at most half a step, step = full_scale / (n_levels - 1).
    Ties go to the even level (NumPy rounding), which stays within that bound.
    """
    if not isinstance(n_levels, (int, np.integer)) or n_levels < 2:
        raise ValueError(f"n_levels must be an integer >= 2, got {n_levels!r}")
    if full_scale <= 0.0:
        raise ValueError(f"full_scale must be > 0, got {full_scale}")
    step = full_scale / (n_levels - 1)
    return np.clip(np.round(np.asarray(x) / step), 0, n_levels - 1) * step


def map_weights(
    weights: np.ndarray,
    g_range: ConductanceRange,
    *,
    w_max: float | None = None,
    n_levels: int | None = None,
) -> DifferentialWeights:
    """Program a weight matrix (out, in) onto a differential crossbar.

    w_max is the weight that maps to a full g_max - g_min swing. By default it is
    max(|W|), which uses the whole window. n_levels, if given, limits each device
    to that many conductance levels between g_min and g_max.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"weights must be 2-D (out, in), got shape {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights contain NaN or inf")

    largest = float(np.max(np.abs(w))) if w.size else 0.0
    if w_max is None:
        # An all-zero layer has no natural scale; any positive w_max gives the
        # same conductances (everything at g_min), so 1.0 is as good as any.
        w_max = largest if largest > 0.0 else 1.0
    if w_max <= 0.0:
        raise ValueError(f"w_max must be > 0, got {w_max}")
    if largest > w_max * (1.0 + _W_MAX_RTOL):
        raise ValueError(f"max |w| = {largest} exceeds w_max = {w_max}; clip the weights first")

    scale = g_range.span / w_max
    w_t = w.T
    magnitude = np.minimum(np.abs(w_t) * scale, g_range.span)
    if n_levels is not None:
        magnitude = quantize_to_levels(magnitude, g_range.span, n_levels)

    g_pos = g_range.g_min + np.where(w_t > 0.0, magnitude, 0.0)
    g_neg = g_range.g_min + np.where(w_t < 0.0, magnitude, 0.0)
    return DifferentialWeights(g_pos=g_pos, g_neg=g_neg, scale=scale)


def unmap_weights(dw: DifferentialWeights) -> np.ndarray:
    """Weights (out, in) that the programmed conductances actually represent."""
    return (dw.g_pos - dw.g_neg).T / dw.scale
