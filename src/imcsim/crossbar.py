"""Ideal crossbar: Ohm's law in each cell, Kirchhoff's current law on each column.

Row i is driven at voltage v_i, column j is held at virtual ground by its sense
amplifier, so cell (i, j) carries v_i * G_ij and the column collects
I_j = sum_i v_i * G_ij. That is a vector-matrix product done by the circuit.

Wire resistance is ignored here on purpose; milestone 1 adds a nodal solver for it.
"""

from __future__ import annotations

import numpy as np

from imcsim.mapping import DifferentialWeights


def column_currents(v_rows: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Column currents (A) for row voltages v_rows (..., rows) and conductances g (rows, cols)."""
    v = np.asarray(v_rows, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if g.ndim != 2:
        raise ValueError(f"g must be 2-D (rows, cols), got shape {g.shape}")
    if v.shape[-1] != g.shape[0]:
        raise ValueError(f"{v.shape[-1]} row voltages for a crossbar with {g.shape[0]} rows")
    return v @ g


def differential_currents(v_rows: np.ndarray, dw: DifferentialWeights) -> np.ndarray:
    """I+ - I- for a differential pair of crossbars sharing the same row voltages."""
    return column_currents(v_rows, dw.g_pos) - column_currents(v_rows, dw.g_neg)
