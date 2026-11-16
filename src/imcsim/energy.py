"""Energy model building blocks. These are model estimates, not measurements.

ADC energy follows the Walden figure of merit: E = FoM_W * 2**ENOB per conversion.
The FoM values themselves come from the Murmann ADC survey (see docs/device_models.md).

Array read energy is the Joule heating of the cells during one read:
cell (i, j) dissipates v_i**2 * G_ij for t_read seconds.
"""

from __future__ import annotations

import numpy as np


def adc_energy_walden(fom_j_per_step: float, enob: float) -> float:
    """Energy of one conversion (J) from a Walden FoM (J per conversion step) and an ENOB."""
    if not np.isfinite(fom_j_per_step) or fom_j_per_step <= 0.0:
        raise ValueError(f"FoM must be finite and > 0 J/step, got {fom_j_per_step}")
    if not np.isfinite(enob) or enob <= 0.0:
        raise ValueError(f"ENOB must be finite and > 0, got {enob}")
    return float(fom_j_per_step * 2.0**enob)


def array_read_energy(v_rows: np.ndarray, g: np.ndarray, t_read: float) -> np.ndarray:
    """Energy (J) dissipated in a crossbar g (rows, cols) for row voltages v_rows (..., rows).

    Columns are assumed at virtual ground, so each cell sees its full row voltage.
    """
    if not np.isfinite(t_read) or t_read <= 0.0:
        raise ValueError(f"t_read must be finite and > 0 s, got {t_read}")
    v = np.asarray(v_rows, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if g.ndim != 2 or v.shape[-1] != g.shape[0]:
        raise ValueError(f"shape mismatch: v {v.shape}, g {g.shape}")
    return t_read * (v**2 @ g.sum(axis=1))
