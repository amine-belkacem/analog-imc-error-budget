"""One analog matrix-vector product, end to end: DAC -> crossbar -> ADC -> digital rescale.

y = W @ x is computed as
    v = DAC(x) / x_max * v_read                  (row voltages)
    I = v @ (G+ - G-) = v @ (scale * W.T)        (differential column currents)
    y = ADC(I) * x_max / (v_read * scale)        (back to weight * input units)
With every converter disabled and no wire resistance, the result equals W @ x up
to float64 rounding. With wire resistance, G+ and G- are replaced by their
effective matrices (imcsim.nodal), computed once when the layer is programmed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from imcsim.converters import InputDAC, MidRiseADC
from imcsim.mapping import ConductanceRange, map_weights
from imcsim.nodal import effective_conductance


@dataclass(frozen=True)
class AnalogMVMConfig:
    g_range: ConductanceRange
    v_read: float
    """Row voltage (V) for a full-scale input."""
    x_max: float
    """Input full scale: inputs are clipped to [0, x_max], or [-x_max, x_max] if signed_inputs."""
    signed_inputs: bool = False
    dac_bits: int | None = None
    adc_bits: int | None = None
    adc_full_scale: float | None = None
    """ADC range is [-adc_full_scale, +adc_full_scale] in amperes. None means the
    worst case rows * (g_max - g_min) * v_read, which never clips but wastes codes."""
    n_levels: int | None = None
    w_max: float | None = None
    r_wire: float = 0.0
    """Resistance (ohm) of one wire segment between neighbouring cells, rows and columns alike."""

    def __post_init__(self) -> None:
        if not np.isfinite(self.r_wire) or self.r_wire < 0.0:
            raise ValueError(f"r_wire must be finite and >= 0 ohm, got {self.r_wire}")
        if not np.isfinite(self.v_read) or self.v_read <= 0.0:
            raise ValueError(f"v_read must be finite and > 0 V, got {self.v_read}")
        if not np.isfinite(self.x_max) or self.x_max <= 0.0:
            raise ValueError(f"x_max must be finite and > 0, got {self.x_max}")
        if self.adc_full_scale is not None and not self.adc_full_scale > 0.0:
            raise ValueError(f"adc_full_scale must be > 0 A, got {self.adc_full_scale}")


class AnalogMVM:
    """A weight matrix (out, in) programmed once, then read many times."""

    def __init__(self, weights: np.ndarray, config: AnalogMVMConfig) -> None:
        self.config = config
        self.dw = map_weights(weights, config.g_range, w_max=config.w_max, n_levels=config.n_levels)
        rows = self.dw.shape[0]
        # G+ and G- sit in two separate arrays with the same wires. With r_wire = 0
        # the effective matrices are the conductances themselves.
        self.t_pos = effective_conductance(self.dw.g_pos, config.r_wire)
        self.t_neg = effective_conductance(self.dw.g_neg, config.r_wire)

        self.dac = (
            InputDAC(config.dac_bits, config.x_max, config.signed_inputs)
            if config.dac_bits is not None
            else None
        )
        self.adc = None
        if config.adc_bits is not None:
            full_scale = config.adc_full_scale
            if full_scale is None:
                full_scale = rows * config.g_range.span * config.v_read
            self.adc = MidRiseADC(config.adc_bits, -full_scale, full_scale)

    @property
    def output_per_ampere(self) -> float:
        """Digital output units per ampere of differential column current."""
        return self.config.x_max / (self.config.v_read * self.dw.scale)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        cfg = self.config
        x = np.asarray(x, dtype=np.float64)
        lowest = -cfg.x_max if cfg.signed_inputs else 0.0
        x = np.clip(x, lowest, cfg.x_max)
        if self.dac is not None:
            x = self.dac(x)

        v = x / cfg.x_max * cfg.v_read
        currents = v @ self.t_pos - v @ self.t_neg
        if self.adc is not None:
            currents = self.adc(currents)
        return currents * self.output_per_ampere
