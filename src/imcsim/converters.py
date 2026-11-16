"""Data converters at the edges of the crossbar.

InputDAC turns a digital activation into a row voltage. It is mid-tread, so an
input of exactly 0 (very common after ReLU) gives exactly 0 V.

MidRiseADC reads a column current. It truncates like a SAR or flash converter
(code = floor((x - lo) / step)) and the digital side reads code c as the centre
of its bin, lo + (c + 0.5) * step. Inside the range the error is at most step / 2;
outside it the converter saturates at code 0 or 2**bits - 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _check_bits(bits: int, minimum: int) -> None:
    if not isinstance(bits, (int, np.integer)) or isinstance(bits, bool) or bits < minimum:
        raise ValueError(f"bits must be an integer >= {minimum}, got {bits!r}")


@dataclass(frozen=True)
class MidRiseADC:
    bits: int
    lo: float
    hi: float

    def __post_init__(self) -> None:
        _check_bits(self.bits, 1)
        if not (np.isfinite(self.lo) and np.isfinite(self.hi)) or self.hi <= self.lo:
            raise ValueError(f"ADC range must satisfy lo < hi, got [{self.lo}, {self.hi}]")

    @property
    def n_codes(self) -> int:
        return 2**self.bits

    @property
    def step(self) -> float:
        return (self.hi - self.lo) / self.n_codes

    def codes(self, x: np.ndarray) -> np.ndarray:
        raw = np.floor((np.asarray(x, dtype=np.float64) - self.lo) / self.step)
        return np.clip(raw, 0, self.n_codes - 1).astype(np.int64)

    def reconstruct(self, codes: np.ndarray) -> np.ndarray:
        return self.lo + (np.asarray(codes, dtype=np.float64) + 0.5) * self.step

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.reconstruct(self.codes(x))


@dataclass(frozen=True)
class InputDAC:
    """Quantize inputs in [0, x_max] (or [-x_max, x_max] when signed) to 2**bits levels.

    The signed DAC is symmetric, 2**(bits-1) - 1 levels on each side, so it needs
    at least 2 bits. Inputs outside the range saturate, as a real DAC would.
    """

    bits: int
    x_max: float
    signed: bool = False

    def __post_init__(self) -> None:
        _check_bits(self.bits, 2 if self.signed else 1)
        if not np.isfinite(self.x_max) or self.x_max <= 0.0:
            raise ValueError(f"x_max must be finite and > 0, got {self.x_max}")

    @property
    def levels(self) -> int:
        """Number of steps between 0 and x_max."""
        return 2 ** (self.bits - 1) - 1 if self.signed else 2**self.bits - 1

    def __call__(self, x: np.ndarray) -> np.ndarray:
        lowest = -self.levels if self.signed else 0
        k = np.clip(np.round(np.asarray(x, dtype=np.float64) / self.x_max * self.levels), lowest, self.levels)
        return k / self.levels * self.x_max
