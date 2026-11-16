"""Comparison helper: every failure says what was obtained and what was expected."""

from __future__ import annotations

import numpy as np


def check_close(got, expected, *, atol: float = 0.0, rtol: float = 1e-12, what: str = "value") -> None:
    got_a = np.asarray(got, dtype=np.float64)
    exp_a = np.asarray(expected, dtype=np.float64)
    if got_a.shape != exp_a.shape:
        raise AssertionError(f"ECHEC {what}: shape obtenue {got_a.shape}, shape attendue {exp_a.shape}")
    if not np.allclose(got_a, exp_a, atol=atol, rtol=rtol):
        raise AssertionError(
            f"ECHEC {what}: obtenu {got_a.tolist()}, attendu {exp_a.tolist()} (atol={atol}, rtol={rtol})"
        )


def check_equal(got, expected, *, what: str = "value") -> None:
    got_a = np.asarray(got)
    exp_a = np.asarray(expected)
    if got_a.shape != exp_a.shape or not np.array_equal(got_a, exp_a):
        raise AssertionError(f"ECHEC {what}: obtenu {got_a.tolist()}, attendu {exp_a.tolist()}")
