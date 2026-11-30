import numpy as np
import pytest
from checks import check_close

from imcsim import effective_conductance, first_order_currents, solve_column_currents

MA = 1e-3
UA = 1e-6


def test_single_cell_by_hand():
    # V -- r -- G -- r -- ground: I = V / (1/G + 2r)
    # V = 0.2 V, G = 1 mS, r = 10 ohm -> I = 0.2 / (1000 + 20) = 196.078431... uA
    t = effective_conductance(np.array([[1e-3]]), 10.0)
    check_close(0.2 * t, [[0.2 / 1020.0]], rtol=1e-12, what="1x1 avec fils")


def test_one_row_two_columns_by_hand():
    # G = 1 mS (1 kohm) per cell, r = 1 kohm, V = 1.1 V on the single row.
    # Each column branch: cell 1k + column wire 1k = 2 kohm to ground.
    # Node R1 sees 2k; through the row segment, R0 sees 1k + 2k = 3k in parallel with its own 2k -> 1.2k.
    # R0 = 1.1 * 1.2 / (1 + 1.2) = 0.6 V -> I_col0 = 0.6 / 2k = 0.3 mA, I_col1 = 0.6 / 3k = 0.2 mA
    t = effective_conductance(np.array([[1e-3, 1e-3]]), 1e3)
    check_close(1.1 * t[0], [0.3 * MA, 0.2 * MA], rtol=1e-12, what="1x2 avec fils")


def test_two_rows_one_column_by_hand():
    # Same values, V = [1.1, 0] V. From C1, ground is reached through 1k (output wire)
    # or through cell 1k + row wire 1k back to the 0 V source: 1k || 2k = 2/3 k.
    # Path from V0: 1k + 1k + 1k + 2/3k = 11/3 k -> 0.3 mA ; C1 = 0.3 mA * 2/3 k = 0.2 V
    # Output = current through the last column segment = 0.2 V / 1k = 0.2 mA
    t = effective_conductance(np.array([[1e-3], [1e-3]]), 1e3)
    check_close(np.array([1.1, 0.0]) @ t, [0.2 * MA], rtol=1e-12, what="2x1 avec fils")


def test_no_wire_resistance_gives_conductances():
    g = np.random.default_rng(4).uniform(1e-6, 1e-4, size=(5, 3))
    check_close(effective_conductance(g, 0.0), g, what="T avec r = 0")


def test_tiny_wire_resistance_tends_to_conductances():
    # r*Gmax*N**2 = 1e-6 * 1e-4 * 64 = 6.4e-9, so T must match G to ~1e-8 relative.
    g = np.random.default_rng(5).uniform(1e-6, 1e-4, size=(8, 8))
    check_close(effective_conductance(g, 1e-6), g, rtol=1e-7, what="T avec r -> 0")


def test_effective_matrix_matches_direct_solve():
    # Superposition: one solve per column (effective matrix) vs one solve for the input vector.
    rng = np.random.default_rng(6)
    g = rng.uniform(1e-6, 1e-4, size=(12, 9))
    v = rng.uniform(0.0, 0.2, size=12)
    check_close(v @ effective_conductance(g, 5.0), solve_column_currents(v, g, 5.0), rtol=1e-10, what="T vs solve direct")


def test_ir_drop_only_lowers_currents():
    rng = np.random.default_rng(7)
    g = rng.uniform(1e-6, 1e-4, size=(16, 16))
    v = rng.uniform(0.0, 0.2, size=(20, 16))
    got = v @ effective_conductance(g, 2.0)
    ideal = v @ g
    assert np.all(got > 0.0) and np.all(got < ideal), "ECHEC: avec V >= 0, 0 < I < I ideal attendu"


def test_first_order_single_cell_by_hand():
    # I0 = V G ; drop on the row wire r I0, voltage on the column wire r I0
    # I = G (V - 2 r V G) = V G (1 - 2 r G) = 0.2 mA * (1 - 0.02) = 196.0 uA
    # (exact value 196.078 uA, see test_single_cell_by_hand)
    got = first_order_currents(np.array([0.2]), np.array([[1e-3]]), 10.0)
    check_close(got, [196.0 * UA], rtol=1e-12, what="premier ordre 1x1")


def test_first_order_error_is_second_order_in_r():
    # The first-order model drops terms in r**2, so halving r should divide its error by ~4.
    rng = np.random.default_rng(8)
    g = rng.uniform(1e-6, 1e-4, size=(16, 16))
    v = rng.uniform(0.0, 0.2, size=16)

    def error(r: float) -> float:
        return float(np.max(np.abs(first_order_currents(v, g, r) - v @ effective_conductance(g, r))))

    ratio = error(0.2) / error(0.1)
    assert 3.5 < ratio < 4.5, f"ECHEC rapport d'erreur: obtenu {ratio}, attendu ~4"


def test_first_order_accepts_a_batch():
    g = np.full((3, 2), 1e-4)
    v = np.full((4, 5, 3), 0.1)
    assert first_order_currents(v, g, 1.0).shape == (4, 5, 2), "ECHEC forme du lot"


def test_mixed_zero_resistance_is_not_supported():
    with pytest.raises(NotImplementedError):
        effective_conductance(np.ones((2, 2)) * 1e-4, 0.0, 1.0)


@pytest.mark.parametrize("r", [-1.0, float("nan"), float("inf")])
def test_bad_wire_resistance_is_rejected(r):
    with pytest.raises(ValueError):
        effective_conductance(np.ones((2, 2)) * 1e-4, r)


def test_negative_conductance_is_rejected():
    with pytest.raises(ValueError):
        effective_conductance(np.array([[-1e-4]]), 1.0)
