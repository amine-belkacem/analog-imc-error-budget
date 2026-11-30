import os

import numpy as np
import pytest
from checks import check_close

from imcsim import effective_conductance
from imcsim.spice import find_ngspice, run_ngspice, write_netlist

# Locally the ngspice tests are skipped when ngspice is missing. The CI sets
# IMCSIM_REQUIRE_NGSPICE=1 so that a missing install fails instead of hiding.
_REQUIRED = os.environ.get("IMCSIM_REQUIRE_NGSPICE") == "1"
needs_ngspice = pytest.mark.skipif(
    find_ngspice() is None and not _REQUIRED, reason="ngspice not installed"
)


def test_netlist_element_count_by_hand():
    # 2 rows x 3 cols: 6 cells + 6 row segments (3 per row) + 6 column segments (2 per column)
    # = 18 resistors ; 2 row sources + 3 column sense sources = 5 voltage sources
    text = write_netlist(np.array([0.1, 0.2]), np.full((2, 3), 1e-4), 1.0, 1.0, "out.txt")
    elements = [line.split()[0] for line in text.splitlines() if line and line[0] in "RV"]
    n_res = sum(e.startswith("R") for e in elements)
    n_src = sum(e.startswith("V") for e in elements)
    expected = (18, 5)
    got = (n_res, n_src)
    assert got == expected, f"ECHEC netlist (R, V): obtenu {got}, attendu {expected}"


def test_netlist_rejects_zero_conductance():
    with pytest.raises(ValueError):
        write_netlist(np.array([0.1]), np.array([[0.0]]), 1.0, 1.0, "out.txt")


@needs_ngspice
def test_ngspice_hand_case():
    # Same circuit as test_nodal.test_one_row_two_columns_by_hand: [0.3, 0.2] mA
    got = run_ngspice(np.array([1.1]), np.array([[1e-3, 1e-3]]), 1e3)
    check_close(got, [0.3e-3, 0.2e-3], rtol=1e-9, what="ngspice 1x2")


@needs_ngspice
def test_ngspice_matches_nodal_solver():
    # Requirement E2 asks for 0.1 %; a linear resistive circuit should agree far closer.
    rng = np.random.default_rng(9)
    g = rng.uniform(1e-6, 1e-4, size=(6, 5))
    v = rng.uniform(0.0, 0.2, size=6)
    check_close(run_ngspice(v, g, 3.0), v @ effective_conductance(g, 3.0), rtol=1e-6, what="ngspice vs nodal 6x5")
