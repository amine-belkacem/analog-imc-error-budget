import numpy as np
import pytest
from checks import check_close

from imcsim import adc_energy_walden, array_read_energy


def test_walden_adc_energy_by_hand():
    # FoM = 10 fJ/step, ENOB = 8 -> 10 fJ * 2**8 = 10 * 256 fJ = 2.56 pJ
    check_close(adc_energy_walden(10e-15, 8), 2.56e-12, what="energie ADC (J)")


def test_array_read_energy_by_hand():
    # G = [[1, 2], [3, 4]] mS, v = [0.1, 0.2] V, t = 10 ns
    # P = 0.1**2 * (1 + 2) mS + 0.2**2 * (3 + 4) mS = 0.03 mW + 0.28 mW = 0.31 mW
    # E = 0.31 mW * 10 ns = 3.1 pJ
    g = np.array([[1.0, 2.0], [3.0, 4.0]]) * 1e-3
    check_close(array_read_energy(np.array([0.1, 0.2]), g, 10e-9), 3.1e-12, what="energie matrice (J)")


@pytest.mark.parametrize("fom, enob", [(0.0, 8), (-1e-15, 8), (1e-15, 0), (float("inf"), 8)])
def test_bad_adc_parameters_are_rejected(fom, enob):
    with pytest.raises(ValueError):
        adc_energy_walden(fom, enob)


def test_bad_read_time_is_rejected():
    with pytest.raises(ValueError):
        array_read_energy(np.ones(2), np.ones((2, 2)), 0.0)
