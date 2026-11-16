import numpy as np
import pytest
from checks import check_close

from imcsim import ConductanceRange, column_currents, differential_currents, map_weights

MS = 1e-3  # millisiemens
MA = 1e-3  # milliamperes


def test_two_by_two_by_hand():
    # G = [[1, 2], [3, 4]] mS, v = [0.1, 0.2] V
    # I_col1 = 0.1*1 + 0.2*3 = 0.7 mA ; I_col2 = 0.1*2 + 0.2*4 = 1.0 mA
    g = np.array([[1.0, 2.0], [3.0, 4.0]]) * MS
    v = np.array([0.1, 0.2])
    check_close(column_currents(v, g), [0.7 * MA, 1.0 * MA], what="courants de colonne 2x2")


def test_batch_of_vectors():
    # Second vector v = [0.2, 0.0]: I = [0.2*1, 0.2*2] = [0.2, 0.4] mA
    g = np.array([[1.0, 2.0], [3.0, 4.0]]) * MS
    v = np.array([[0.1, 0.2], [0.2, 0.0]])
    expected = np.array([[0.7, 1.0], [0.2, 0.4]]) * MA
    check_close(column_currents(v, g), expected, what="lot de 2 vecteurs")


def test_differential_pair_by_hand():
    # W = [[0.5, -1.0]], window 1..101 uS -> scale = 100 uS per weight unit
    # G+ = [[51], [1]] uS, G- = [[1], [101]] uS, v = [0.2, 0.05] V
    # I+ = 0.2*51 + 0.05*1 = 10.25 uA ; I- = 0.2*1 + 0.05*101 = 5.25 uA ; I+ - I- = 5.0 uA
    dw = map_weights(np.array([[0.5, -1.0]]), ConductanceRange(1e-6, 101e-6))
    check_close(differential_currents(np.array([0.2, 0.05]), dw), [5.0e-6], what="I+ - I-")


def test_row_count_mismatch_is_rejected():
    with pytest.raises(ValueError):
        column_currents(np.ones(3), np.ones((2, 2)))
