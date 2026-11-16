import numpy as np
import pytest
from checks import check_close

from imcsim import ConductanceRange, map_weights, quantize_to_levels, unmap_weights

US = 1e-6  # microsiemens
WINDOW = ConductanceRange(1 * US, 101 * US)  # span 100 uS


def test_differential_conductances_by_hand():
    # w_max = max|W| = 1 -> scale = 100 uS / 1 = 100 uS per unit
    # w = 0.5 -> G+ = 1 + 50 = 51 uS, G- = 1 uS ; w = -1 -> G+ = 1 uS, G- = 1 + 100 = 101 uS
    # Crossbar layout is W transposed: one row per input, one column per output.
    dw = map_weights(np.array([[0.5, -1.0]]), WINDOW)
    check_close(dw.scale, 100 * US, what="scale (S par unite de poids)")
    check_close(dw.g_pos, [[51 * US], [1 * US]], what="G+")
    check_close(dw.g_neg, [[1 * US], [101 * US]], what="G-")


def test_round_trip_is_exact_without_levels():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(8, 16))
    check_close(unmap_weights(map_weights(w, WINDOW)), w, rtol=1e-12, atol=1e-15, what="aller-retour W")


def test_levels_by_hand():
    # 5 levels over 100 uS -> step 25 uS = 0.25 weight unit (w_max = 1)
    # 0.3 -> 1.2 steps -> 1 -> 0.25 ; -0.4 -> 1.6 steps -> 2 -> -0.5 ; 1.0 -> 1.0 ; 0 -> 0
    w = np.array([[0.3, -0.4, 1.0, 0.0]])
    got = unmap_weights(map_weights(w, WINDOW, w_max=1.0, n_levels=5))
    check_close(got, [[0.25, -0.5, 1.0, 0.0]], atol=1e-12, what="poids quantifies sur 5 niveaux")


def test_level_error_stays_within_half_a_step():
    # Bound: step / 2 = (w_max / (n_levels - 1)) / 2 = (1 / 15) / 2 with 16 levels
    rng = np.random.default_rng(1)
    w = rng.uniform(-1.0, 1.0, size=(32, 64))
    got = unmap_weights(map_weights(w, WINDOW, w_max=1.0, n_levels=16))
    worst = float(np.max(np.abs(got - w)))
    bound = 0.5 / 15
    assert worst <= bound + 1e-12, f"ECHEC erreur de quantification: obtenu {worst}, attendu <= {bound}"


def test_quantize_to_levels_clips_to_window():
    check_close(quantize_to_levels(np.array([-1.0, 5.0]), 4.0, 5), [0.0, 4.0], what="ecretage niveaux")


def test_zero_layer_maps_to_g_min():
    dw = map_weights(np.zeros((2, 3)), WINDOW)
    check_close(dw.g_pos, np.full((3, 2), 1 * US), what="G+ couche nulle")
    check_close(dw.g_neg, np.full((3, 2), 1 * US), what="G- couche nulle")


@pytest.mark.parametrize(
    "g_min, g_max",
    [(-1e-6, 1e-4), (1e-4, 1e-4), (2e-4, 1e-4), (float("nan"), 1e-4)],
)
def test_bad_conductance_window_is_rejected(g_min, g_max):
    with pytest.raises(ValueError):
        ConductanceRange(g_min, g_max)


def test_weights_above_w_max_are_rejected():
    with pytest.raises(ValueError):
        map_weights(np.array([[2.0]]), WINDOW, w_max=1.0)


@pytest.mark.parametrize("n_levels", [1, 0, 2.5])
def test_bad_level_count_is_rejected(n_levels):
    with pytest.raises(ValueError):
        map_weights(np.array([[0.5]]), WINDOW, n_levels=n_levels)
