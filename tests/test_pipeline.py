import numpy as np
import pytest
from checks import check_close

from imcsim import AnalogMVM, AnalogMVMConfig, ConductanceRange

WINDOW = ConductanceRange(1e-6, 101e-6)  # span 100 uS


def config(**overrides) -> AnalogMVMConfig:
    base = dict(g_range=WINDOW, v_read=0.2, x_max=1.0)
    base.update(overrides)
    return AnalogMVMConfig(**base)


def test_ideal_product_by_hand():
    # W = [[0.5, -1.0]], x = [1.0, 0.25] -> W x = 0.5 - 0.25 = 0.25
    # v = [0.2, 0.05] V -> I+ - I- = 5.0 uA (see test_crossbar)
    # y = 5.0e-6 * x_max / (v_read * scale) = 5.0e-6 / (0.2 * 1e-4) = 0.25
    mvm = AnalogMVM(np.array([[0.5, -1.0]]), config())
    check_close(mvm(np.array([1.0, 0.25])), [0.25], what="y ideal")


def test_ideal_matches_numpy_on_random_layer():
    rng = np.random.default_rng(2)
    w = rng.normal(size=(10, 40))
    x = rng.uniform(0.0, 1.0, size=(5, 40))
    check_close(AnalogMVM(w, config())(x), x @ w.T, rtol=1e-12, atol=1e-12, what="y ideal vs W x")


def test_adc_only_by_hand():
    # x = [1.0, 0.3] -> W x = 0.2 ; I+ = 0.2*51 + 0.06*1 = 10.26 uA, I- = 0.2*1 + 0.06*101 = 6.26 uA
    # I = 4.0 uA. Default ADC range: +-(rows * span * v_read) = +-(2 * 100 uS * 0.2 V) = +-40 uA
    # 4 bits -> step 80/16 = 5 uA ; code floor((4 + 40) / 5) = floor(8.8) = 8
    # read back -40 + 8.5 * 5 = 2.5 uA -> y = 2.5e-6 / (0.2 * 1e-4) = 0.125
    mvm = AnalogMVM(np.array([[0.5, -1.0]]), config(adc_bits=4))
    check_close(mvm(np.array([1.0, 0.3])), [0.125], what="y avec ADC 4 bits")


def test_adc_error_bound_on_random_layer():
    # With an ideal DAC and a non-clipping ADC, |y - W x| <= ADC step / 2 in output units.
    rng = np.random.default_rng(3)
    w = rng.normal(size=(16, 64))
    x = rng.uniform(0.0, 1.0, size=(200, 64))
    mvm = AnalogMVM(w, config(adc_bits=8))
    worst = float(np.max(np.abs(mvm(x) - x @ w.T)))
    bound = mvm.adc.step / 2 * mvm.output_per_ampere
    assert worst <= bound * (1 + 1e-9), f"ECHEC erreur ADC en sortie: obtenu {worst}, attendu <= {bound}"


def test_inputs_beyond_full_scale_saturate():
    # x = [3.0, 0.25] is clipped to [1.0, 0.25] -> same result as the hand case, 0.25
    mvm = AnalogMVM(np.array([[0.5, -1.0]]), config())
    check_close(mvm(np.array([3.0, 0.25])), [0.25], what="y avec entree saturee")


def test_dac_is_applied():
    # 2-bit DAC: x = [1.0, 0.3] -> [1.0, 1/3] -> W x = 0.5 - 1/3 = 1/6
    mvm = AnalogMVM(np.array([[0.5, -1.0]]), config(dac_bits=2))
    check_close(mvm(np.array([1.0, 0.3])), [1 / 6], what="y avec DAC 2 bits")


def test_wire_resistance_by_hand():
    # W = [[1.0]] -> G+ = 101 uS, G- = 1 uS (one cell each, see test_mapping). r = 100 ohm.
    # Single cell: T = G / (1 + 2 r G)
    # T+ = 101e-6 / 1.0202 = 99.000196e-6 S ; T- = 1e-6 / 1.0002 = 0.99980004e-6 S
    # y = (T+ - T-) / scale = 98.000396e-6 / 1e-4 = 0.98000396 (ideal: 1.0)
    mvm = AnalogMVM(np.array([[1.0]]), config(r_wire=100.0))
    check_close(mvm(np.array([1.0])), [0.98000396], rtol=1e-9, what="y avec fils 100 ohm")


@pytest.mark.parametrize(
    "field, value",
    [("v_read", 0.0), ("x_max", -1.0), ("adc_full_scale", 0.0), ("r_wire", -1.0)],
)
def test_bad_config_is_rejected(field, value):
    with pytest.raises(ValueError):
        config(**{field: value})
