import numpy as np
import pytest
from checks import check_close, check_equal

from imcsim import InputDAC, MidRiseADC

MA = 1e-3


def test_adc_four_bits_by_hand():
    # 4 bits over [0, 1.6] mA -> 16 codes, step 0.1 mA
    # 0.74 mA -> floor(7.4) = 7 -> read back 7.5 * 0.1 = 0.75 mA
    # 2.0 mA  -> above range -> code 15 -> 15.5 * 0.1 = 1.55 mA
    # -1.0 mA -> below range -> code 0  -> 0.5 * 0.1 = 0.05 mA
    adc = MidRiseADC(4, 0.0, 1.6 * MA)
    check_close(adc.step, 0.1 * MA, what="pas ADC")
    x = np.array([0.74, 2.0, -1.0]) * MA
    check_equal(adc.codes(x), [7, 15, 0], what="codes ADC")
    check_close(adc(x), np.array([0.75, 1.55, 0.05]) * MA, what="valeurs relues ADC")


def test_adc_error_is_at_most_half_a_step_inside_range():
    adc = MidRiseADC(6, -1.0, 1.0)
    x = np.linspace(-0.999, 0.999, 10_001)
    worst = float(np.max(np.abs(adc(x) - x)))
    bound = adc.step / 2
    assert worst <= bound + 1e-15, f"ECHEC erreur ADC: obtenu {worst}, attendu <= {bound}"


def test_unsigned_dac_by_hand():
    # 2 bits, x_max = 1 -> 3 steps: 0, 1/3, 2/3, 1
    # 0.4 -> round(1.2) = 1 -> 1/3 ; 0 -> 0 ; 1.7 saturates -> 1 ; -0.2 saturates -> 0
    dac = InputDAC(2, 1.0)
    check_close(dac(np.array([0.4, 0.0, 1.7, -0.2])), [1 / 3, 0.0, 1.0, 0.0], what="DAC non signe")


def test_signed_dac_by_hand():
    # 3 bits signed, x_max = 1 -> 3 steps per side: -1, -2/3, ..., 2/3, 1
    # -0.6 -> round(-1.8) = -2 -> -2/3 ; 0.1 -> round(0.3) = 0 ; -2 saturates -> -1
    dac = InputDAC(3, 1.0, signed=True)
    check_close(dac(np.array([-0.6, 0.1, -2.0])), [-2 / 3, 0.0, -1.0], what="DAC signe")


def test_dac_keeps_zero_exact():
    # ReLU outputs are often exactly 0: a mid-tread DAC must give exactly 0 V for them.
    for bits in (1, 2, 4, 8):
        assert InputDAC(bits, 3.0)(np.array([0.0]))[0] == 0.0, f"ECHEC DAC {bits} bits: 0 ne donne pas 0"


@pytest.mark.parametrize("bits", [0, -1, 2.0, True])
def test_bad_adc_bits_are_rejected(bits):
    with pytest.raises(ValueError):
        MidRiseADC(bits, 0.0, 1.0)


def test_signed_dac_needs_two_bits():
    with pytest.raises(ValueError):
        InputDAC(1, 1.0, signed=True)


def test_empty_adc_range_is_rejected():
    with pytest.raises(ValueError):
        MidRiseADC(4, 1.0, 1.0)
