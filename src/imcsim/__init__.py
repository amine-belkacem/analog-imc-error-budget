"""Resistive crossbar simulator for analog in-memory inference.

Units are SI everywhere: siemens, volts, amperes, seconds, joules.
"""

from imcsim.converters import InputDAC, MidRiseADC
from imcsim.crossbar import column_currents, differential_currents
from imcsim.energy import adc_energy_walden, array_read_energy
from imcsim.mapping import (
    ConductanceRange,
    DifferentialWeights,
    map_weights,
    quantize_to_levels,
    unmap_weights,
)
from imcsim.nodal import effective_conductance, first_order_currents, solve_column_currents
from imcsim.pipeline import AnalogMVM, AnalogMVMConfig

__all__ = [
    "AnalogMVM",
    "AnalogMVMConfig",
    "ConductanceRange",
    "DifferentialWeights",
    "InputDAC",
    "MidRiseADC",
    "adc_energy_walden",
    "array_read_energy",
    "column_currents",
    "differential_currents",
    "effective_conductance",
    "first_order_currents",
    "map_weights",
    "quantize_to_levels",
    "solve_column_currents",
    "unmap_weights",
]
