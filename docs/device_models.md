# Device and converter models

This file records every modelling choice and where each number comes from. A parameter with no source here does not go into a result.

## Implemented so far (milestone 0)

**Weight mapping.** w ∝ G+ - G-. Both devices rest at g_min for w = 0, and only one device of the pair rises above g_min. `w_max` (by default max|W|) maps to the full g_max - g_min swing. With `n_levels` set, each device can only take that many evenly spaced conductances between g_min and g_max (both included). Error: at most half a level.

**Input DAC.** Mid-tread: 2**bits - 1 steps over [0, x_max], or a symmetric 2**(bits-1) - 1 steps per side when signed. I chose mid-tread because ReLU outputs are often exactly zero, and a mid-tread DAC turns them into exactly 0 V. Out-of-range inputs saturate.

**Column ADC.** Mid-rise with truncation, code = floor((I - lo) / step), read back as the centre of the bin. This is how a SAR or flash converter behaves. Inside the range the error is at most step / 2; outside it saturates. Default range: ±(rows · (g_max - g_min) · v_read), the worst case. It never clips, but it wastes codes on typical layers. The range becomes a swept parameter in milestone 3.

**ADC energy.** Walden figure of merit, E = FoM · 2**ENOB per conversion. FoM values will be taken from the Murmann survey (median and best of the relevant speed class), to give a range rather than a single number.

**Array energy.** Each cell dissipates v_i² · G_ij during t_read, with columns at virtual ground.

## Wire resistance (milestone 1)

**Topology.** Each row is driven from its left end, each column is read at its bottom end by a sense amplifier held at 0 V. One segment of resistance r sits between neighbouring cells, plus one between the driver and the first cell and one between the last cell and the amplifier. The access transistor of the 1T1R cell is folded into the cell conductance. G+ and G- are two separate arrays with identical wiring. Driving and reading from one side is the pessimistic layout. Double-sided drivers would roughly halve the drop, and I leave them out for now.

**Exact solve.** Nodal analysis on the 2·N·M internal nodes, sparse LU (SuperLU, MMD_AT_PLUS_A ordering). Since the circuit is linear, a tile is summarised by an effective matrix T with I = V @ T, computed once after programming. Cost measured on my PC: about 0.1 s for a 64×64 tile, 1 s for 128×128 and 10 s for 256×256.

**Cheap model, for comparison.** First order: wire currents taken from the ideal cell currents, voltage drops summed along rows and columns, cell currents recomputed once. Its error is second order in r (checked by a test: halving r divides the error by about 4).

**Validation.** ngspice 47 (local) and the Ubuntu package (CI) on the same netlists. Results are in [ir_drop.md](ir_drop.md).

## To fill in (milestone 3)

Device presets (HfOx RRAM, PCM): conductance window, programming σ, read noise σ, number of reliable levels, stuck-at rates, wire resistance per cell. Each value will be cited with the paper, table or figure it comes from.
