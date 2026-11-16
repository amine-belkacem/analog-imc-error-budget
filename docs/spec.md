# Specification

## Goal

On a EuroSAT CNN running on a simulated crossbar, measure:

1. the accuracy lost to each non-ideality, alone and combined;
2. the share of accuracy variance each one explains, interactions included (Sobol indices);
3. the gain from noise-aware training;
4. the resulting minimum device spec: thresholds that keep the loss under 1 point, with and without noise-aware training;
5. an estimate (model, not measurement) of energy per MAC, split into array, DAC and ADC.

## Modelling assumptions

| Choice | Why | Rejected alternative |
|---|---|---|
| 1T1R cells (one selector transistor per cell) | What recent chips use; no sneak paths | Passive 0T1R array: heavier model, less representative |
| Linear cells, I = G·V | With wire resistance the network is still linear, so a tile is an exact effective matrix M(G, r) computed once by nodal analysis, then used as a plain matmul | Nodal solve for every input vector: millions of solves per image with im2col. Non-linear I-V would break the trick; it is out of scope and listed as a limitation |
| Signed weight = differential pair G+ - G- | Standard, easy to defend | Shared reference column |
| Tiles of N×N (64, 128, 256) | Tile size drives IR drop, a real design knob | One huge array |
| Normalised axes: σ/Gmax, levels, Gmax/Gmin, r·Gmax, ADC bits | Conclusions don't hinge on one device | Absolute parameters of a single device |
| 2-3 device presets from published papers | Places real devices on the normalised maps; every value cited in `device_models.md` | Made-up values |

Non-idealities: programming variability, read noise, finite conductance levels and on/off ratio, stuck-at cells, wire resistance (exact), DAC/ADC resolution and range.

Out of scope: conductance drift over time, on-chip training, non-linear I-V, detailed peripheral thermal noise.

## Requirements

| ID | Requirement |
|---|---|
| E1 | All non-idealities off: simulated accuracy equals PyTorch FP32 within 0.1 point |
| E2 | Nodal solver vs ngspice: max relative error on column currents ≤ 0.1 % for N = 16, 32, 64 |
| E3 | Error of the simplified analytic IR-drop model mapped against N and r·Gmax |
| E4 | Each non-ideality swept on ≥ 6 points, 10 device draws per point, fixed seeds, mean ± std |
| E5 | Sobol S1 and ST with 95 % CI; converged if doubling samples moves no index by more than 0.05 |
| E6 | Noise-aware training: 3 training seeds × 10 device draws, same operating points as baseline |
| E7 | Spec table: threshold of each non-ideality for < 1 point loss, with and without noise-aware training |
| E8 | Energy per MAC split array / DAC / ADC, as a range (median and best FoM) vs ADC bits and tile size |
| E9 | Reproducible: one command per figure, seeds and versions recorded |

## Milestones

| | Content | Requirements |
|---|---|---|
| M0 | Repository, CI, licenses, ideal crossbar, mapping, DAC/ADC, energy blocks | E9 (base) |
| M1 | Nodal solver, effective matrix per tile, ngspice validation, analytic model | E2, E3 |
| M2 | EuroSAT CNN on the ideal crossbar | E1 |
| M3 | One non-ideality at a time, device presets | E4 |
| M4 | Noise-aware training, aihwkit cross-check | E6 |
| M5 | Sobol analysis, spec table | E5, E7 |
| M6 | Energy model | E8 |
| M7 | Extension: per-layer hybrid analog / int8 mapping, energy-accuracy Pareto front | |
| M8 | Final write-up, v1.0 | E9 |
