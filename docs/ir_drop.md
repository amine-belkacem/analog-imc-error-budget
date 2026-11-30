# Milestone 1: wire resistance (IR drop)

Before running a network on the simulator, I wanted to be sure the part that models wire resistance is right. A wrong IR-drop model would quietly bias every accuracy number later on. This milestone does two things:

- it checks my exact nodal solver against ngspice (requirement E2);
- it measures how wrong the two cheap models are: ignoring wires, and a first-order correction (requirement E3).

Reproduce with:

```
python scripts/validate_ir_drop.py              # about 20 min on my PC, most of it ngspice at 64x64
python scripts/validate_ir_drop.py --plot-only  # redraw figures from results/ir_drop/*.csv
```

## Setup

The crossbar layout is described in [device_models.md](device_models.md). In short: one wire segment of resistance r between neighbouring cells, rows driven from one end, columns read at one end.

All parameters are normalised:
- Gmax = 100 µS and Gmin = Gmax/100;
- row voltages uniform in [0, 0.2] V, conductances uniform in [Gmin, Gmax];
- the "worst" pattern puts every cell at Gmax and every row at 0.2 V.

The error metric is the worst column of |I_model − I_exact| / I_exact.

Seed 2026, Python 3.12.10, NumPy 2.5.5, SciPy 1.18.1, ngspice 47 (Windows build).

## Nodal solver vs ngspice (E2)

I ran 18 random crossbars: N = 16, 32 and 64, with r·Gmax = 1e-4 and 1e-3, 3 draws each.

| N | worst relative error |
|---|---|
| 16 | 1.7e-14 |
| 32 | 5.9e-14 |
| 64 | 2.4e-13 |

The requirement was 1e-3. The two solvers agree to floating-point round-off, which is what you expect for a linear resistive network solved by two independent LU factorisations. The CI repeats the check on a small crossbar with the Ubuntu ngspice package.

Time per 64×64 solve: 12 to 23 s in ngspice, about 0.1 s for my effective matrix. That gap is the reason the simulator doesn't call SPICE during network inference.

![ngspice validation](../figures/ir_drop_ngspice_validation.png)

## How big the IR drop is, and when the cheap model holds (E3)

I swept N ∈ {16, 32, 64, 128, 256} and r·Gmax ∈ {1e-6 … 1e-2}, with 10 random draws per point plus the worst-case pattern.

![model error](../figures/ir_drop_model_error.png)

Plotted against the single group N²·r·Gmax, every tile size falls on the same curve:

![scaling](../figures/ir_drop_scaling.png)

What I take from it:

1. **N²·r·Gmax is the quantity that matters.**
   - While it stays below about 0.1, ignoring the wires overestimates the column currents by about 0.45 to 0.5 × N²·r·Gmax for random patterns.
   - In the worst case the factor is about 0.85 to 0.9 (from `model_error_summary.csv`).
   - Doubling the tile size costs as much as multiplying the wire resistance by four.
2. **Large tiles lose a lot of current.** At r·Gmax = 1e-4 (for example r = 1 Ω with Gmax = 100 µS), a 256×256 tile with random contents keeps only about 24 % of its ideal column current (the no-wire model overestimates by 3.1×, so 1/4.1). Whether 1 Ω per segment is realistic depends on the technology node. Milestone 3 places sourced device presets on this map. For now this is a statement about the model, not about a specific chip.
3. **The first-order model has a narrow validity domain.**
   - Its error behaves roughly like the square of the IR drop: with random patterns it stays under 1 % only up to N²·r·Gmax ≈ 0.1 to 0.15.
   - With the worst-case pattern it stays under 1 % only up to about 0.1.
   - Beyond N²·r·Gmax ≈ 2 it becomes *worse than ignoring the wires altogether*: the correction overshoots and the predicted currents can even turn negative.
   - So I don't use it for network runs. The exact effective matrix is cheap enough (0.1 s, 1 s and 10 s per 64, 128 and 256 tile on my PC) since it is computed once per programmed tile.

## Limits of this milestone

- One-sided drive and read is the pessimistic layout. Real arrays often drive from both ends or read in the middle.
- The same r is used for rows and columns. The access transistor's on-resistance is folded into the cell conductance, and the sense amplifier is an ideal 0 V node.
- Cells are linear. A non-linear I-V would break the effective-matrix shortcut (see [spec.md](spec.md)).
- The worst-case pattern is "all cells at Gmax". It is not a proven worst case for every column, just the heaviest load.
