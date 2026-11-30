# analog-imc-error-budget

How much hardware imperfection can a neural network take when its matrix products run inside a resistive crossbar?

Analog in-memory computing stores each weight as a conductance and lets Ohm's and Kirchhoff's laws do the multiply-accumulate. It avoids moving weights around, which is where most of the energy goes in a digital accelerator. The catch is accuracy: devices are programmed imprecisely, they are noisy when read, wires have resistance and the ADCs at the column outputs have few bits.

I'm building a crossbar simulator to answer three questions on a EuroSAT CNN:

1. Which non-ideality costs the most accuracy, alone and in combination (variance-based sensitivity, Sobol indices)?
2. How much of that loss does noise-aware training win back?
3. Turned around: what device and converter specs keep the loss under 1 point, and what does that cost in energy per MAC?

The goal of point 3 is a spec table a circuit designer could use, not just another "accuracy with our device" plot.

## Status

No network accuracy is claimed yet.

**Milestone 0: foundations.**
- Differential weight mapping (G+ - G-), with optional finite conductance levels
- Ideal crossbar
- Input DAC (mid-tread, keeps 0 exact) and column ADC (mid-rise, saturating)
- Energy building blocks: Walden ADC energy, and the Joule energy of the array during a read

**Milestone 1: wire resistance.**
- Exact nodal solver, giving one effective matrix per programmed tile
- Checked against ngspice to 2.4e-13 relative error on 18 random crossbars up to 64×64 (requirement: 1e-3)
- Finding: the IR drop scales with N²·r·Gmax for every tile size, and the common first-order correction is only trustworthy below N²·r·Gmax ≈ 0.1. Details in [docs/ir_drop.md](docs/ir_drop.md).

66 tests. Each expected value is computed by hand in the test comments, and the ngspice cross-check runs in CI.

Next: the EuroSAT CNN on the ideal crossbar (milestone 2).

![IR drop scaling](figures/ir_drop_scaling.png)

The full plan, assumptions and success criteria are in [docs/spec.md](docs/spec.md).

## Run the tests

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt   # Linux/macOS: .venv/bin/python
.venv/Scripts/python -m pip install -e . --no-deps
.venv/Scripts/python -m pytest
```

## Units and conventions

SI units everywhere (S, V, A, s, J). Weights follow PyTorch, shape `(out, in)`. The crossbar has one row per input and one column per output, so conductance matrices are `W.T`.

## Prior work

This is not the first crossbar simulator. IBM's [aihwkit](https://github.com/IBM/aihwkit) and Sandia's [CrossSim](https://github.com/sandialabs/cross-sim) are much more complete, and I will cross-check against aihwkit later on. I'm writing my own small one for two reasons: I want to control exactly how wire resistance is solved (and validate it against SPICE), and I want every line to be something I can explain. See [docs/references.md](docs/references.md).

## License

MIT, see [LICENSE](LICENSE).
