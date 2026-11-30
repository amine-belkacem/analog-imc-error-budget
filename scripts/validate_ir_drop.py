"""Milestone 1: validate the IR-drop solver and map where the cheap models break.

Part A (requirement E2): exact nodal solver vs ngspice on N x N crossbars.
Part B (requirement E3): error of the ideal model (no wires) and of the first-order
model against the exact solver, over tile size N and normalised wire resistance r*Gmax.

Writes CSV files to results/ir_drop/ and figures to figures/.
Usage: python scripts/validate_ir_drop.py [--quick]
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from imcsim import first_order_currents, solve_column_currents
from imcsim.nodal import effective_conductance
from imcsim.spice import find_ngspice, run_ngspice

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "ir_drop"
FIGURES = ROOT / "figures"

# Device window used for the whole study. Only the ratios r*Gmax and Gmax/Gmin
# matter for the relative errors; 100 uS (10 kohm) is a round, typical-order value.
G_MAX = 100e-6
G_MIN = G_MAX / 100.0
V_READ = 0.2

SPICE_SIZES = (16, 32, 64)
SPICE_R = (1.0, 10.0)  # ohm -> r*Gmax = 1e-4, 1e-3
SPICE_DRAWS = 3

SIZES = (16, 32, 64, 128, 256)
R_GMAX = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
DRAWS = 10
FIRST_ORDER_LIMIT = 0.01  # relative error under which the first-order model counts as valid

# Series colours, in the project's order (blue and orange left for last).
COLOURS = ("#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#008300", "#2a78d6", "#eb6834")
GREY = "#8a8986"


def relative_error(model: np.ndarray, exact: np.ndarray) -> float:
    """Worst column, relative to the exact current (all currents are > 0 here)."""
    return float(np.max(np.abs(model - exact) / np.abs(exact)))


def random_case(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    return rng.uniform(G_MIN, G_MAX, size=(n, n)), rng.uniform(0.0, V_READ, size=n)


def part_a(seed: int, sizes: tuple[int, ...], draws: int) -> list[dict]:
    if find_ngspice() is None:
        sys.exit("ngspice not found: set IMCSIM_NGSPICE or put ngspice_con/ngspice on the PATH")
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        for r in SPICE_R:
            for draw in range(draws):
                g, v = random_case(rng, n)
                t0 = time.perf_counter()
                spice = run_ngspice(v, g, r)
                t_spice = time.perf_counter() - t0
                exact = v @ effective_conductance(g, r)
                rows.append(dict(n=n, r_ohm=r, r_gmax=r * G_MAX, draw=draw,
                                 max_rel_error=relative_error(exact, spice), spice_seconds=round(t_spice, 2)))
                print(f"A  N={n:3d} r={r:5.1f}  draw {draw}  err={rows[-1]['max_rel_error']:.2e}", flush=True)
    return rows


def part_b(seed: int, sizes: tuple[int, ...], draws: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        for r_gmax in R_GMAX:
            r = r_gmax / G_MAX
            cases = [("random", *random_case(rng, n)) for _ in range(draws)]
            # Worst case for IR drop: every cell at Gmax, every row at full voltage.
            cases.append(("worst", np.full((n, n), G_MAX), np.full(n, V_READ)))
            for pattern, g, v in cases:
                exact = solve_column_currents(v, g, r)
                rows.append(dict(
                    n=n, r_gmax=r_gmax, pattern=pattern,
                    ideal_error=relative_error(v @ g, exact),
                    first_order_error=relative_error(first_order_currents(v, g, r), exact),
                ))
            print(f"B  N={n:3d} r*Gmax={r_gmax:.0e} done", flush=True)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarise_b(rows: list[dict]) -> list[dict]:
    out = []
    for n in sorted({r["n"] for r in rows}):
        for r_gmax in R_GMAX:
            sel = [r for r in rows if r["n"] == n and r["r_gmax"] == r_gmax]
            rnd = [r for r in sel if r["pattern"] == "random"]
            worst = [r for r in sel if r["pattern"] == "worst"][0]
            out.append(dict(
                n=n, r_gmax=r_gmax, n2_r_gmax=n * n * r_gmax, draws=len(rnd),
                ideal_mean=np.mean([r["ideal_error"] for r in rnd]),
                ideal_std=np.std([r["ideal_error"] for r in rnd], ddof=1),
                first_order_mean=np.mean([r["first_order_error"] for r in rnd]),
                first_order_std=np.std([r["first_order_error"] for r in rnd], ddof=1),
                ideal_worst=worst["ideal_error"], first_order_worst=worst["first_order_error"],
            ))
    return out


def plot_a(rows: list[dict]) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for k, r in enumerate(SPICE_R):
        xs, ys = [], []
        for n in sorted({row["n"] for row in rows}):
            sel = [row["max_rel_error"] for row in rows if row["n"] == n and row["r_ohm"] == r]
            xs += [n * (1.0 + 0.04 * (k - 0.5))] * len(sel)  # small offset so markers don't overlap
            ys += sel
        ax.scatter(xs, ys, color=COLOURS[k], label=f"r·Gmax = {r * G_MAX:.0e}", zorder=3)
    ax.axhline(1e-3, color=GREY, linestyle="--")
    ax.text(15, 1.6e-3, "requirement E2: 0.1 %", color=GREY, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(top=1e-1)
    ax.set_xticks(SPICE_SIZES, [str(n) for n in SPICE_SIZES])
    ax.set_xlabel("crossbar size N (N × N)")
    ax.set_ylabel("max relative error on column currents")
    ax.set_title("Nodal solver vs ngspice (each point = one random crossbar)")
    ax.legend(loc="center right")
    ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "ir_drop_ngspice_validation.png", dpi=150)
    plt.close(fig)


def plot_b(summary: list[dict]) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=True)
    panels = (("ideal", "No-wire model (= size of the IR drop)"), ("first_order", "First-order model"))
    for ax, (key, title) in zip(axes, panels):
        for k, n in enumerate(SIZES):
            sel = [s for s in summary if s["n"] == n]
            x = [s["r_gmax"] for s in sel]
            ax.errorbar(x, [s[f"{key}_mean"] for s in sel], yerr=[s[f"{key}_std"] for s in sel],
                        color=COLOURS[k], marker="o", label=f"N = {n}", capsize=2)
            ax.plot(x, [s[f"{key}_worst"] for s in sel], color=COLOURS[k], linestyle=":", marker="x")
        ax.axhline(FIRST_ORDER_LIMIT, color=GREY, linestyle="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("wire resistance per segment × Gmax (r·Gmax)")
        ax.set_title(title)
        ax.grid(True, which="major", alpha=0.3)
    axes[0].set_ylabel("max relative error vs exact solve")
    axes[0].text(4e-3, FIRST_ORDER_LIMIT * 0.45, "1 %", color=GREY, fontsize=9)
    axes[1].legend(title="solid: random (mean ± std)\ndotted ×: all cells at Gmax", fontsize=8, title_fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "ir_drop_model_error.png", dpi=150)
    plt.close(fig)

    # Same data against the single group N**2 * r * Gmax: if the curves collapse,
    # that product is the design rule for tile size versus wire resistance.
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for k, n in enumerate(SIZES):
        sel = [s for s in summary if s["n"] == n]
        x = [s["n2_r_gmax"] for s in sel]
        ax.plot(x, [s["ideal_mean"] for s in sel], color=COLOURS[k], marker="o", label=f"no-wire model, N = {n}")
        ax.plot(x, [s["first_order_mean"] for s in sel], color=COLOURS[k], marker="s", linestyle="--")
    ax.axhline(FIRST_ORDER_LIMIT, color=GREY, linestyle=":")
    ax.text(2e-4, FIRST_ORDER_LIMIT * 1.4, "1 %", color=GREY, fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N² · r · Gmax")
    ax.set_ylabel("max relative error vs exact solve (random, mean)")
    ax.set_title("Error vs N²·r·Gmax (circles: no-wire, squares dashed: first order)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "ir_drop_scaling.png", dpi=150)
    plt.close(fig)


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = int(value)
            except ValueError:
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="small sizes and few draws, for a smoke run")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--skip-spice", action="store_true")
    parser.add_argument("--plot-only", action="store_true", help="redraw the figures from the saved CSV files")
    args = parser.parse_args()

    if args.plot_only:
        FIGURES.mkdir(exist_ok=True)
        plot_a(read_csv(RESULTS / "ngspice_validation.csv"))
        plot_b(read_csv(RESULTS / "model_error_summary.csv"))
        return

    spice_sizes, spice_draws = ((16,), 1) if args.quick else (SPICE_SIZES, SPICE_DRAWS)
    sizes, draws = ((16, 32), 3) if args.quick else (SIZES, DRAWS)
    FIGURES.mkdir(exist_ok=True)

    print(f"python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, seed {args.seed}")
    if not args.skip_spice:
        rows_a = part_a(args.seed, spice_sizes, spice_draws)
        write_csv(RESULTS / "ngspice_validation.csv", rows_a)
        plot_a(rows_a)
        worst = max(r["max_rel_error"] for r in rows_a)
        print(f"A  worst relative error over {len(rows_a)} crossbars: {worst:.2e} (E2 limit 1e-3)")

    rows_b = part_b(args.seed + 1, sizes, draws)
    write_csv(RESULTS / "model_error_raw.csv", rows_b)
    summary = summarise_b(rows_b)
    write_csv(RESULTS / "model_error_summary.csv", summary)
    plot_b(summary)


if __name__ == "__main__":
    main()
