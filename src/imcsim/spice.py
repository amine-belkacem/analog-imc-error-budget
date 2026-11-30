"""Independent check of the nodal solver with ngspice.

write_netlist() describes the same crossbar as imcsim.nodal, one resistor per
cell and per wire segment. Each column ends in a 0 V source standing for the
sense amplifier's virtual ground, and the current through that source is the
column output. run_ngspice() runs an operating-point analysis in batch mode and
reads those currents back.

ngspice is located through the IMCSIM_NGSPICE environment variable, then
ngspice_con / ngspice on the PATH.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

# Generous: a 64x64 crossbar (about 12k resistors) solves in well under a second.
_TIMEOUT_S = 600
# The Windows build of ngspice has been seen crashing once on a valid netlist
# (heap corruption exit code), and passing on the very next run. One retry.
_ATTEMPTS = 2


class NgspiceError(RuntimeError):
    pass


def find_ngspice() -> str | None:
    explicit = os.environ.get("IMCSIM_NGSPICE")
    if explicit:
        return explicit if Path(explicit).is_file() else None
    for name in ("ngspice_con", "ngspice"):
        found = shutil.which(name)
        if found:
            return found
    return None


def write_netlist(v_rows: np.ndarray, g: np.ndarray, r_row: float, r_col: float, out_file: str) -> str:
    """SPICE netlist of the crossbar of imcsim.nodal (positive wire resistance only)."""
    v = np.asarray(v_rows, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    rows, cols = g.shape
    if v.shape != (rows,):
        raise ValueError(f"expected {rows} row voltages, got shape {v.shape}")
    if np.any(g <= 0.0):
        raise ValueError("SPICE resistors need conductances > 0 S")
    if not (r_row > 0.0 and r_col > 0.0):
        raise ValueError("SPICE netlist needs positive wire resistances")

    f = "{:.17g}".format
    lines = [f"* crossbar {rows}x{cols}, r_row={f(r_row)} ohm, r_col={f(r_col)} ohm"]
    for i in range(rows):
        lines.append(f"V{i} in{i} 0 DC {f(v[i])}")
        lines.append(f"RR{i}_0 in{i} r{i}_0 {f(r_row)}")
        for j in range(1, cols):
            lines.append(f"RR{i}_{j} r{i}_{j - 1} r{i}_{j} {f(r_row)}")
        for j in range(cols):
            lines.append(f"RG{i}_{j} r{i}_{j} c{i}_{j} {f(1.0 / g[i, j])}")
    for j in range(cols):
        for i in range(rows - 1):
            lines.append(f"RC{i}_{j} c{i}_{j} c{i + 1}_{j} {f(r_col)}")
        lines.append(f"RC{rows - 1}_{j} c{rows - 1}_{j} s{j} {f(r_col)}")
        lines.append(f"VS{j} s{j} 0 DC 0")

    probes = " ".join(f"i(vs{j})" for j in range(cols))
    lines += [
        ".control",
        "op",
        "set wr_vecnames",
        "set wr_singlescale",
        "option numdgt=15",
        f"wrdata {out_file} {probes}",
        "quit",
        ".endc",
        ".end",
    ]
    return "\n".join(lines) + "\n"


def _read_wrdata(path: Path, cols: int) -> np.ndarray:
    text = path.read_text().split("\n")
    header = text[0].split()
    values = [float(x) for x in text[1].split()]
    out = np.empty(cols)
    for j in range(cols):
        name = f"i(vs{j})"
        if name not in header:
            raise NgspiceError(f"{name} missing from ngspice output header {header[:4]}...")
        out[j] = values[header.index(name)]
    return out


def run_ngspice(v_rows: np.ndarray, g: np.ndarray, r_row: float, r_col: float | None = None) -> np.ndarray:
    """Column currents (A) of the crossbar computed by ngspice."""
    if r_col is None:
        r_col = r_row
    exe = find_ngspice()
    if exe is None:
        raise NgspiceError("ngspice not found (set IMCSIM_NGSPICE or put ngspice_con/ngspice on the PATH)")
    cols = np.asarray(g).shape[1]

    with tempfile.TemporaryDirectory(prefix="imcsim_spice_") as tmp:
        tmp_path = Path(tmp)
        # Relative output name: ngspice runs inside tmp, which avoids quoting a path with spaces.
        (tmp_path / "xbar.cir").write_text(write_netlist(v_rows, g, r_row, r_col, "out.txt"))
        last_error = ""
        for _ in range(_ATTEMPTS):
            out = tmp_path / "out.txt"
            out.unlink(missing_ok=True)
            proc = subprocess.run(
                [exe, "-b", "xbar.cir"],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=_TIMEOUT_S,
            )
            if proc.returncode == 0 and out.is_file():
                return _read_wrdata(out, cols)
            last_error = f"exit code {proc.returncode}: {(proc.stdout + proc.stderr)[-500:]}"
        raise NgspiceError(f"ngspice failed twice, {last_error}")
