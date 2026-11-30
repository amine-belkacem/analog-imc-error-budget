"""Crossbar with wire resistance, solved exactly by nodal analysis.

Topology (1T1R, access transistor folded into the cell conductance):

    V_i --r--R(i,0)--r--R(i,1)-- ... --r--R(i,M-1)        row i, driven from the left
               |          |                  |
              G_i0       G_i1              G_i,M-1        cells
               |          |                  |
             C(i,0)     C(i,1)             C(i,M-1)
               r          r                  r            column segments, top to bottom
             C(i+1,0)   ...
               ...
             C(N-1,j) --r-- sense amplifier at virtual ground (0 V)

Output j is the current through the last column segment: I_j = C(N-1, j) / r_col.

The circuit is linear, so I = V @ T for an effective conductance matrix T(G, r)
of shape (rows, cols). T depends only on the programmed conductances and the
wires, not on the inputs: it is computed once per programmed tile and every
later read is a plain matrix product. With r = 0, T = G.

The solve uses the symmetry of the nodal matrix A: T_ij = g_row * g_col * Y[R(i,0), j]
where A Y = E and E has a single 1 at C(N-1, j) in column j. That needs one
right-hand side per column instead of one per row and never forms A^-1.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

# Right-hand sides solved together; bounds the dense block to 2*N*M*_RHS_BLOCK floats.
_RHS_BLOCK = 32

# Fill-reducing ordering for the LU. On a 256x256 tile it gives ~25 % fewer
# factor non-zeros than SciPy's default COLAMD and about half the solve time.
_ORDERING = "MMD_AT_PLUS_A"


def _check_inputs(g: np.ndarray, r_row: float, r_col: float) -> np.ndarray:
    g = np.asarray(g, dtype=np.float64)
    if g.ndim != 2 or g.size == 0:
        raise ValueError(f"g must be a non-empty 2-D array (rows, cols), got shape {g.shape}")
    if not np.all(np.isfinite(g)) or np.any(g < 0.0):
        raise ValueError("conductances must be finite and >= 0 S")
    for name, r in (("r_row", r_row), ("r_col", r_col)):
        if not np.isfinite(r) or r < 0.0:
            raise ValueError(f"{name} must be finite and >= 0 ohm, got {r}")
    if (r_row == 0.0) != (r_col == 0.0):
        # A zero-resistance wire merges nodes; supporting one side only would need a
        # different node numbering and nothing in this project sweeps that case.
        raise NotImplementedError("r_row and r_col must be both zero or both positive")
    return g


def _row_node(i: np.ndarray, j: np.ndarray, cols: int) -> np.ndarray:
    return i * cols + j


def _col_node(i: np.ndarray, j: np.ndarray, rows: int, cols: int) -> np.ndarray:
    return rows * cols + i * cols + j


def nodal_matrix(g: np.ndarray, r_row: float, r_col: float) -> sp.csc_matrix:
    """Sparse nodal conductance matrix A (2*rows*cols square). Sources and ground are folded in."""
    g = _check_inputs(g, r_row, r_col)
    if r_row == 0.0:
        raise ValueError("the nodal matrix only exists for positive wire resistance")
    rows, cols = g.shape
    g_row, g_col = 1.0 / r_row, 1.0 / r_col
    n_nodes = 2 * rows * cols

    ii, jj = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    rn = _row_node(ii, jj, cols)
    cn = _col_node(ii, jj, rows, cols)

    a_idx, b_idx, val = [], [], []

    def link(a: np.ndarray, b: np.ndarray, conductance) -> None:
        c = np.broadcast_to(conductance, a.shape).ravel()
        a = a.ravel()
        b = b.ravel()
        a_idx.extend((a, b, a, b))
        b_idx.extend((a, b, b, a))
        val.extend((c, c, -c, -c))

    link(rn[:, :-1], rn[:, 1:], g_row)  # row wire segments between cells
    link(rn, cn, g)  # the cells themselves
    link(cn[:-1, :], cn[1:, :], g_col)  # column wire segments between cells

    # Segment from each row driver to the first cell, and from each column's last
    # cell to the virtual ground: only their diagonal term stays in A.
    diag = np.zeros(n_nodes)
    diag[rn[:, 0]] += g_row
    diag[cn[-1, :]] += g_col

    a = sp.coo_matrix(
        (np.concatenate(val), (np.concatenate(a_idx), np.concatenate(b_idx))),
        shape=(n_nodes, n_nodes),
    )
    return (a + sp.diags(diag)).tocsc()


def effective_conductance(g: np.ndarray, r_row: float, r_col: float | None = None) -> np.ndarray:
    """Effective matrix T (rows, cols) such that column currents are I = V @ T."""
    if r_col is None:
        r_col = r_row
    g = _check_inputs(g, r_row, r_col)
    if r_row == 0.0:
        return g.copy()

    rows, cols = g.shape
    lu = splu(nodal_matrix(g, r_row, r_col), permc_spec=_ORDERING)
    out_nodes = _col_node(np.full(cols, rows - 1), np.arange(cols), rows, cols)
    in_nodes = _row_node(np.arange(rows), np.zeros(rows, dtype=int), cols)

    t = np.empty((rows, cols))
    n_nodes = 2 * rows * cols
    for start in range(0, cols, _RHS_BLOCK):
        stop = min(start + _RHS_BLOCK, cols)
        rhs = np.zeros((n_nodes, stop - start))
        rhs[out_nodes[start:stop], np.arange(stop - start)] = 1.0
        y = lu.solve(rhs)
        t[:, start:stop] = y[in_nodes, :] / (r_row * r_col)
    return t


def solve_column_currents(v_rows: np.ndarray, g: np.ndarray, r_row: float, r_col: float | None = None) -> np.ndarray:
    """Column currents for one input vector, by a direct nodal solve (no effective matrix).

    Slower than V @ T; kept as an independent path to test effective_conductance.
    """
    if r_col is None:
        r_col = r_row
    g = _check_inputs(g, r_row, r_col)
    v = np.asarray(v_rows, dtype=np.float64)
    rows, cols = g.shape
    if v.shape != (rows,):
        raise ValueError(f"expected {rows} row voltages, got shape {v.shape}")
    if r_row == 0.0:
        return v @ g
    b = np.zeros(2 * rows * cols)
    b[_row_node(np.arange(rows), np.zeros(rows, dtype=int), cols)] = v / r_row
    x = splu(nodal_matrix(g, r_row, r_col), permc_spec=_ORDERING).solve(b)
    return x[_col_node(np.full(cols, rows - 1), np.arange(cols), rows, cols)] / r_col


def first_order_currents(v_rows: np.ndarray, g: np.ndarray, r_row: float, r_col: float | None = None) -> np.ndarray:
    """Cheap first-order IR-drop model, for comparison with the exact solve.

    Wire currents are taken from the ideal cell currents V_i * G_ij, the voltage
    drops they cause along rows and columns are added up, and each cell current is
    recomputed once with the degraded voltages. It ignores how the drops change
    the wire currents in turn, so it is accurate only while r * G * size is small.
    Accepts a batch v_rows (..., rows).
    """
    if r_col is None:
        r_col = r_row
    g = _check_inputs(g, r_row, r_col)
    v = np.asarray(v_rows, dtype=np.float64)
    if v.shape[-1] != g.shape[0]:
        raise ValueError(f"{v.shape[-1]} row voltages for a crossbar with {g.shape[0]} rows")

    i0 = v[..., :, None] * g  # ideal cell currents (..., rows, cols)
    # Row segment k (feeding cell k from the left) carries every cell current at k and beyond.
    row_seg = np.flip(np.cumsum(np.flip(i0, axis=-1), axis=-1), axis=-1)
    row_drop = r_row * np.cumsum(row_seg, axis=-1)
    # Column segment below cell k carries every cell current at k and above;
    # the column voltage at cell i is the drop over all segments from i down to ground.
    col_seg = np.cumsum(i0, axis=-2)
    col_v = r_col * np.flip(np.cumsum(np.flip(col_seg, axis=-2), axis=-2), axis=-2)
    cell = g * (v[..., :, None] - row_drop - col_v)
    return cell.sum(axis=-2)
