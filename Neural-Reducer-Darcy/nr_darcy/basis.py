"""Local spaces, affine completion, and Dirichlet lifting.

The solver uses x-major ordering internally. Input/output fields and the
network use y-major ordering. Local corners run counterclockwise from (0, 0).
"""

import numpy as np

CHARTS = 31
STRIDE = 9
SIZE = STRIDE * CHARTS + 1   # fine cells per axis
CX, CY = np.indices((CHARTS, CHARTS)).reshape(2, -1)
X, Y = np.indices((11, 11)).reshape(2, -1)
NODES = np.column_stack((X, Y)) - 5
CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
EXTRA = np.array([1.0, -1.0, 1.0, -1.0]) * 0.5
EDGE = (CX == 0) | (CX == CHARTS - 1) | (CY == 0) | (CY == CHARTS - 1)
ANGLES = np.select([CY == 0, CY == CHARTS - 1, CX == 0, CX == CHARTS - 1],
                   [0, 2, 1, 3], default=0)[EDGE]
RETAINED = np.array([0, 2, 3, 4, 5, 6, 7, 8, 10])
P = np.column_stack([np.interp(np.arange(11), RETAINED, e) for e in np.eye(9)])
LINEAR = np.column_stack((np.ones(81), np.repeat(RETAINED - 5, 9), np.tile(RETAINED - 5, 9)))
PROJECT = np.linalg.pinv(LINEAR)


def bezier(edges):
    """Cubic trace with fixed endpoints and two energy-minimizing controls."""
    t = np.linspace(0.0, 1.0, 11)
    b = np.stack(((1-t)**3, 3*t*(1-t)**2, 3*t*t*(1-t), t**3), axis=1)
    d = np.diff(b, axis=0)
    h = np.einsum("...i,ij,ik->...jk", edges, d[:, 1:3], d[:, 1:3])
    f = np.einsum("...i,ij,i->...j", edges, d[:, 1:3], d[:, 3])
    return b[:, 3] - np.linalg.solve(h, f[..., None])[..., 0] @ b[:, 1:3].T


def boundary_response(windows, predictor):
    # Orient each exterior edge as y = 0. The checkerboard mode changes
    # sign under a quarter turn. Corners use the horizontal edge first.
    batch = windows.transpose(0, 2, 1).copy()
    rotations = [(j, ANGLES == j) for j in (1, 2, 3)]
    for j, mask in rotations:
        batch[mask] = np.rot90(batch[mask], -j, axes=(1, 2))
    response = predictor(batch, "boundary")
    for j, mask in rotations:
        response[mask] = (-1)**j * np.rot90(response[mask], j, axes=(1, 2))
    y = response.transpose(0, 2, 1).copy()
    curves = bezier(np.stack((windows[:, 0], windows[:, -1],
                              windows[:, :, 0], windows[:, :, -1])))
    y[:, 0], y[:, -1] = 0.5 - curves[0], curves[1] - 0.5
    y[:, :, 0], y[:, :, -1] = 0.5 - curves[2], curves[3] - 0.5
    return y.reshape(-1, 121)


def interior_response(windows, predictor):
    response = predictor(windows.transpose(0, 2, 1), "interior")
    col = response.transpose(0, 2, 1).reshape(-1, 81, 1).copy()
    col -= LINEAR @ (PROJECT @ col)
    norm = np.linalg.norm(col, axis=1, keepdims=True)
    if np.any(norm < 1e-7) or not np.isfinite(norm).all():
        raise ArithmeticError("Degenerate interior response")
    col *= 0.6 / norm
    return (P @ col.reshape(-1, 9, 9) @ P.T).reshape(-1, 121)


def basis(k, predictor):
    """Build fresh 121 x 4 local matrices. Each reproduces (1, x, y)."""
    phi = np.empty((len(CX), 121, 4))
    for mask, width, offset, predict in (
        (~EDGE, 22, 6, interior_response), (EDGE, 10, 0, boundary_response)
    ):
        view = np.lib.stride_tricks.sliding_window_view(k, (width, width))
        windows = view[STRIDE * CX[mask] - offset, STRIDE * CY[mask] - offset]
        col = predict(windows, predictor)
        # For C the four control points belong to the oversampling window.
        constant_and_linear = 0.25 + NODES @ CORNERS.T / (2 * width)
        phi[mask] = constant_and_linear + col[:, :, None] @ EXTRA[None, :]
    return phi


def prescribe(phi, walls):
    """Set prescribed corner coefficients and lift all between-corner data."""
    fixed = np.zeros((len(CX), 4), dtype=bool)
    values = np.zeros((len(CX), 4))
    lift = np.zeros((len(CX), 121))
    line = np.arange(11) / 10
    for idx, row, along, lo, hi, pressure in (
        (CY == 0, Y == 0, CX, 0, 1, walls[0]),
        (CY == CHARTS - 1, Y == 10, CX, 3, 2, walls[1]),
        (CX == 0, X == 0, CY, 0, 3, walls[2]),
        (CX == CHARTS - 1, X == 10, CY, 1, 2, walls[3]),
    ):
        patch = np.flatnonzero(idx)[:, None]
        points = np.flatnonzero(row)
        g = pressure[STRIDE * along[patch] + np.arange(11)]
        phi[patch, points] = 0
        phi[patch, points, lo] = 1 - line
        phi[patch, points, hi] = line
        lift[patch, points] = g - g[:, :1] * (1 - line) - g[:, -1:] * line
        fixed[patch, [lo, hi]] = True
        values[patch, [lo, hi]] = g[:, [0, -1]]
    return lift, fixed.ravel(), values.ravel()
