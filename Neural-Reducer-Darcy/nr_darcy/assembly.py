"""Projection of the overlapping weak form onto the four coefficients per patch."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.linalg import solveh_banded

from .basis import CHARTS, CX, CY, SIZE, STRIDE, X, Y


def _gram_table():
    """Integrate grad(w_i N_a) dot grad(w_j N_b) on the unit square.

    Each weight is bilinear. Its four vertex values are either 0 or 1,
    so four bits index the exact weight on an element. The physical length
    scale cancels in the 2D diffusion integral for a square.
    """
    masks = (np.arange(16)[:, None] >> np.arange(4)) & 1
    points, weights = np.polynomial.legendre.leggauss(3)
    gram = np.zeros((16, 16, 4, 4))
    for s, ws in zip((points + 1) / 2, weights / 2):
        for t, wt in zip((points + 1) / 2, weights / 2):
            n = np.array([(1-s)*(1-t), s*(1-t), s*t, (1-s)*t])
            grad = np.array([[t-1, 1-t, t, -t], [s-1, -s, s, 1-s]])
            d = (masks @ n)[:, None, None] * grad + (masks @ grad.T)[:, :, None] * n
            gram += ws * wt * np.einsum("ixa,jxb->ijab", d, d)
    return gram.reshape(256, 4, 4)


def _pairs():
    # Only the diagonal and four forward neighbours enter the upper triangle.
    a = np.arange(CHARTS**2)
    pairs = []
    for dx, dy in ((0, 0), (0, 1), (1, -1), (1, 0), (1, 1)):
        i = a[(CX + dx < CHARTS) & (CY + dy >= 0) & (CY + dy < CHARTS)]
        pairs.append(np.stack([i, i + CHARTS * dx + dy], axis=1))
    ab = np.vstack(pairs)
    return ab[np.lexsort((ab[:, 1], ab[:, 0]))].T.copy()


@lru_cache(maxsize=1)
def geometry():
    """Cache only problem-independent quadrature, connectivity and indices."""
    a, b = _pairs()
    # Nodes have one owner. In the overlapping cell the weight transitions
    # continuously between the two adjacent rows of nodes.
    x = CX[:, None]
    y = CY[:, None]
    mask = ~(((X == 0) & (x > 0)) | ((X == 10) & (x < CHARTS-1)) |
             ((Y == 0) & (y > 0)) | ((Y == 10) & (y < CHARTS-1)))
    start = STRIDE * (CX * SIZE + CY)
    cell = np.arange(100)
    ix, iy = cell // 10, cell % 10
    nodes = (11 * ix + iy)[:, None] + [0, 11, 12, 1]
    code = mask[:, nodes] @ np.array([1, 2, 4, 8])
    tx = ix - STRIDE * (CX[b] - CX[a])[:, None]
    ty = iy - STRIDE * (CY[b] - CY[a])[:, None]
    pair, left = np.nonzero((tx >= 0) & (tx < 10) & (ty >= 0) & (ty < 10))
    right = (10 * tx + ty)[pair, left]
    coeff = start[a[pair]] + SIZE * ix[left] + iy[left]
    gram_id = 16 * code[a[pair], left] + code[b[pair], right]
    offsets = np.r_[0, np.bincount(pair).cumsum()].astype(np.int32)
    # Per-cell data: first vertex in each patch, permeability index, Gram index.
    cells = np.column_stack((121*a[pair]+nodes[left, 0], 121*b[pair]+nodes[right, 0],
                             coeff, gram_id)).astype(np.int32)
    # Map condensed 4 x 4 blocks to sorted upper CSR without a sparse scatter.
    rows = np.broadcast_to(4*a[:, None, None] + np.arange(4)[:, None], (len(a), 4, 4))
    cols = np.broadcast_to(4*b[:, None, None] + np.arange(4), rows.shape)
    selected = np.flatnonzero((rows <= cols).ravel())
    order = selected[np.lexsort((cols.ravel()[selected], rows.ravel()[selected]))]
    ii, jj = rows.ravel()[order], cols.ravel()[order]
    ptr = np.r_[0, np.bincount(ii).cumsum()].astype(np.int32)
    # At a node, the weighted sum selects its single nonzero patch value.
    grid = np.arange(SIZE + 1)
    patch = np.clip((grid - 1) // STRIDE, 0, CHARTS-1)
    local = grid - STRIDE * patch
    owner = ((patch[:, None] * CHARTS + patch) * 121 + 11 * local[:, None] + local)
    return SimpleNamespace(a=a, b=b, cells=cells, gram=_gram_table(), offsets=offsets,
                           ii=ii, jj=jj.astype(np.int32), ptr=ptr, order=order,
                           owner=owner, mask=mask, band=jj-ii, width=int((jj-ii).max())+1)


def numpy_blocks(geo, k, shape):
    """Vectorized cell integration. The fifth column holds the known lift."""
    blocks = np.empty((len(geo.a), 5, 5))
    step = 512
    corners = np.array([0, 11, 12, 1])
    for first in range(0, len(blocks), step):
        subset = geo.offsets[first:first + step + 1]
        l, r, cell, g = geo.cells[subset[0]:subset[-1]].T
        left = shape[l[:, None] + corners]
        right = shape[r[:, None] + corners]
        kg = geo.gram[g] * k[cell, None, None]
        values = left.transpose(0, 2, 1) @ (kg @ right)
        blocks[first:first + step] = np.add.reduceat(values, subset[:-1] - subset[0], axis=0)
    return blocks


def assemble(k, phi, lift, integrate):
    geo = geometry()
    shape = np.empty((len(CX), 121, 5))
    shape[:, :, :4], shape[:, :, 4] = phi, lift
    blocks = integrate(geo, k.ravel(), shape.reshape(-1, 5))
    upper = blocks[:, :4, :4].ravel()[geo.order]
    # Include the lift from both sides of an off-diagonal block exactly once.
    rhs = -np.add.reduceat(blocks[:, :4, 4], np.flatnonzero(geo.a == geo.b), axis=0)
    cross = geo.a != geo.b
    np.add.at(rhs, geo.b[cross], -blocks[cross, 4, :4])
    return upper, rhs.ravel()


def apply_upper(geo, upper, vector):
    """Multiply by the symmetric matrix stored as its upper triangle."""
    return (np.bincount(geo.ii, upper * vector[geo.jj]) +
            np.bincount(geo.jj, upper * vector[geo.ii]) -
            upper[geo.ptr[:-1]] * vector)


def solve_system(upper, rhs, fixed, values):
    """Eliminate prescribed values and scale the diagonal before factorization.

    The 244 constrained entries retain identity rows in the 3844-row storage.
    The reduced equilibrium problem has 3600 free coefficients.
    """
    geo = geometry()
    diag = upper[geo.ptr[:-1]]
    if not np.all(diag > 0):
        raise ArithmeticError("Nonpositive diagonal in the reduced matrix")
    scale = 1.0 / np.sqrt(diag)
    scale[fixed] = 0.0
    rhs = (rhs - apply_upper(geo, upper, values)) * scale
    rhs[fixed] = values[fixed]
    data = upper * scale[geo.ii] * scale[geo.jj]
    data[geo.ptr[:-1]] = 1.0
    # By symmetry, A[i,j] in upper CSR is A[j,i] in lower band storage.
    # Every call performs a new Cholesky factorization of the reduced system.
    band = np.zeros((len(rhs), geo.width))
    band[geo.ii, geo.band] = data
    coeff = solveh_banded(band.T, rhs, lower=True, overwrite_ab=True,
                          overwrite_b=True, check_finite=False)
    scale[fixed] = 1.0
    return coeff * scale


def recover(phi, lift, coeff):
    local = np.einsum("ijk,ik->ij", phi, coeff.reshape(-1, 4)) + lift
    return local.ravel()[geometry().owner].T.copy()
