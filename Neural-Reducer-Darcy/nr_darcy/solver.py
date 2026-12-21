"""Neural Reducer for the fixed 40 x 40 material grid with four prescribed walls."""

from pathlib import Path
import numpy as np

from . import assembly
from .basis import SIZE, basis, prescribe
from .network import Predictor

CASES = ("continuous", "saddle", "contrast")
DATA = Path(__file__).resolve().parents[1] / "data"


def load_case(case):
    """Return permeability[y,x] and wall pressures[bottom,top,left,right]."""
    if case not in CASES:
        raise ValueError(f"Unknown case {case}")
    return tuple(np.loadtxt(DATA / f"{case}_{part}.csv", delimiter=",") for part in ("K", "walls"))


def prepare(permeability, walls):
    k, g = np.asarray(permeability), np.asarray(walls)
    if k.shape != (40, 40) or g.shape != (4, 41) or any(a.dtype.kind not in "iuf" for a in (k, g)):
        raise ValueError("Expected real arrays of shape (40,40) and (4,41)")
    if not (np.isfinite(k).all() and np.isfinite(g).all() and np.all(k > 0)):
        raise ValueError("Inputs must be finite and permeabilities positive")
    if not np.array_equal(g[:2, [0, -1]], g[2:, [0, -1]].T):
        raise ValueError("Inconsistent pressures at a corner")
    k = k.T.astype(np.float64, copy=False).repeat(7, axis=0).repeat(7, axis=1)
    coarse = np.linspace(0, 1, 41)
    fine = np.linspace(0, 1, SIZE+1)
    return k, np.stack([np.interp(fine, coarse, v) for v in g])


class NeuralReducer:
    """Construct a solver once. Every solve builds both local bases afresh."""

    def __init__(self, device="cpu", *, native=False, threads=8):
        self.predictor = Predictor(device)
        self.integrate = assembly.numpy_blocks
        if native:
            from .accelerate import NativeIntegrator
            self.integrate = NativeIntegrator(threads)
        assembly.geometry()

    def solve(self, permeability, walls, *, diagnostics=False):
        """Return nodal pressure [y,x]. With diagnostics, also return checks."""
        k, g = prepare(permeability, walls)
        phi = basis(k, self.predictor)
        lift, fixed, values = prescribe(phi, g)
        upper, rhs = assembly.assemble(k, phi, lift, self.integrate)
        solution = assembly.solve_system(upper, rhs, fixed, values)
        pressure = assembly.recover(phi, lift, solution)
        if not np.isfinite(pressure).all():
            raise ArithmeticError("Nonfinite pressure field")
        if not diagnostics:
            return pressure
        from .basis import EDGE, CORNERS, NODES
        geo = assembly.geometry()
        free = ~fixed
        residual = (assembly.apply_upper(geo, upper, solution) - rhs)[free]
        applied = (rhs - assembly.apply_upper(geo, upper, values))[free]
        target = np.column_stack([np.ones(121), NODES])
        defect = 0.0
        for mask, length in ((EDGE, 5), (~EDGE, 11)):
            control = np.column_stack([np.ones(4), CORNERS * length])
            defect = max(defect, np.abs(phi[mask] @ control - target).max())
        boundary = np.stack((pressure[0], pressure[-1], pressure[:, 0], pressure[:, -1]))
        return pressure, {
            "free": int(free.sum()), "total": int(len(fixed)),
            "boundary_patches": int(EDGE.sum()), "interior_patches": int((~EDGE).sum()),
            "affine_max_abs": float(defect),
            "boundary_max_abs": float(np.abs(boundary - g).max()),
            "reduced_residual": float(np.linalg.norm(residual) / max(np.linalg.norm(applied), 1e-30)),
        }
