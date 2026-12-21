"""Opt-in CPU acceleration. Only load libraries explicitly selected by the caller."""

import ctypes as ct
from pathlib import Path
import sys

import numpy as np


def _threads(value):
    if not isinstance(value, int) or not 1 <= value <= 256:
        raise ValueError("threads must be an integer in [1, 256]")
    return value


class NativeIntegrator:
    def __init__(self, threads):
        self.threads = _threads(threads)
        ext = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
        lib = Path(__file__).with_name(f"nr_blocks.{ext}")
        if not lib.is_file():
            raise FileNotFoundError(f"Compile blocks.cpp first (see README). Missing {lib.name}")
        self.integrate = ct.CDLL(str(lib.resolve())).nr_blocks
        i = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        d = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.integrate.argtypes = [ct.c_int, ct.c_int, i, i, d, d, d, d]
        self.integrate.restype = None

    def __call__(self, geo, k, shape):
        count = len(geo.a)
        if k.shape != (280*280,) or shape.shape != (31*31*121, 5):
            raise ValueError("Unexpected fine grid or basis dimensions")
        blocks = np.empty((count, 5, 5))
        self.integrate(count, self.threads, geo.offsets, geo.cells, geo.gram, k, shape, blocks)
        return blocks
