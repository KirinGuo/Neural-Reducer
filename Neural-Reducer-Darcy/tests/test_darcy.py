"""End-to-end tests. Run with python -m unittest discover -s tests -v."""

import os
import unittest

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch

from nr_darcy import CASES, NeuralReducer, load_case
from nr_darcy.assembly import geometry, numpy_blocks
from nr_darcy.basis import CX, CY, STRIDE, X, Y
from nr_darcy.solver import prepare


def trace(p):
    return np.stack([p[0], p[-1], p[:, 0], p[:, -1]])


class DarcyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.nr = NeuralReducer("cpu")

    def test_geometry(self):
        weights = geometry().mask
        total = np.zeros((281, 281))
        np.add.at(total, (STRIDE * CX[:, None] + X, STRIDE * CY[:, None] + Y), weights)
        np.testing.assert_array_equal(total, 1)
        self.assertEqual(len(CX), 961)
        self.assertEqual(geometry().ptr.size, 3845)

    def test_bad_data(self):
        k, walls = load_case("saddle")
        wrong = walls.copy()
        wrong[0, 0] += 0.1
        for bad in [(k.T[:-1], walls), (-k, walls), (k, wrong), (k, walls * np.nan)]:
            with self.assertRaises(ValueError):
                self.nr.solve(*bad)

    def test_linear_pressure(self):
        # Exact for a homogeneous coefficient, with a nonzero constant term.
        k = np.full((40, 40), 2.5)
        def affine(n):
            axis = np.linspace(-1, 1, n)
            return 0.7 + 0.4*axis[None, :] - 1.2*axis[:, None]
        g = trace(affine(41))
        p, info = self.nr.solve(k, g, diagnostics=True)
        np.testing.assert_allclose(p, affine(281), atol=2e-10, rtol=0)
        self.assertLess(info["affine_max_abs"], 1e-11)
        self.assertLess(info["reduced_residual"], 1e-9)

    def test_new_material_and_load(self):
        # Probe heterogeneous exterior windows and a changed pressure trace.
        # Superposition must hold since both local bases only depend on K.
        k = np.exp(np.random.default_rng(14).uniform(-0.7, 0.7, (40, 40)))
        a, b = (load_case(name)[1] for name in ("saddle", "continuous"))
        combined = a + 0.25*b
        p, info = self.nr.solve(k, combined, diagnostics=True)
        np.testing.assert_allclose(p, self.nr.solve(k, a) + 0.25*self.nr.solve(k, b),
                                   atol=2e-10, rtol=0)
        np.testing.assert_allclose(trace(p), prepare(k, combined)[1], atol=2e-12, rtol=0)
        self.assertLess(info["affine_max_abs"], 1e-11)

    def test_cases(self):
        for case in CASES:
            with self.subTest(case=case):
                k, walls = load_case(case)
                k0, g0 = k.copy(), walls.copy()
                p, stats = self.nr.solve(k, walls, diagnostics=True)
                np.testing.assert_array_equal(k, k0)
                np.testing.assert_array_equal(walls, g0)
                self.assertEqual(p.shape, (281, 281))
                self.assertEqual((stats["free"], stats["total"]), (3600, 3844))
                self.assertEqual((stats["interior_patches"], stats["boundary_patches"]), (841, 120))
                self.assertLess(stats["boundary_max_abs"], 1e-11)
                self.assertLess(stats["affine_max_abs"], 1e-11)
                self.assertLess(stats["reduced_residual"], 1e-9)
                self.assertTrue(np.isfinite(p).all())
                np.testing.assert_allclose(trace(p), prepare(k, walls)[1], rtol=0, atol=1e-11)

    @unittest.skipUnless(os.getenv("NR_TEST_NATIVE") == "1", "optional local C++ build")
    def test_compiled_kernel(self):
        from nr_darcy.accelerate import NativeIntegrator
        rng = np.random.default_rng(18)
        k = rng.uniform(0.1, 3.0, 280**2)
        shape = rng.standard_normal((len(CX) * 121, 5))
        a = NativeIntegrator(2)(geometry(), k, shape)
        b = numpy_blocks(geometry(), k, shape)
        np.testing.assert_allclose(a, b, atol=2e-11, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
