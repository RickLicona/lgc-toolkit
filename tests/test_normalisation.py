import unittest

import numpy as np

from lgctk import NormalisationError, unit_determinant
from lgctk.normalisation import LOGDET_TOL


def random_spd(rng, n, c):
    A = rng.standard_normal((n, c, 3 * c))
    return A @ A.transpose(0, 2, 1) / (3 * c) + 0.1 * np.eye(c)


class TestUnitDeterminant(unittest.TestCase):
    def setUp(self):
        self.X = random_spd(np.random.default_rng(0), 20, 6)

    def test_identity_is_fixed(self):
        np.testing.assert_allclose(unit_determinant(np.eye(5)[None]), np.eye(5)[None], rtol=0, atol=1e-15)

    def test_diagonal_analytic(self):
        # det diag(1, 4, 16) = 64, cube root 4
        out = unit_determinant(np.diag([1.0, 4.0, 16.0])[None])
        np.testing.assert_allclose(out[0], np.diag([0.25, 1.0, 4.0]), rtol=1e-14)

    def test_unit_log_determinant(self):
        sign, logdet = np.linalg.slogdet(unit_determinant(self.X))
        self.assertTrue((sign == 1).all())
        self.assertLessEqual(np.abs(logdet).max(), LOGDET_TOL)

    def test_positive_multiple_of_input(self):
        # same eigenvectors and eigenvalue ratios: N(C) = c * C with c > 0, per matrix
        out = unit_determinant(self.X)
        ratio = out / self.X
        np.testing.assert_allclose(ratio, ratio[:, :1, :1] * np.ones_like(ratio), rtol=1e-12)
        self.assertTrue((ratio[:, 0, 0] > 0).all())
        ev_in, ev_out = np.linalg.eigvalsh(self.X), np.linalg.eigvalsh(out)
        np.testing.assert_allclose(ev_out / ev_out[:, -1:], ev_in / ev_in[:, -1:], rtol=1e-10)

    def test_invariant_to_positive_scaling(self):
        scales = np.array([1e-6, 0.5, 3.0, 1e6] * 5)[:, None, None]
        np.testing.assert_allclose(unit_determinant(scales * self.X), unit_determinant(self.X), rtol=1e-10)

    def test_idempotent(self):
        once = unit_determinant(self.X)
        np.testing.assert_allclose(unit_determinant(once), once, rtol=1e-12)

    def test_extreme_determinants_do_not_overflow(self):
        big = 1e150 * np.eye(8)[None]          # det = 1e1200 overflows float64; logdet does not
        np.testing.assert_allclose(unit_determinant(big)[0], np.eye(8), rtol=1e-12)

    def test_new_float64_array_and_no_mutation(self):
        X32 = self.X.astype(np.float32)
        before = X32.copy()
        out = unit_determinant(X32)
        self.assertEqual(out.dtype, np.float64)
        self.assertEqual(out.shape, X32.shape)
        np.testing.assert_array_equal(X32, before)
        out64 = unit_determinant(self.X)
        self.assertFalse(np.shares_memory(out64, self.X))

    def test_symmetry_within_tolerance_accepted(self):
        X = self.X.copy()
        X[:, 0, 1] += 1e-9
        unit_determinant(X)

    def test_rejected_inputs(self):
        X = self.X
        asym = X.copy()
        asym[3, 0, 1] += 1e-3
        singular = np.zeros((1, 3, 3))
        singular[0, :2, :2] = np.eye(2)                     # positive semidefinite, rank 2
        indefinite = np.diag([-1.0, -2.0, 3.0])[None]       # determinant +6, two negative eigenvalues
        nan, inf = X.copy(), X.copy()
        nan[0, 0, 0], inf[0, 0, 0] = np.nan, np.inf
        cases = {
            "2-D": X[0], "non-square": X[:, :, :5], "empty stack": X[:0], "zero size": np.zeros((2, 0, 0)),
            "complex": X.astype(complex), "boolean": np.ones((1, 2, 2), dtype=bool), "object": X.astype(object),
            "NaN": nan, "Inf": inf, "asymmetric": asym, "semidefinite": singular, "indefinite with det > 0": indefinite,
        }
        for name, bad in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                unit_determinant(bad)

    def test_normalisation_error_is_raised(self):
        # valid SPD input (eigenvalues 1e300 and 1e-12 x 100, all resolved by eigvalsh) whose normalised entries
        # overflow: det^(1/101) = 10^(-900/101), so the first entry becomes ~1e308.9 (not finite in float64). The
        # output threshold is not changed to trigger this branch.
        X = np.diag([1e300] + [1e-12] * 100)[None]
        self.assertGreater(np.linalg.eigvalsh(X[0]).min(), 0)
        with self.assertRaises(NormalisationError):
            unit_determinant(X)

    def test_normalisation_error_is_not_value_error(self):
        self.assertTrue(issubclass(NormalisationError, ArithmeticError))
        self.assertFalse(issubclass(NormalisationError, ValueError))

    def test_no_label_argument(self):
        import inspect
        self.assertEqual(list(inspect.signature(unit_determinant).parameters), ["covs"])


if __name__ == "__main__":
    unittest.main()
