import unittest

import numpy as np

from Bar1D import compute_errors, solve_poisson_1d
from bspline_basis import bspline_basis_all, bspline_derivative_all
from monomial_vector import rk_iga_shape_1d
from open_knot_vector import open_knot_vector


class Demo1DTests(unittest.TestCase):
    def test_rk_iga_matches_bspline_basis(self):
        degree = 2
        knots = open_knot_vector(num_elems=6, degree=degree, extra_knots=[0.4, 0.7])

        for xi in np.linspace(0.0, 1.0, 51):
            xi_eval = xi - 1e-12 if abs(xi - 1.0) < 1e-14 else xi

            phi, dphi, _ = rk_iga_shape_1d(xi_eval, degree, knots)
            basis = bspline_basis_all(xi_eval, degree, knots)
            deriv = bspline_derivative_all(xi_eval, degree, knots)

            self.assertLess(np.max(np.abs(phi - basis)), 1e-9)
            self.assertLess(np.max(np.abs(dphi - deriv)), 1e-7)

    def test_strong_form_poisson_solution_accuracy(self):
        degree = 2
        knots, coeffs = solve_poisson_1d(degree=degree, num_elems=8)
        rel_l2, rel_h1 = compute_errors(degree, knots, coeffs)

        self.assertLess(rel_l2, 1e-2)
        self.assertLess(rel_h1, 2e-2)

    def test_weak_form_reference_solution_accuracy(self):
        degree = 2
        knots, coeffs = solve_poisson_1d(degree=degree, num_elems=8, form="weak")
        rel_l2, rel_h1 = compute_errors(degree, knots, coeffs)

        self.assertLess(rel_l2, 1e-3)
        self.assertLess(rel_h1, 1e-2)


if __name__ == "__main__":
    unittest.main()
