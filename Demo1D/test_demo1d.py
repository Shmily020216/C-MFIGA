import unittest

import numpy as np

from Bar1D import compute_errors, greville_points, solve_poisson_1d
from Bar_problem import BarProblem1D
from bspline_basis import bspline_basis_all, bspline_derivative_all
from direct_rkiga_baseline import (
    BASELINE_PROBLEM,
    REFERENCE,
    REFERENCE_KNOTS,
    run_direct_rkiga_baseline,
    run_direct_rkiga_weak_baseline,
    verify_direct_rkiga_weak_baseline,
)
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

    def test_original_bar_right_traction_is_neumann_data(self):
        problem = BarProblem1D(Right_traction=0.35)
        degree = 2
        knots, coeffs = solve_poisson_1d(
            degree=degree, num_elems=8, form="weak", problem=problem
        )
        rel_l2, rel_h1 = compute_errors(
            degree, knots, coeffs, problem=problem
        )
        self.assertLess(rel_l2, 1e-11)
        self.assertLess(rel_h1, 1e-11)

        knots_s, coeffs_s = solve_poisson_1d(
            degree=degree, num_elems=8, form="strong", problem=problem
        )
        rel_l2_s, rel_h1_s = compute_errors(
            degree, knots_s, coeffs_s, problem=problem
        )
        self.assertLess(rel_l2_s, 1e-10)
        self.assertLess(rel_h1_s, 1e-10)

    def test_frozen_direct_rkiga_strong_baseline(self):
        result = run_direct_rkiga_baseline(form="strong")
        reference = REFERENCE["strong"]

        np.testing.assert_allclose(result.knots, REFERENCE_KNOTS, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            result.coefficients, reference["coefficients"], rtol=1e-11, atol=1e-12
        )
        self.assertAlmostEqual(result.relative_l2, reference["relative_l2"], places=12)
        self.assertAlmostEqual(result.relative_h1, reference["relative_h1"], places=12)
        self.assertLess(result.strong_residual_inf, 1e-11)

    def test_frozen_direct_rkiga_weak_baseline(self):
        result = run_direct_rkiga_weak_baseline()
        reference = REFERENCE["weak"]

        np.testing.assert_allclose(result.knots, REFERENCE_KNOTS, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            result.coefficients, reference["coefficients"], rtol=1e-11, atol=1e-12
        )
        self.assertAlmostEqual(result.relative_l2, reference["relative_l2"], places=12)
        self.assertAlmostEqual(result.relative_h1, reference["relative_h1"], places=12)
        self.assertIsNone(result.strong_residual_inf)

    def test_direct_weak_baseline_problem_data_are_frozen(self):
        self.assertEqual(BASELINE_PROBLEM.Length, 1.0)
        self.assertEqual(BASELINE_PROBLEM.Modulus, 1.0)
        self.assertEqual(BASELINE_PROBLEM.Area, 1.0)
        self.assertEqual(BASELINE_PROBLEM.Body_force, 1.0)
        self.assertEqual(BASELINE_PROBLEM.Left_displacement, 0.0)
        self.assertEqual(BASELINE_PROBLEM.Right_traction, 0.0)

    def test_direct_weak_baseline_verifier(self):
        result = verify_direct_rkiga_weak_baseline()
        self.assertEqual(result.form, "weak")


if __name__ == "__main__":
    unittest.main()
