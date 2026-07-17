import unittest

import numpy as np

from c_hide_nn_mfiga import eval_c_hide_nn_mfiga_shape_1d
from c_hide_nn_mfiga_galerkin import (
    compute_c_hide_nn_mfiga_errors_1d,
    element_integration_subintervals_1d,
    solve_c_hide_nn_mfiga_poisson_1d,
)
from Bar_problem import ORIGINAL_C_HIDENN_BAR


class CHiDeNNMFIGAGalerkinStage4Tests(unittest.TestCase):
    def test_matches_original_c_hidenn_uniform_bar_case(self):
        problem = ORIGINAL_C_HIDENN_BAR
        nodes = np.linspace(0.0, problem.Length, 33)
        result = solve_c_hide_nn_mfiga_poisson_1d(
            nodes,
            source=problem.distributed_load,
            dirichlet={0: problem.Left_displacement},
            degree=2,
            patch_size=5,
            quad_order=8,
            problem=problem,
        )
        l2, h1 = compute_c_hide_nn_mfiga_errors_1d(
            result,
            exact=problem.exact_displacement,
            exact_gradient=problem.exact_strain,
            quad_order=20,
        )
        self.assertLess(l2, 1e-10)
        self.assertLess(h1, 1e-10)
        self.assertAlmostEqual(result.coefficients[-1], 0.5, places=10)
    def test_linear_patch_test(self):
        nodes = np.linspace(0.0, 1.0, 9)
        result = solve_c_hide_nn_mfiga_poisson_1d(
            nodes,
            source=lambda x: 0.0,
            dirichlet={0: 0.3, len(nodes) - 1: 1.7},
        )
        expected = 0.3 + 1.4 * nodes
        np.testing.assert_allclose(
            result.coefficients, expected, rtol=0.0, atol=2e-11
        )

        for x in np.linspace(0.0, 1.0, 101):
            shape = eval_c_hide_nn_mfiga_shape_1d(x, nodes, result.patches)
            self.assertAlmostEqual(shape.shape @ result.coefficients, 0.3 + 1.4*x, places=10)
            self.assertAlmostEqual(shape.gradient @ result.coefficients, 1.4, places=9)

    def test_sine_poisson_solution_accuracy(self):
        nodes = np.linspace(0.0, 1.0, 9)
        result = solve_c_hide_nn_mfiga_poisson_1d(
            nodes,
            source=lambda x: np.pi**2 * np.sin(np.pi*x),
            dirichlet={0: 0.0, len(nodes) - 1: 0.0},
        )
        l2, h1 = compute_c_hide_nn_mfiga_errors_1d(
            result,
            exact=lambda x: np.sin(np.pi*x),
            exact_gradient=lambda x: np.pi*np.cos(np.pi*x),
        )
        self.assertLess(l2, 2e-3)
        self.assertLess(h1, 2e-2)

    def test_sine_poisson_refinement_reduces_both_errors(self):
        errors = []
        for element_count in (8, 16):
            nodes = np.linspace(0.0, 1.0, element_count + 1)
            result = solve_c_hide_nn_mfiga_poisson_1d(
                nodes,
                source=lambda x: np.pi**2 * np.sin(np.pi*x),
                dirichlet={0: 0.0, len(nodes) - 1: 0.0},
            )
            errors.append(
                compute_c_hide_nn_mfiga_errors_1d(
                    result,
                    exact=lambda x: np.sin(np.pi*x),
                    exact_gradient=lambda x: np.pi*np.cos(np.pi*x),
                )
            )
        self.assertLess(errors[1][0], errors[0][0])
        self.assertLess(errors[1][1], errors[0][1])

    def test_nonuniform_mesh_linear_patch_test(self):
        nodes = np.array([0.0, 0.04, 0.16, 0.38, 0.57, 0.82, 1.0])
        result = solve_c_hide_nn_mfiga_poisson_1d(
            nodes,
            source=lambda x: 0.0,
            dirichlet={0: -0.2, len(nodes) - 1: 0.8},
        )
        np.testing.assert_allclose(
            result.coefficients, nodes - 0.2, rtol=0.0, atol=2e-10
        )

    def test_element_quadrature_is_split_at_patch_knots(self):
        nodes = np.linspace(0.0, 1.0, 9)
        result = solve_c_hide_nn_mfiga_poisson_1d(
            nodes,
            source=lambda x: 0.0,
            dirichlet={0: 0.0, len(nodes) - 1: 1.0},
        )
        all_intervals = [
            element_integration_subintervals_1d(e, nodes, result.patches)
            for e in range(len(nodes) - 1)
        ]
        self.assertTrue(any(len(intervals) > 1 for intervals in all_intervals))


if __name__ == "__main__":
    unittest.main()
