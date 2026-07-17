import unittest

import numpy as np

from c_hide_nn_mfiga_boundary import (
    diagnose_enhanced_boundary_1d,
    evaluate_endpoint_values_1d,
    validate_endpoint_dirichlet_dofs_1d,
)
from c_hide_nn_mfiga_galerkin import solve_c_hide_nn_mfiga_poisson_1d
from mfiga_patch import build_mfiga_patches_1d


class CHiDeNNMFIGABoundaryStage5Tests(unittest.TestCase):
    def test_global_sampling_matrix_is_identity(self):
        for nodes in (
            np.linspace(0.0, 1.0, 9),
            np.array([0.0, 0.04, 0.16, 0.38, 0.57, 0.82, 1.0]),
        ):
            patches = build_mfiga_patches_1d(nodes)
            diagnostics = diagnose_enhanced_boundary_1d(nodes, patches)
            self.assertLess(diagnostics.max_identity_error, 1e-9)
            self.assertLess(diagnostics.left_delta_error, 1e-9)
            self.assertLess(diagnostics.right_delta_error, 1e-9)
            self.assertAlmostEqual(
                diagnostics.sampling_condition_number, 1.0, places=9
            )

    def test_nonzero_dirichlet_values_are_satisfied_as_field_values(self):
        nodes = np.linspace(0.0, 1.0, 9)
        prescribed = {0: 1.25, len(nodes) - 1: -0.4}
        result = solve_c_hide_nn_mfiga_poisson_1d(
            nodes, source=lambda x: 0.0, dirichlet=prescribed
        )
        actual = evaluate_endpoint_values_1d(
            nodes, result.patches, result.coefficients
        )
        for dof, value in prescribed.items():
            self.assertAlmostEqual(actual[dof], value, places=12)

    def test_solver_returns_boundary_diagnostics(self):
        nodes = np.linspace(0.0, 1.0, 9)
        result = solve_c_hide_nn_mfiga_poisson_1d(
            nodes,
            source=lambda x: np.pi**2 * np.sin(np.pi*x),
            dirichlet={0: 0.0, len(nodes) - 1: 0.0},
        )
        self.assertLess(result.boundary_diagnostics.max_identity_error, 1e-9)
        self.assertLess(result.boundary_diagnostics.left_delta_error, 1e-9)
        self.assertLess(result.boundary_diagnostics.right_delta_error, 1e-9)

    def test_interior_dof_cannot_be_mislabeled_as_boundary(self):
        nodes = np.linspace(0.0, 1.0, 9)
        patches = build_mfiga_patches_1d(nodes)
        with self.assertRaises(ValueError):
            validate_endpoint_dirichlet_dofs_1d(
                nodes, patches, {0: 0.0, 4: 1.0, 8: 0.0}
            )

    def test_empty_and_nonfinite_boundary_data_are_rejected(self):
        nodes = np.linspace(0.0, 1.0, 9)
        patches = build_mfiga_patches_1d(nodes)
        with self.assertRaises(ValueError):
            validate_endpoint_dirichlet_dofs_1d(nodes, patches, {})
        with self.assertRaises(ValueError):
            validate_endpoint_dirichlet_dofs_1d(
                nodes, patches, {0: np.nan, 8: 0.0}
            )


if __name__ == "__main__":
    unittest.main()
