import unittest

import numpy as np

from bspline_basis import bspline_basis_all, bspline_derivative_all
from mfiga_patch import (
    build_mfiga_patch_topology_1d,
    diagnose_mfiga_patch_shape_1d,
    eval_mfiga_patch_shape_1d,
    eval_raw_mfiga_patch_shape_1d,
)


class MFIGAPatchStage2Tests(unittest.TestCase):
    def setUp(self):
        nodes = np.linspace(0.0, 1.0, 9)
        self.patches = build_mfiga_patch_topology_1d(
            nodes, degree=2, patch_size=5
        )

    def test_patch_shape_matches_local_cox_de_boor_basis(self):
        for patch in (self.patches[0], self.patches[4], self.patches[-1]):
            for xi in np.linspace(0.0, 1.0, 31, endpoint=False):
                x = patch.local_to_physical(xi)
                shape = eval_mfiga_patch_shape_1d(x, patch)
                basis = bspline_basis_all(xi, patch.degree, patch.knots)
                deriv_x = (
                    bspline_derivative_all(xi, patch.degree, patch.knots)
                    / patch.length
                )

                np.testing.assert_allclose(shape.phi, basis, rtol=0.0, atol=1e-10)
                np.testing.assert_allclose(
                    shape.dphi_dx, deriv_x, rtol=0.0, atol=1e-9
                )

    def test_stage2_uses_raw_mode_without_nodal_correction(self):
        patch = self.patches[4]
        shape = eval_raw_mfiga_patch_shape_1d(
            patch.local_to_physical(0.43), patch
        )
        self.assertEqual(shape.mode, "bspline")
        self.assertFalse(hasattr(patch, "nodal_correction"))

    def test_diagnostics_include_independent_bspline_comparison(self):
        diagnostics = diagnose_mfiga_patch_shape_1d(self.patches[4])
        self.assertLess(diagnostics["max_bspline_basis_error"], 1e-10)
        self.assertLess(diagnostics["max_bspline_gradient_error"], 1e-9)

    def test_partition_of_unity_and_gradient_sum(self):
        for patch in self.patches:
            diagnostics = diagnose_mfiga_patch_shape_1d(patch)
            self.assertLess(diagnostics["max_pou_error"], 1e-10)
            self.assertLess(diagnostics["max_grad_pou_error"], 1e-9)

    def test_marsden_linear_and_quadratic_reproduction(self):
        for patch in self.patches:
            diagnostics = diagnose_mfiga_patch_shape_1d(patch)
            self.assertLess(diagnostics["max_reproduction_error"], 1e-10)
            self.assertLess(
                diagnostics["max_grad_reproduction_error"], 1e-8
            )

    def test_active_support_and_global_mapping_are_returned(self):
        patch = self.patches[4]
        shape = eval_mfiga_patch_shape_1d(
            patch.local_to_physical(0.5), patch
        )

        self.assertEqual(len(shape.active_local_ids), patch.degree + 1)
        np.testing.assert_array_equal(shape.global_node_ids, patch.global_node_ids)
        self.assertTrue(np.all(np.isfinite(shape.phi)))
        self.assertTrue(np.isfinite(shape.moment_condition_number))

    def test_nonuniform_physical_patch_preserves_local_diagnostics(self):
        nodes = np.array([0.0, 0.04, 0.16, 0.38, 0.57, 0.82, 1.0])
        patch = build_mfiga_patch_topology_1d(
            nodes, degree=2, patch_size=5
        )[3]
        diagnostics = diagnose_mfiga_patch_shape_1d(patch)

        self.assertLess(diagnostics["max_pou_error"], 1e-10)
        self.assertLess(diagnostics["max_grad_pou_error"], 1e-9)
        self.assertLess(diagnostics["max_reproduction_error"], 1e-10)
        self.assertLess(diagnostics["max_grad_reproduction_error"], 1e-8)

    def test_outside_patch_evaluation_is_rejected(self):
        patch = self.patches[4]
        with self.assertRaises(ValueError):
            eval_mfiga_patch_shape_1d(patch.x_min - 1e-4, patch)
        with self.assertRaises(ValueError):
            eval_mfiga_patch_shape_1d(patch.x_max + 1e-4, patch)


if __name__ == "__main__":
    unittest.main()
