import unittest

import numpy as np

from bspline import bspline_basis_all, bspline_derivative_all
from two_layer_rkiga import (
    build_local_patches_1d,
    build_outer_mesh_1d,
    diagnose_two_layer_basis_1d,
    evaluate_nodal_patch_basis,
    evaluate_raw_patch_basis,
    evaluate_two_layer_basis,
)


class TwoLayerRKIGABasisTests(unittest.TestCase):
    def setUp(self):
        self.mesh = build_outer_mesh_1d(length=1.0, element_count=8)
        self.patches = build_local_patches_1d(
            self.mesh.nodes, degree=2, patch_size=5
        )

    def test_outer_mesh_and_boundary_patch_topology(self):
        self.assertEqual(self.mesh.element_count, 8)
        self.assertEqual(self.mesh.node_count, 9)
        np.testing.assert_array_equal(
            self.patches[0].global_node_ids, [0, 1, 2, 3, 4]
        )
        np.testing.assert_array_equal(
            self.patches[4].global_node_ids, [2, 3, 4, 5, 6]
        )
        np.testing.assert_array_equal(
            self.patches[-1].global_node_ids, [4, 5, 6, 7, 8]
        )

    def test_raw_local_rkiga_matches_local_bspline(self):
        for patch in (self.patches[0], self.patches[4], self.patches[-1]):
            for xi in np.linspace(0.0, 1.0, 31, endpoint=False):
                x = float(patch.local_to_physical(xi))
                raw = evaluate_raw_patch_basis(x, patch)
                reference = bspline_basis_all(xi, patch.degree, patch.knots)
                reference_gradient = (
                    bspline_derivative_all(xi, patch.degree, patch.knots)
                    / patch.length
                )
                np.testing.assert_allclose(
                    raw.shape, reference, rtol=0.0, atol=1e-10
                )
                np.testing.assert_allclose(
                    raw.gradient,
                    reference_gradient,
                    rtol=0.0,
                    atol=1e-9,
                )

    def test_local_correction_produces_physical_nodal_basis(self):
        for patch in self.patches:
            np.testing.assert_allclose(
                patch.interpolation_matrix @ patch.correction_matrix,
                np.eye(patch.node_count),
                rtol=0.0,
                atol=1e-12,
            )
            sampling = np.vstack(
                [
                    evaluate_nodal_patch_basis(x_j, patch).shape
                    for x_j in patch.physical_coordinates
                ]
            )
            np.testing.assert_allclose(
                sampling,
                np.eye(patch.node_count),
                rtol=0.0,
                atol=1e-9,
            )

    def test_final_two_layer_basis_diagnostics(self):
        diagnostics = diagnose_two_layer_basis_1d(
            self.mesh.nodes, self.patches
        )
        self.assertLess(diagnostics["max_pou_error"], 1e-9)
        self.assertLess(diagnostics["max_grad_pou_error"], 1e-8)
        self.assertLess(diagnostics["max_linear_reproduction_error"], 1e-9)
        self.assertLess(
            diagnostics["max_linear_gradient_reproduction_error"], 1e-8
        )
        self.assertLess(diagnostics["max_nodal_identity_error"], 1e-9)
        self.assertAlmostEqual(
            diagnostics["sampling_condition_number"], 1.0, places=9
        )
        self.assertLess(
            diagnostics["max_gradient_finite_difference_error"], 2e-6
        )

    def test_final_support_is_two_outer_patch_union(self):
        result = evaluate_two_layer_basis(0.43, self.mesh.nodes, self.patches)
        allowed = np.union1d(
            self.patches[result.element_nodes[0]].global_node_ids,
            self.patches[result.element_nodes[1]].global_node_ids,
        )
        outside = np.setdiff1d(np.arange(self.mesh.node_count), allowed)
        np.testing.assert_allclose(result.shape[outside], 0.0, atol=0.0)
        np.testing.assert_allclose(result.gradient[outside], 0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
