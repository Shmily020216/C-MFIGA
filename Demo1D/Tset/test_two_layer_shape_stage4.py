import unittest

import numpy as np

from c_hide_nn_mfiga import (
    build_stage4_two_layer_basis_1d,
    diagnose_c_hide_nn_mfiga_shape_1d,
    eval_two_layer_mfiga_shape_1d,
)
from mfiga_patch import eval_nodal_mfiga_patch_shape_1d


class TwoLayerShapeStage4Tests(unittest.TestCase):
    def setUp(self):
        self.mesh, self.patches = build_stage4_two_layer_basis_1d(
            length=1.0, element_count=8, degree=2, patch_size=5
        )

    def test_two_layer_value_matches_explicit_outer_sum(self):
        x = 0.43
        result = eval_two_layer_mfiga_shape_1d(x, self.mesh, self.patches)
        expected = np.zeros(self.mesh.node_count)
        expected_gradient = np.zeros(self.mesh.node_count)
        for local_a, global_a in enumerate(result.element_nodes):
            local = eval_nodal_mfiga_patch_shape_1d(x, self.patches[global_a])
            ids = local.global_node_ids
            expected[ids] += result.fem_shape[local_a] * local.phi
            expected_gradient[ids] += (
                result.fem_gradient[local_a] * local.phi
                + result.fem_shape[local_a] * local.dphi_dx
            )
        np.testing.assert_allclose(result.shape, expected, rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(
            result.gradient, expected_gradient, rtol=0.0, atol=1e-12
        )

    def test_final_basis_diagnostics(self):
        diagnostics = diagnose_c_hide_nn_mfiga_shape_1d(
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

    def test_final_basis_is_nodal_at_original_mesh_nodes(self):
        for j, x_j in enumerate(self.mesh.nodes):
            result = eval_two_layer_mfiga_shape_1d(x_j, self.mesh, self.patches)
            expected = np.zeros(self.mesh.node_count)
            expected[j] = 1.0
            np.testing.assert_allclose(result.shape, expected, rtol=0.0, atol=1e-9)

    def test_support_is_union_of_the_two_outer_patches(self):
        result = eval_two_layer_mfiga_shape_1d(0.43, self.mesh, self.patches)
        allowed = np.union1d(
            self.patches[result.element_nodes[0]].global_node_ids,
            self.patches[result.element_nodes[1]].global_node_ids,
        )
        outside = np.setdiff1d(np.arange(self.mesh.node_count), allowed)
        np.testing.assert_allclose(result.shape[outside], 0.0, atol=0.0)
        np.testing.assert_allclose(result.gradient[outside], 0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
