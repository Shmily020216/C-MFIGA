import unittest

import numpy as np

from c_hide_nn_mfiga import (
    diagnose_c_hide_nn_mfiga_shape_1d,
    eval_c_hide_nn_mfiga_shape_1d,
)
from mfiga_patch import build_mfiga_patches_1d, eval_mfiga_patch_shape_1d


class CRegistryStage3Tests(unittest.TestCase):
    def _assert_diagnostics(self, nodes):
        patches = build_mfiga_patches_1d(nodes, degree=2, patch_size=5)
        diagnostics = diagnose_c_hide_nn_mfiga_shape_1d(nodes, patches)
        self.assertLess(diagnostics["max_pou_error"], 1e-9)
        self.assertLess(diagnostics["max_grad_pou_error"], 1e-8)
        self.assertLess(diagnostics["max_linear_reproduction_error"], 1e-9)
        self.assertLess(
            diagnostics["max_linear_gradient_reproduction_error"], 1e-8
        )

    def test_uniform_mesh_final_shape_diagnostics(self):
        self._assert_diagnostics(np.linspace(0.0, 1.0, 9))

    def test_nonuniform_mesh_final_shape_diagnostics(self):
        self._assert_diagnostics(
            np.array([0.0, 0.04, 0.16, 0.38, 0.57, 0.82, 1.0])
        )

    def test_local_nodal_correction_has_kronecker_property(self):
        nodes = np.linspace(0.0, 1.0, 9)
        patch = build_mfiga_patches_1d(nodes, degree=2, patch_size=5)[4]
        for local_j, x_j in enumerate(patch.physical_coordinates):
            shape = eval_mfiga_patch_shape_1d(
                x_j, patch, mode="nodal_corrected"
            )
            expected = np.zeros(patch.node_count)
            expected[local_j] = 1.0
            np.testing.assert_allclose(shape.phi, expected, atol=1e-9, rtol=0.0)

    def test_final_shape_is_nodal_at_global_mesh_nodes(self):
        nodes = np.linspace(0.0, 1.0, 9)
        patches = build_mfiga_patches_1d(nodes, degree=2, patch_size=5)
        for j, x_j in enumerate(nodes):
            result = eval_c_hide_nn_mfiga_shape_1d(x_j, nodes, patches)
            expected = np.zeros(nodes.size)
            expected[j] = 1.0
            np.testing.assert_allclose(result.shape, expected, atol=1e-9, rtol=0.0)

    def test_gradient_uses_complete_product_rule(self):
        nodes = np.linspace(0.0, 1.0, 9)
        patches = build_mfiga_patches_1d(nodes, degree=2, patch_size=5)
        x = 0.43
        h = 1e-7
        center = eval_c_hide_nn_mfiga_shape_1d(x, nodes, patches)
        plus = eval_c_hide_nn_mfiga_shape_1d(x + h, nodes, patches)
        minus = eval_c_hide_nn_mfiga_shape_1d(x - h, nodes, patches)
        finite_difference = (plus.shape - minus.shape) / (2.0 * h)
        np.testing.assert_allclose(
            center.gradient, finite_difference, atol=2e-7, rtol=2e-7
        )

    def test_only_union_of_two_outer_patches_can_be_nonzero(self):
        nodes = np.linspace(0.0, 1.0, 9)
        patches = build_mfiga_patches_1d(nodes, degree=2, patch_size=5)
        result = eval_c_hide_nn_mfiga_shape_1d(0.43, nodes, patches)
        allowed = np.union1d(
            patches[result.element_nodes[0]].global_node_ids,
            patches[result.element_nodes[1]].global_node_ids,
        )
        outside = np.setdiff1d(np.arange(nodes.size), allowed)
        np.testing.assert_allclose(result.shape[outside], 0.0, atol=0.0)
        np.testing.assert_allclose(result.gradient[outside], 0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
