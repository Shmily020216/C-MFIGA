import unittest

import numpy as np

from mfiga_patch import (
    build_mfiga_patch_topology_1d,
    build_nodal_mfiga_patches_1d,
    diagnose_nodal_mfiga_patch_1d,
    eval_nodal_mfiga_patch_shape_1d,
)


class MFIGANodalPatchStage3Tests(unittest.TestCase):
    def setUp(self):
        self.nodes = np.linspace(0.0, 1.0, 9)
        raw = build_mfiga_patch_topology_1d(
            self.nodes, degree=2, patch_size=5
        )
        self.patches = build_nodal_mfiga_patches_1d(raw)

    def test_local_sampling_matrix_becomes_identity(self):
        for patch in self.patches:
            diagnostics = diagnose_nodal_mfiga_patch_1d(patch)
            np.testing.assert_allclose(
                diagnostics.sampling_matrix,
                np.eye(patch.node_count),
                rtol=0.0,
                atol=1e-9,
            )
            self.assertLess(diagnostics.max_identity_error, 1e-9)

    def test_corrected_basis_reproduces_physical_linear_field(self):
        for patch in self.patches:
            diagnostics = diagnose_nodal_mfiga_patch_1d(patch)
            self.assertLess(diagnostics.max_pou_error, 1e-9)
            self.assertLess(diagnostics.max_grad_pou_error, 1e-8)
            self.assertLess(diagnostics.max_linear_reproduction_error, 1e-9)
            self.assertLess(
                diagnostics.max_linear_gradient_reproduction_error, 1e-8
            )

    def test_corrected_coefficients_are_patch_node_values(self):
        patch = self.patches[4]
        nodal_values = 0.3 + 1.4 * patch.physical_coordinates
        for x in np.linspace(patch.x_min, patch.x_max, 21):
            shape = eval_nodal_mfiga_patch_shape_1d(x, patch)
            self.assertAlmostEqual(shape.phi @ nodal_values, 0.3 + 1.4*x, places=11)
            self.assertAlmostEqual(shape.dphi_dx @ nodal_values, 1.4, places=10)

    def test_interpolation_matrix_is_finite_and_invertible(self):
        for patch in self.patches:
            self.assertTrue(
                np.isfinite(patch.nodal_interpolation_condition_number)
            )
            np.testing.assert_allclose(
                patch.nodal_interpolation_matrix @ patch.nodal_correction,
                np.eye(patch.node_count),
                rtol=0.0,
                atol=1e-12,
            )

    def test_nonuniform_patch_is_also_nodal_and_linearly_complete(self):
        nodes = np.array([0.0, 0.04, 0.16, 0.38, 0.57, 0.82, 1.0])
        raw = build_mfiga_patch_topology_1d(nodes, degree=2, patch_size=5)
        patch = build_nodal_mfiga_patches_1d(raw)[3]
        diagnostics = diagnose_nodal_mfiga_patch_1d(patch)
        self.assertLess(diagnostics.max_identity_error, 1e-9)
        self.assertLess(diagnostics.max_linear_reproduction_error, 1e-9)
        self.assertLess(
            diagnostics.max_linear_gradient_reproduction_error, 1e-8
        )


if __name__ == "__main__":
    unittest.main()
