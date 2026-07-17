import unittest

import numpy as np

from mfiga_patch import (
    MFIGAPatchTopology1D,
    build_mfiga_patch_topology_1d,
    build_mfiga_patches_1d,
    build_stage1_mfiga_data_1d,
    build_uniform_outer_fem_mesh_1d,
)
from open_knot_vector import num_basis


class MFIGAPatchStage1Tests(unittest.TestCase):
    def setUp(self):
        self.nodes = np.linspace(0.0, 1.0, 9)
        self.patches = build_mfiga_patches_1d(
            self.nodes, degree=2, patch_size=5
        )

    def test_one_patch_is_built_for_every_node(self):
        self.assertEqual(len(self.patches), len(self.nodes))
        for center, patch in enumerate(self.patches):
            self.assertEqual(patch.center_node, center)
            self.assertEqual(patch.node_count, 5)
            self.assertEqual(
                patch.global_node_ids[patch.center_local_index], center
            )

    def test_uniform_outer_linear_fem_mesh(self):
        mesh = build_uniform_outer_fem_mesh_1d(length=1.0, element_count=8)
        np.testing.assert_allclose(mesh.nodes, np.linspace(0.0, 1.0, 9))
        np.testing.assert_array_equal(
            mesh.connectivity,
            np.column_stack((np.arange(8), np.arange(1, 9))),
        )
        np.testing.assert_allclose(mesh.element_lengths, 0.125)
        self.assertEqual(mesh.node_count, 9)
        self.assertEqual(mesh.element_count, 8)

    def test_stage1_builder_returns_pure_topology_records(self):
        mesh, patches = build_stage1_mfiga_data_1d(
            length=1.0, element_count=8, degree=2, patch_size=5
        )
        self.assertEqual(len(patches), mesh.node_count)
        self.assertTrue(all(isinstance(p, MFIGAPatchTopology1D) for p in patches))
        self.assertFalse(hasattr(patches[0], "nodal_interpolation_matrix"))
        self.assertFalse(hasattr(patches[0], "nodal_correction"))
        np.testing.assert_array_equal(patches[0].global_node_ids, [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(patches[4].global_node_ids, [2, 3, 4, 5, 6])
        np.testing.assert_array_equal(patches[-1].global_node_ids, [4, 5, 6, 7, 8])

    def test_pure_stage1_and_later_stage_topology_match(self):
        pure = build_mfiga_patch_topology_1d(self.nodes, degree=2, patch_size=5)
        for stage1_patch, later_patch in zip(pure, self.patches):
            self.assertEqual(stage1_patch.center_node, later_patch.center_node)
            np.testing.assert_array_equal(
                stage1_patch.global_node_ids, later_patch.global_node_ids
            )
            np.testing.assert_allclose(
                stage1_patch.local_coordinates, later_patch.local_coordinates
            )
            np.testing.assert_array_equal(stage1_patch.knots, later_patch.knots)

    def test_boundary_patches_are_fixed_size_and_one_sided(self):
        np.testing.assert_array_equal(
            self.patches[0].global_node_ids, [0, 1, 2, 3, 4]
        )
        np.testing.assert_array_equal(
            self.patches[1].global_node_ids, [0, 1, 2, 3, 4]
        )
        np.testing.assert_array_equal(
            self.patches[-2].global_node_ids, [4, 5, 6, 7, 8]
        )
        np.testing.assert_array_equal(
            self.patches[-1].global_node_ids, [4, 5, 6, 7, 8]
        )

    def test_interior_patch_is_centered_by_node_index(self):
        patch = self.patches[4]
        np.testing.assert_array_equal(patch.global_node_ids, [2, 3, 4, 5, 6])
        self.assertEqual(patch.center_local_index, 2)

    def test_local_coordinate_mapping_round_trip(self):
        for patch in self.patches:
            self.assertAlmostEqual(patch.local_coordinates[0], 0.0)
            self.assertAlmostEqual(patch.local_coordinates[-1], 1.0)
            np.testing.assert_allclose(
                patch.local_to_physical(patch.local_coordinates),
                patch.physical_coordinates,
                rtol=0.0,
                atol=1e-14,
            )

    def test_local_knot_and_reproduction_dimensions(self):
        for patch in self.patches:
            self.assertEqual(num_basis(patch.knots, patch.degree), 5)
            self.assertEqual(patch.reproduction_matrix.shape, (3, 5))

    def test_nonuniform_mesh_keeps_topology_and_uses_physical_mapping(self):
        nodes = np.array([0.0, 0.05, 0.17, 0.39, 0.55, 0.81, 1.0])
        patch = build_mfiga_patches_1d(nodes, degree=2, patch_size=5)[3]

        np.testing.assert_array_equal(patch.global_node_ids, [1, 2, 3, 4, 5])
        expected = (nodes[[1, 2, 3, 4, 5]] - nodes[1]) / (nodes[5] - nodes[1])
        np.testing.assert_allclose(patch.local_coordinates, expected)
        self.assertFalse(np.allclose(np.diff(patch.local_coordinates), 0.25))

    def test_invalid_patch_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            build_uniform_outer_fem_mesh_1d(length=0.0, element_count=8)
        with self.assertRaises(ValueError):
            build_uniform_outer_fem_mesh_1d(length=1.0, element_count=0)
        with self.assertRaises(ValueError):
            build_mfiga_patches_1d([0.0, 0.5, 0.4, 1.0], patch_size=3)
        with self.assertRaises(ValueError):
            build_mfiga_patches_1d([0.0, 0.5, 1.0], degree=2, patch_size=2)
        with self.assertRaises(ValueError):
            build_mfiga_patches_1d([0.0, 0.5, 1.0], degree=2, patch_size=5)


if __name__ == "__main__":
    unittest.main()
