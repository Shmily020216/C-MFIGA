import unittest

import numpy as np

from TwoLayerBar1D import (
    reconstruct_two_layer_bar_1d,
    solve_two_layer_bar_1d,
)


class TwoLayerBarEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = solve_two_layer_bar_1d(
            element_count=8,
            degree=2,
            patch_size=5,
            quadrature_order=8,
        )

    def test_entry_reproduces_frozen_bar_accuracy(self):
        self.assertEqual(self.result.nodes.size, 9)
        self.assertLess(self.result.relative_l2_error, 5e-13)
        self.assertLess(self.result.relative_h1_error, 5e-13)
        self.assertLess(
            self.result.solution.boundary_diagnostics.max_identity_error,
            1e-10,
        )

    def test_solution_reconstruction(self):
        data = reconstruct_two_layer_bar_1d(self.result, sample_count=41)
        self.assertEqual(data["basis"].shape, (41, 9))
        np.testing.assert_allclose(
            data["basis"].sum(axis=1), 1.0, rtol=0.0, atol=1e-10
        )
        np.testing.assert_allclose(
            data["displacement"],
            data["exact_displacement"],
            rtol=0.0,
            atol=1e-11,
        )


if __name__ == "__main__":
    unittest.main()
