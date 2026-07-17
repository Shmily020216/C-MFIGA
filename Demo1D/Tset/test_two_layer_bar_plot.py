import unittest

import numpy as np

from run_two_layer_bar import (
    plot_two_layer_basis_and_solution,
    run_two_layer_bar,
)


class TwoLayerBarPlotTests(unittest.TestCase):
    def test_two_layer_bar_solution_and_plot_data(self):
        result, relative_l2, relative_h1, _ = run_two_layer_bar(
            element_count=8,
            degree=2,
            patch_size=5,
            quad_order=8,
            plot=False,
        )
        self.assertLess(relative_l2, 1e-10)
        self.assertLess(relative_h1, 1e-10)

        plot_data = plot_two_layer_basis_and_solution(
            result, sample_count=101, show=False
        )
        self.assertEqual(plot_data["basis"].shape, (101, 9))
        np.testing.assert_allclose(
            np.sum(plot_data["basis"], axis=1), 1.0, rtol=0.0, atol=1e-10
        )
        self.assertLess(np.max(np.abs(plot_data["pointwise_error"])), 1e-10)


if __name__ == "__main__":
    unittest.main()
