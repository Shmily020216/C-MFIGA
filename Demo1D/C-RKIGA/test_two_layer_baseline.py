import unittest

import numpy as np

from two_layer_baseline import (
    BASELINE_DEGREE,
    BASELINE_ELEMENT_COUNT,
    BASELINE_PATCH_SIZE,
    BASELINE_PROBLEM,
    BASELINE_QUAD_ORDER,
    REFERENCE_COEFFICIENTS,
    REFERENCE_LOAD,
    REFERENCE_NODES,
    run_two_layer_baseline,
    verify_two_layer_baseline,
)


class TwoLayerBaselineTests(unittest.TestCase):
    def test_problem_and_method_parameters_are_frozen(self):
        self.assertEqual(BASELINE_PROBLEM.Length, 1.0)
        self.assertEqual(BASELINE_PROBLEM.Modulus, 1.0)
        self.assertEqual(BASELINE_PROBLEM.Area, 1.0)
        self.assertEqual(BASELINE_PROBLEM.Body_force, 1.0)
        self.assertEqual(BASELINE_PROBLEM.Left_displacement, 0.0)
        self.assertEqual(BASELINE_PROBLEM.Right_traction, 0.0)
        self.assertEqual(BASELINE_ELEMENT_COUNT, 8)
        self.assertEqual(BASELINE_DEGREE, 2)
        self.assertEqual(BASELINE_PATCH_SIZE, 5)
        self.assertEqual(BASELINE_QUAD_ORDER, 8)

    def test_frozen_two_layer_arrays(self):
        result = run_two_layer_baseline()
        np.testing.assert_array_equal(result.nodes, REFERENCE_NODES)
        np.testing.assert_allclose(
            result.coefficients,
            REFERENCE_COEFFICIENTS,
            rtol=1e-11,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            result.load,
            REFERENCE_LOAD,
            rtol=1e-11,
            atol=1e-12,
        )

    def test_frozen_two_layer_invariants(self):
        result = verify_two_layer_baseline()
        self.assertLess(result.relative_l2, 1e-10)
        self.assertLess(result.relative_h1, 1e-10)
        self.assertLess(result.sampling_identity_error, 1e-10)
        self.assertAlmostEqual(result.sampling_condition_number, 1.0, places=9)
        self.assertLess(result.stiffness_symmetry_error, 1e-12)
        self.assertLess(result.rigid_mode_residual, 1e-11)
        self.assertAlmostEqual(result.left_value, 0.0, places=11)
        self.assertAlmostEqual(result.right_value, 0.5, places=11)
        self.assertAlmostEqual(result.total_discrete_load, 1.0, places=11)


if __name__ == "__main__":
    unittest.main()
