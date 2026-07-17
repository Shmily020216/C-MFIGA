import unittest

import numpy as np

from Main import run_comparison


class MethodComparisonTests(unittest.TestCase):
    def test_both_enhanced_methods_run_on_the_same_problem(self):
        results = run_comparison(
            element_count=8,
            s_patch=3,
            degree=2,
            alpha_dil=2.0,
            run_fem=False,
            run_hidenn=False,
            run_c_hidenn=True,
            run_c_mfiga=True,
            plot=False,
        )
        self.assertEqual(set(results), {"C-HiDeNN", "C-MFIGA"})
        self.assertLess(float(results["C-HiDeNN"]["H1"]), 5e-11)
        self.assertLess(float(results["C-MFIGA"]["H1"]), 5e-11)
        np.testing.assert_allclose(
            results["C-HiDeNN"]["solution"],
            results["C-MFIGA"]["solution"],
            atol=2e-11,
        )


if __name__ == "__main__":
    unittest.main()
