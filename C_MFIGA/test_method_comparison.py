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
            c_mfiga_basis_mode="raw_bspline",
        )
        self.assertEqual(set(results), {"C-HiDeNN", "C-MFIGA"})
        self.assertEqual(results["C-MFIGA"]["basis_mode"], "raw_bspline")
        self.assertLess(float(results["C-HiDeNN"]["H1"]), 5e-2)
        self.assertLess(float(results["C-MFIGA"]["H1"]), 5e-2)
        self.assertTrue(np.all(np.isfinite(results["C-MFIGA"]["solution"])))
        self.assertTrue(
            np.all(np.isfinite(results["C-MFIGA"]["field"]["displacement"]))
        )


if __name__ == "__main__":
    unittest.main()
