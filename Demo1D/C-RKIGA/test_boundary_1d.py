import unittest

import numpy as np
from scipy.sparse import csr_matrix

from boundary_1d import apply_dirichlet, validate_dirichlet_data


class CommonBoundaryTests(unittest.TestCase):
    def test_symmetric_elimination_with_nonzero_value(self):
        stiffness = csr_matrix(
            [[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]]
        )
        load = np.array([0.0, 0.0, 1.0])
        original_stiffness = stiffness.copy()
        original_load = load.copy()

        constrained, constrained_load = apply_dirichlet(
            stiffness, load, {0: 3.0}
        )

        np.testing.assert_allclose(
            constrained.toarray(),
            [[1.0, 0.0, 0.0], [0.0, 2.0, -1.0], [0.0, -1.0, 2.0]],
        )
        np.testing.assert_allclose(constrained_load, [3.0, 3.0, 1.0])
        np.testing.assert_allclose(stiffness.toarray(), original_stiffness.toarray())
        np.testing.assert_allclose(load, original_load)

    def test_validation_rejects_invalid_or_disallowed_dofs(self):
        with self.assertRaises(IndexError):
            validate_dirichlet_data(3, {3: 0.0})
        with self.assertRaises(ValueError):
            validate_dirichlet_data(3, {1: 0.0}, allowed_dofs={0, 2})
        with self.assertRaises(ValueError):
            validate_dirichlet_data(3, {0: np.nan})


if __name__ == "__main__":
    unittest.main()
