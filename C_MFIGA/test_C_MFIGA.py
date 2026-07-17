import unittest

import jax.numpy as jnp
import numpy as np
from scipy.sparse.linalg import spsolve

from Functions import C_MFIGA as mfiga
from Functions.Mesh_generator import uniform_mesh


class CMFIGATests(unittest.TestCase):
    def test_local_patch_is_nodal_and_reproduces_quadratic(self):
        coordinates = np.linspace(0.0, 0.75, 7)
        degree = 2
        patch = mfiga.build_mfiga_patch(
            coordinates, degree, basis_mode="nodal_corrected"
        )
        sampling = []
        for x in coordinates:
            values, _ = mfiga.evaluate_mfiga_patch(x, patch, degree)
            sampling.append(values)
        np.testing.assert_allclose(sampling, np.eye(7), atol=2e-12)
        for x in np.linspace(0.0, 0.75, 31):
            values, gradients = mfiga.evaluate_mfiga_patch(x, patch, degree)
            np.testing.assert_allclose(values @ coordinates ** 2, x ** 2, atol=2e-12)
            np.testing.assert_allclose(
                gradients @ coordinates ** 2, 2.0 * x, atol=2e-11
            )

    def test_raw_patch_is_partition_unity_but_not_nodal(self):
        coordinates = np.linspace(0.0, 0.75, 7)
        degree = 2
        patch = mfiga.build_mfiga_patch(
            coordinates, degree, basis_mode="raw_bspline"
        )
        sampling = np.vstack([
            mfiga.evaluate_mfiga_patch(x, patch, degree)[0]
            for x in coordinates
        ])
        self.assertGreater(np.max(np.abs(sampling - np.eye(7))), 1e-2)
        for x in np.linspace(0.0, 0.75, 31):
            values, gradients = mfiga.evaluate_mfiga_patch(x, patch, degree)
            np.testing.assert_allclose(np.sum(values), 1.0, atol=2e-12)
            np.testing.assert_allclose(np.sum(gradients), 0.0, atol=2e-11)

        x = 0.31
        epsilon = 1e-7
        plus = mfiga.evaluate_mfiga_patch(x + epsilon, patch, degree)[0]
        minus = mfiga.evaluate_mfiga_patch(x - epsilon, patch, degree)[0]
        _, analytical = mfiga.evaluate_mfiga_patch(x, patch, degree)
        np.testing.assert_allclose(
            analytical, (plus - minus) / (2.0 * epsilon), atol=2e-7
        )

    def test_raw_global_sampling_keeps_endpoint_delta_only(self):
        xy, elements, _, nnode, _ = uniform_mesh(
            1.0, 8, 1, 2, "D1LN2N", False
        )
        indices, indptr = mfiga.get_adj_mat(elements, nnode, s_patch=3)
        diagnostics = mfiga.diagnose_c_mfiga_sampling(
            xy, elements, indices, indptr, degree=2,
            basis_mode="raw_bspline"
        )
        self.assertGreater(diagnostics["max_identity_error"], 1e-2)
        self.assertLess(diagnostics["left_delta_error"], 1e-12)
        self.assertLess(diagnostics["right_delta_error"], 1e-12)

    def test_split_weak_form_reproduces_uniform_bar_solution(self):
        length, element_count = 1.0, 8
        xy, elements, nelem, nnode, _ = uniform_mesh(
            length, element_count, 1, 2, "D1LN2N", False
        )
        indices, indptr = mfiga.get_adj_mat(elements, nnode, s_patch=3)
        edex_max, ndex_max = mfiga.get_dex_max(
            indices, indptr, 3, elements, nelem, 2, 1
        )
        mfiga.dim = 1
        mfiga.vv_b_fun = lambda points, domain_length: jnp.ones(
            points.shape[:-1], dtype=jnp.float64
        )
        stiffness, load = mfiga.get_A_b_C_MFIGA(
            jnp.asarray(xy), xy, jnp.asarray(elements), elements,
            np.ones(nelem), np.ones(nelem), 8, 1, "D1LN2N", 2,
            indices, indptr, 3, edex_max, ndex_max, 3, length
        )
        constrained = stiffness.tolil(copy=True)
        constrained[:, 0] = 0.0
        constrained[0, :] = 0.0
        constrained[0, 0] = 1.0
        constrained_load = np.asarray(load).copy()
        constrained_load[0] = 0.0
        solution = spsolve(constrained.tocsc(), constrained_load)
        exact = 0.5 * (2.0 * length * xy[:, 0] - xy[:, 0] ** 2)
        np.testing.assert_allclose(solution, exact, atol=2e-11)


if __name__ == "__main__":
    unittest.main()
