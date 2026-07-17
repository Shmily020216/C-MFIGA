import unittest

import jax.numpy as jnp
import numpy as np
from scipy.sparse.linalg import spsolve

from Functions import C_MFIGA as mfiga
from Functions.Mesh_generator import uniform_mesh
from Functions.second_layer_state import (
    initialize_second_layer,
    refine_second_layer,
)
from Functions.C_MFIGA_refinement import (
    evaluate_global_second_layer_basis,
    second_layer_partition_errors,
    find_second_layer_dof,
    apply_dirichlet_constraints,
    get_second_layer_relative_errors,
    estimate_second_layer_element_errors,
    select_second_layer_refinement_point,
    adaptive_refine_second_layer,
    get_A_b_C_MFIGA_second_layer,
)


class CMFIGATests(unittest.TestCase):
    def _unrefined_state_problem(self):
        length, element_count, degree, s_patch = 1.0, 8, 2, 3
        xy, elements, nelem, nnode, _ = uniform_mesh(
            length, element_count, 1, 2, "D1LN2N", False
        )
        indices, indptr = mfiga.get_adj_mat(elements, nnode, s_patch)
        state = initialize_second_layer(
            xy, elements, indices, indptr, degree
        )
        return (
            length, degree, xy, elements, nelem, nnode,
            indices, indptr, state,
        )

    def test_unrefined_second_layer_state_matches_existing_patches(self):
        (
            _, degree, xy, elements, nelem, nnode,
            indices, indptr, state,
        ) = self._unrefined_state_problem()

        self.assertEqual(state.degree, degree)
        self.assertEqual(state.dof_count, nnode)
        self.assertEqual(len(state.patch_data), nnode)
        self.assertEqual(len(state.element_dof_ids), nelem)
        self.assertEqual(state.refinement_points.size, 0)
        np.testing.assert_allclose(state.nodes, xy[:, 0])
        self.assertFalse(np.shares_memory(state.nodes, xy))

        for outer_id in range(nnode):
            expected_ids = np.sort(
                indices[indptr[outer_id]:indptr[outer_id + 1]]
            )
            np.testing.assert_array_equal(
                state.patch_dof_ids[outer_id], expected_ids
            )

            expected_patch = mfiga.build_mfiga_patch(
                xy[expected_ids, 0], degree
            )
            actual_patch = state.patch_data[outer_id]
            self.assertAlmostEqual(actual_patch[1], expected_patch[1])
            for actual, expected in zip(
                (actual_patch[0], *actual_patch[2:]),
                (expected_patch[0], *expected_patch[2:]),
            ):
                np.testing.assert_allclose(actual, expected, atol=0.0)

        for element_id, outer_ids in enumerate(elements):
            expected_active = np.unique(np.concatenate([
                state.patch_dof_ids[int(outer_id)] for outer_id in outer_ids
            ]))
            np.testing.assert_array_equal(
                state.element_dof_ids[element_id], expected_active
            )
            self.assertEqual(
                state.element_breaks[element_id][0], xy[outer_ids[0], 0]
            )
            self.assertEqual(
                state.element_breaks[element_id][-1], xy[outer_ids[1], 0]
            )

    def test_unrefined_second_layer_values_and_gradients_match_legacy(self):
        (
            _, degree, xy, elements, nelem, _,
            indices, indptr, state,
        ) = self._unrefined_state_problem()
        legacy_cache = {}

        for element in range(nelem):
            x_left, x_right = xy[elements[element], 0]
            for fraction in np.linspace(0.05, 0.95, 10):
                x = x_left + fraction * (x_right - x_left)
                old_values, old_gradients, old_active = (
                    mfiga.evaluate_global_c_mfiga_basis(
                        x, element, elements, xy, indices, indptr,
                        degree, legacy_cache
                    )
                )
                new_values, new_gradients, new_active = (
                    evaluate_global_second_layer_basis(
                        x, element, xy, elements, state
                    )
                )
                np.testing.assert_array_equal(new_active, old_active)
                np.testing.assert_allclose(
                    new_values, old_values, rtol=0.0, atol=2e-15
                )
                np.testing.assert_allclose(
                    new_gradients, old_gradients, rtol=0.0, atol=2e-14
                )

    def test_unrefined_second_layer_stiffness_and_load_match_legacy(self):
        (
            length, degree, xy, elements, nelem, _,
            indices, indptr, state,
        ) = self._unrefined_state_problem()
        moduli = np.linspace(1.0, 2.0, nelem)
        areas = np.linspace(0.8, 1.2, nelem)
        body_force = lambda points, domain_length: (
            1.0 + points[..., 0] / domain_length
        )
        mfiga.dim = 1
        mfiga.vv_b_fun = body_force

        old_stiffness, old_load = mfiga.get_A_b_C_MFIGA(
            jnp.asarray(xy), xy, jnp.asarray(elements), elements,
            moduli, areas, 8, 1, "D1LN2N", 2,
            indices, indptr, 3, 8, 7, degree + 1, length
        )
        new_stiffness, new_load = get_A_b_C_MFIGA_second_layer(
            xy, elements, moduli, areas, 8, state, length,
            body_force=body_force,
        )

        np.testing.assert_allclose(
            new_stiffness.toarray(), old_stiffness.toarray(),
            rtol=0.0, atol=2e-13,
        )
        np.testing.assert_allclose(
            new_load, old_load, rtol=0.0, atol=2e-15
        )

    def test_insert_second_layer_node_rebuilds_all_patches(self):
        (
            _, degree, xy, elements, _, nnode,
            _, _, initial,
        ) = self._unrefined_state_problem()
        outer_xy_reference = xy.copy()
        outer_elements_reference = elements.copy()
        inserted_x = 0.5625

        refined = refine_second_layer(
            initial, inserted_x, xy, elements, rebuild_all=True
        )

        self.assertEqual(initial.dof_count, nnode)
        self.assertEqual(refined.dof_count, nnode + 1)
        self.assertEqual(initial.refinement_points.size, 0)
        np.testing.assert_allclose(refined.refinement_points, [inserted_x])
        np.testing.assert_allclose(
            refined.nodes,
            np.sort(np.append(initial.nodes, inserted_x)),
        )
        np.testing.assert_allclose(xy, outer_xy_reference, rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(elements, outer_elements_reference)

        inserted_id = int(np.flatnonzero(
            np.isclose(refined.nodes, inserted_x, rtol=0.0, atol=1e-12)
        )[0])
        for outer_id, domain in enumerate(refined.patch_domains):
            patch_ids = refined.patch_dof_ids[outer_id]
            expected_ids = np.flatnonzero(
                (refined.nodes >= domain[0] - 1e-12)
                & (refined.nodes <= domain[1] + 1e-12)
            )
            np.testing.assert_array_equal(patch_ids, expected_ids)
            self.assertEqual(
                inserted_id in patch_ids,
                domain[0] <= inserted_x <= domain[1],
            )

            expected_patch = mfiga.build_mfiga_patch(
                refined.nodes[patch_ids], degree
            )
            actual_patch = refined.patch_data[outer_id]
            self.assertIsNot(actual_patch, initial.patch_data[outer_id])
            self.assertAlmostEqual(actual_patch[1], expected_patch[1])
            for actual, expected in zip(
                (actual_patch[0], *actual_patch[2:]),
                (expected_patch[0], *expected_patch[2:]),
            ):
                np.testing.assert_allclose(actual, expected, atol=0.0)

        for element_id, outer_ids in enumerate(elements):
            expected_active = np.unique(np.concatenate([
                refined.patch_dof_ids[int(outer_id)] for outer_id in outer_ids
            ]))
            np.testing.assert_array_equal(
                refined.element_dof_ids[element_id], expected_active
            )

        values, gradients, active = evaluate_global_second_layer_basis(
            inserted_x, 4, xy, elements, refined
        )
        self.assertEqual(values.shape, (nnode + 1,))
        self.assertEqual(gradients.shape, (nnode + 1,))
        self.assertIn(inserted_id, active)

        with self.assertRaisesRegex(ValueError, "already exists"):
            refine_second_layer(refined, inserted_x, xy, elements)

    def test_optimized_refinement_reuses_unaffected_patches(self):
        (
            _, _, xy, elements, nelem, _,
            _, _, initial,
        ) = self._unrefined_state_problem()
        inserted_x = 0.5625
        optimized = refine_second_layer(
            initial, inserted_x, xy, elements
        )
        full_rebuild = refine_second_layer(
            initial, inserted_x, xy, elements, rebuild_all=True
        )
        affected = {
            outer_id
            for outer_id, (x_left, x_right) in enumerate(initial.patch_domains)
            if x_left <= inserted_x <= x_right
        }

        self.assertGreater(len(affected), 0)
        self.assertLess(len(affected), len(initial.patch_data))
        for outer_id in range(len(initial.patch_data)):
            if outer_id in affected:
                self.assertIsNot(
                    optimized.patch_data[outer_id],
                    initial.patch_data[outer_id],
                )
            else:
                self.assertIs(
                    optimized.patch_data[outer_id],
                    initial.patch_data[outer_id],
                )
            np.testing.assert_array_equal(
                optimized.patch_dof_ids[outer_id],
                full_rebuild.patch_dof_ids[outer_id],
            )

        for element_id, outer_ids in enumerate(elements):
            if affected.isdisjoint(int(i) for i in outer_ids):
                self.assertIs(
                    optimized.element_breaks[element_id],
                    initial.element_breaks[element_id],
                )
            for fraction in (0.2, 0.5, 0.8):
                x_left, x_right = xy[outer_ids, 0]
                x = x_left + fraction * (x_right - x_left)
                optimized_values, optimized_gradients, optimized_active = (
                    evaluate_global_second_layer_basis(
                        x, element_id, xy, elements, optimized
                    )
                )
                full_values, full_gradients, full_active = (
                    evaluate_global_second_layer_basis(
                        x, element_id, xy, elements, full_rebuild
                    )
                )
                np.testing.assert_array_equal(
                    optimized_active, full_active
                )
                np.testing.assert_allclose(
                    optimized_values, full_values, rtol=0.0, atol=0.0
                )
                np.testing.assert_allclose(
                    optimized_gradients, full_gradients, rtol=0.0, atol=0.0
                )

        body_force = lambda points, domain_length: (
            1.0 + points[..., 0] / domain_length
        )
        optimized_stiffness, optimized_load = (
            get_A_b_C_MFIGA_second_layer(
                xy,
                elements,
                np.ones(nelem),
                np.ones(nelem),
                8,
                optimized,
                1.0,
                body_force=body_force,
            )
        )
        full_stiffness, full_load = get_A_b_C_MFIGA_second_layer(
            xy,
            elements,
            np.ones(nelem),
            np.ones(nelem),
            8,
            full_rebuild,
            1.0,
            body_force=body_force,
        )
        np.testing.assert_allclose(
            optimized_stiffness.toarray(),
            full_stiffness.toarray(),
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            optimized_load, full_load, rtol=0.0, atol=0.0
        )

    def test_refined_second_layer_invariants(self):
        (
            _, _, xy, elements, nelem, nnode,
            _, _, initial,
        ) = self._unrefined_state_problem()
        outer_xy_reference = xy.copy()
        outer_elements_reference = elements.copy()
        inserted_x = 0.5625

        refined = refine_second_layer(
            initial, inserted_x, xy, elements
        )
        errors = second_layer_partition_errors(
            xy,
            elements,
            refined,
            points_per_element=24,
            extra_points=(inserted_x,),
        )

        np.testing.assert_allclose(
            xy, outer_xy_reference, rtol=0.0, atol=0.0
        )
        np.testing.assert_array_equal(elements, outer_elements_reference)
        self.assertEqual(len(elements), nelem)
        self.assertEqual(refined.dof_count, initial.dof_count + 1)
        self.assertEqual(refined.dof_count, nnode + 1)
        self.assertEqual(errors["sample_count"], nelem * 24 + 1)
        self.assertLess(errors["partition_error"], 1.0e-12)
        self.assertLess(errors["gradient_sum_error"], 1.0e-11)

    def test_refined_sparse_assembly_and_dirichlet_boundary(self):
        (
            length, _, xy, elements, nelem, nnode,
            _, _, initial,
        ) = self._unrefined_state_problem()
        refined = refine_second_layer(
            initial, 0.5625, xy, elements
        )
        body_force = lambda points, domain_length: jnp.ones(
            points.shape[:-1], dtype=jnp.float64
        )
        stiffness, load = get_A_b_C_MFIGA_second_layer(
            xy,
            elements,
            np.ones(nelem),
            np.ones(nelem),
            8,
            refined,
            length,
            body_force=body_force,
        )

        self.assertEqual(refined.dof_count, nnode + 1)
        self.assertEqual(stiffness.shape, (nnode + 1, nnode + 1))
        self.assertEqual(np.asarray(load).shape, (nnode + 1,))
        unconstrained_matrix = stiffness.toarray().copy()
        unconstrained_load = np.asarray(load).copy()

        left_dof = find_second_layer_dof(refined, xy[0, 0])
        left_values, _, _ = evaluate_global_second_layer_basis(
            xy[0, 0], 0, xy, elements, refined
        )
        self.assertAlmostEqual(left_values[left_dof], 1.0, places=14)
        np.testing.assert_allclose(
            np.delete(left_values, left_dof), 0.0, rtol=0.0, atol=2e-14
        )

        constrained, constrained_load = apply_dirichlet_constraints(
            stiffness, load, [left_dof], [0.0]
        )
        np.testing.assert_allclose(
            stiffness.toarray(), unconstrained_matrix, rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(
            load, unconstrained_load, rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(
            constrained.toarray(), constrained.toarray().T,
            rtol=0.0, atol=2e-13,
        )
        self.assertEqual(constrained[left_dof, left_dof], 1.0)
        self.assertEqual(constrained_load[left_dof], 0.0)

        solution = spsolve(constrained, constrained_load)
        self.assertTrue(np.all(np.isfinite(solution)))
        self.assertAlmostEqual(solution[left_dof], 0.0, places=14)
        np.testing.assert_allclose(
            constrained @ solution,
            constrained_load,
            rtol=0.0,
            atol=2e-12,
        )

    def test_refined_linear_bar_patch_test(self):
        (
            length, _, xy, elements, nelem, _,
            _, _, initial,
        ) = self._unrefined_state_problem()
        refined = refine_second_layer(
            initial, 0.5625, xy, elements
        )
        zero_force = lambda points, domain_length: jnp.zeros(
            points.shape[:-1], dtype=jnp.float64
        )
        stiffness, load = get_A_b_C_MFIGA_second_layer(
            xy, elements, np.ones(nelem), np.ones(nelem), 8,
            refined, length, body_force=zero_force,
        )
        left_dof = find_second_layer_dof(refined, 0.0)
        right_dof = find_second_layer_dof(refined, length)
        constrained, constrained_load = apply_dirichlet_constraints(
            stiffness, load, [left_dof, right_dof], [0.0, length]
        )
        solution = spsolve(constrained, constrained_load)

        np.testing.assert_allclose(
            solution, refined.nodes, rtol=0.0, atol=3e-13
        )
        indicators = estimate_second_layer_element_errors(
            solution,
            xy,
            elements,
            refined,
            np.ones(nelem),
            np.ones(nelem),
            length,
            zero_force,
            gauss_num=8,
        )
        self.assertLess(float(np.max(indicators)), 2e-10)
        for element, outer_ids in enumerate(elements):
            x_left, x_right = xy[outer_ids, 0]
            for fraction in np.linspace(0.05, 0.95, 10):
                x = x_left + fraction * (x_right - x_left)
                values, gradients, active = (
                    evaluate_global_second_layer_basis(
                        x, element, xy, elements, refined
                    )
                )
                self.assertAlmostEqual(
                    values[active] @ solution[active], x, places=12
                )
                self.assertAlmostEqual(
                    gradients[active] @ solution[active], 1.0, places=11
                )

    def test_sine_problem_unrefined_and_refined_error_comparison(self):
        (
            length, _, xy, elements, nelem, _,
            _, _, initial,
        ) = self._unrefined_state_problem()
        refined = refine_second_layer(
            initial, 0.5625, xy, elements
        )
        wave_number = 0.5 * np.pi / length
        body_force = lambda points, domain_length: (
            wave_number ** 2 * jnp.sin(wave_number * points[..., 0])
        )
        exact_displacement = lambda x, domain_length: np.sin(
            wave_number * x
        )
        exact_gradient = lambda x, domain_length: (
            wave_number * np.cos(wave_number * x)
        )

        errors = {}
        for name, state in (("initial", initial), ("refined", refined)):
            stiffness, load = get_A_b_C_MFIGA_second_layer(
                xy, elements, np.ones(nelem), np.ones(nelem), 8,
                state, length, body_force=body_force,
            )
            left_dof = find_second_layer_dof(state, 0.0)
            constrained, constrained_load = apply_dirichlet_constraints(
                stiffness, load, [left_dof], [0.0]
            )
            solution = spsolve(constrained, constrained_load)
            errors[name] = get_second_layer_relative_errors(
                solution,
                xy,
                elements,
                state,
                length,
                exact_displacement,
                exact_gradient,
                gauss_num=24,
            )

        for l2_error, h1_error in errors.values():
            self.assertTrue(np.isfinite(l2_error))
            self.assertTrue(np.isfinite(h1_error))
            self.assertGreater(l2_error, 0.0)
            self.assertGreater(h1_error, 0.0)
        self.assertLess(errors["refined"][0], errors["initial"][0])
        self.assertLess(errors["refined"][1], errors["initial"][1])

    def test_residual_indicator_automatically_selects_and_refines_sine_problem(self):
        (
            length, _, xy, elements, nelem, _,
            _, _, initial,
        ) = self._unrefined_state_problem()
        wave_number = 0.5 * np.pi / length
        body_force = lambda points, domain_length: (
            wave_number ** 2 * jnp.sin(wave_number * points[..., 0])
        )
        exact_displacement = lambda x, domain_length: np.sin(
            wave_number * x
        )
        exact_gradient = lambda x, domain_length: (
            wave_number * np.cos(wave_number * x)
        )
        moduli = np.ones(nelem)
        areas = np.ones(nelem)

        initial_stiffness, initial_load = get_A_b_C_MFIGA_second_layer(
            xy, elements, moduli, areas, 8, initial, length,
            body_force=body_force,
        )
        initial_left = find_second_layer_dof(initial, 0.0)
        initial_constrained, initial_constrained_load = (
            apply_dirichlet_constraints(
                initial_stiffness, initial_load, [initial_left], [0.0]
            )
        )
        initial_solution = spsolve(
            initial_constrained, initial_constrained_load
        )
        initial_errors = get_second_layer_relative_errors(
            initial_solution,
            xy,
            elements,
            initial,
            length,
            exact_displacement,
            exact_gradient,
            gauss_num=24,
        )

        indicators = estimate_second_layer_element_errors(
            initial_solution,
            xy,
            elements,
            initial,
            moduli,
            areas,
            length,
            body_force,
            gauss_num=8,
            right_traction=0.0,
        )
        direct_selection = select_second_layer_refinement_point(
            indicators, xy, elements, initial
        )
        adaptive, adaptive_indicators, selection = (
            adaptive_refine_second_layer(
                initial,
                initial_solution,
                xy,
                elements,
                moduli,
                areas,
                length,
                body_force,
                gauss_num=8,
                right_traction=0.0,
            )
        )

        np.testing.assert_allclose(
            adaptive_indicators, indicators, rtol=0.0, atol=0.0
        )
        self.assertEqual(selection, direct_selection)
        self.assertEqual(selection["element"], int(np.argmax(indicators)))
        selected_outer_ids = elements[selection["element"]]
        selected_bounds = xy[selected_outer_ids, 0]
        self.assertGreater(selection["point"], selected_bounds[0])
        self.assertLess(selection["point"], selected_bounds[1])
        self.assertFalse(np.any(np.isclose(
            initial.nodes, selection["point"], rtol=0.0, atol=1e-12
        )))
        self.assertEqual(adaptive.dof_count, initial.dof_count + 1)

        adaptive_stiffness, adaptive_load = get_A_b_C_MFIGA_second_layer(
            xy, elements, moduli, areas, 8, adaptive, length,
            body_force=body_force,
        )
        adaptive_left = find_second_layer_dof(adaptive, 0.0)
        adaptive_constrained, adaptive_constrained_load = (
            apply_dirichlet_constraints(
                adaptive_stiffness, adaptive_load, [adaptive_left], [0.0]
            )
        )
        adaptive_solution = spsolve(
            adaptive_constrained, adaptive_constrained_load
        )
        adaptive_errors = get_second_layer_relative_errors(
            adaptive_solution,
            xy,
            elements,
            adaptive,
            length,
            exact_displacement,
            exact_gradient,
            gauss_num=24,
        )
        self.assertLess(adaptive_errors[0], initial_errors[0])
        self.assertLess(adaptive_errors[1], initial_errors[1])

    def test_local_patch_is_nodal_and_reproduces_quadratic(self):
        coordinates = np.linspace(0.0, 0.75, 7)
        degree = 2
        patch = mfiga.build_mfiga_patch(coordinates, degree)
        sampling = []
        for x in coordinates:
            values, _ = mfiga.evaluate_mfiga_patch(x, patch, degree)
            sampling.append(values)
        np.testing.assert_allclose(sampling, np.eye(7), atol=2e-12)
        for x in np.linspace(0.0, 0.75, 31):
            values, gradients = mfiga.evaluate_mfiga_patch(x, patch, degree)
            second_derivatives = (
                mfiga.evaluate_mfiga_patch_second_derivative(
                    x, patch, degree
                )
            )
            np.testing.assert_allclose(values @ coordinates ** 2, x ** 2, atol=2e-12)
            np.testing.assert_allclose(
                gradients @ coordinates ** 2, 2.0 * x, atol=2e-11
            )
            np.testing.assert_allclose(
                second_derivatives @ coordinates ** 2, 2.0, atol=2e-10
            )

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
