"""C-MFIGA evaluation and assembly through an independent second layer."""

import jax.numpy as jnp
import numpy as np
from scipy.sparse import issparse, lil_matrix

from . import C_MFIGA
from .C_MFIGA import (
    evaluate_mfiga_patch,
    evaluate_mfiga_patch_second_derivative,
)
from .second_layer_state import SecondLayerState1D, refine_second_layer


def _validate_state_for_outer_mesh(outer_coordinates, outer_elements,
                                   second_layer):
    if not isinstance(second_layer, SecondLayerState1D):
        raise TypeError("second_layer must be a SecondLayerState1D")

    coordinates = np.asarray(outer_coordinates, dtype=np.float64)
    if coordinates.ndim == 1:
        coordinates = coordinates[:, None]
    elements = np.asarray(outer_elements, dtype=np.int32)
    if coordinates.ndim != 2 or coordinates.shape[1] != 1:
        raise ValueError("only one-dimensional outer coordinates are supported")
    if elements.ndim != 2 or elements.shape[1] != 2:
        raise ValueError("only two-node outer elements are supported")
    if len(second_layer.patch_data) != len(coordinates):
        raise ValueError("second-layer patch count does not match the outer mesh")
    if len(second_layer.element_dof_ids) != len(elements):
        raise ValueError("second-layer element data does not match the outer mesh")
    if len(second_layer.element_breaks) != len(elements):
        raise ValueError("second-layer integration data does not match the outer mesh")
    return coordinates, elements


def evaluate_global_second_layer_basis(x, element, outer_coordinates,
                                       outer_elements, second_layer):
    """Evaluate the two-layer basis using independent second-layer DOFs."""
    coordinates, elements = _validate_state_for_outer_mesh(
        outer_coordinates, outer_elements, second_layer
    )
    element = int(element)
    if element < 0 or element >= len(elements):
        raise IndexError("outer element index is out of range")

    outer_ids = elements[element]
    x_left, x_right = coordinates[outer_ids, 0]
    element_length = float(x_right - x_left)
    if element_length <= 0.0:
        raise ValueError("outer element must have positive length")

    x = float(x)
    outer_values = np.asarray([
        (x_right - x) / element_length,
        (x - x_left) / element_length,
    ], dtype=np.float64)
    outer_gradients = np.asarray([
        -1.0 / element_length,
        1.0 / element_length,
    ], dtype=np.float64)

    values = np.zeros(second_layer.dof_count, dtype=np.float64)
    gradients = np.zeros(second_layer.dof_count, dtype=np.float64)
    for local_outer, outer_id in enumerate(outer_ids):
        outer_id = int(outer_id)
        patch_ids = second_layer.patch_dof_ids[outer_id]
        phi, grad_phi = evaluate_mfiga_patch(
            x, second_layer.patch_data[outer_id], second_layer.degree
        )
        values[patch_ids] += outer_values[local_outer] * phi
        gradients[patch_ids] += (
            outer_gradients[local_outer] * phi
            + outer_values[local_outer] * grad_phi
        )

    return values, gradients, second_layer.element_dof_ids[element]


def evaluate_global_second_layer_second_derivative(
        x, element, outer_coordinates, outer_elements, second_layer):
    """Evaluate second physical derivatives of the global two-layer basis."""
    coordinates, elements = _validate_state_for_outer_mesh(
        outer_coordinates, outer_elements, second_layer
    )
    element = int(element)
    if element < 0 or element >= len(elements):
        raise IndexError("outer element index is out of range")
    outer_ids = elements[element]
    x_left, x_right = coordinates[outer_ids, 0]
    element_length = float(x_right - x_left)
    outer_values = np.asarray([
        (x_right - x) / element_length,
        (x - x_left) / element_length,
    ], dtype=np.float64)
    outer_gradients = np.asarray([
        -1.0 / element_length,
        1.0 / element_length,
    ], dtype=np.float64)

    second_derivatives = np.zeros(second_layer.dof_count, dtype=np.float64)
    for local_outer, outer_id in enumerate(outer_ids):
        outer_id = int(outer_id)
        patch_ids = second_layer.patch_dof_ids[outer_id]
        _, patch_gradient = evaluate_mfiga_patch(
            x, second_layer.patch_data[outer_id], second_layer.degree
        )
        patch_second = evaluate_mfiga_patch_second_derivative(
            x, second_layer.patch_data[outer_id], second_layer.degree
        )
        second_derivatives[patch_ids] += (
            2.0 * outer_gradients[local_outer] * patch_gradient
            + outer_values[local_outer] * patch_second
        )
    return second_derivatives, second_layer.element_dof_ids[element]


def second_layer_partition_errors(outer_coordinates, outer_elements,
                                  second_layer, points_per_element=20,
                                  extra_points=()):
    """Measure partition-of-unity and zero-gradient-sum errors.

    Gauss points avoid evaluating twice at shared element boundaries.  Optional
    physical ``extra_points`` can be supplied to check refinement locations or
    other points of interest explicitly.
    """
    coordinates, elements = _validate_state_for_outer_mesh(
        outer_coordinates, outer_elements, second_layer
    )
    points_per_element = int(points_per_element)
    if points_per_element < 1:
        raise ValueError("points_per_element must be positive")

    gauss_points, _ = np.polynomial.legendre.leggauss(points_per_element)
    partition_error = 0.0
    gradient_sum_error = 0.0
    sample_count = 0

    def accumulate(x, element):
        nonlocal partition_error, gradient_sum_error, sample_count
        values, gradients, _ = evaluate_global_second_layer_basis(
            x, element, coordinates, elements, second_layer
        )
        partition_error = max(
            partition_error, abs(float(np.sum(values)) - 1.0)
        )
        gradient_sum_error = max(
            gradient_sum_error, abs(float(np.sum(gradients)))
        )
        sample_count += 1

    for element, outer_ids in enumerate(elements):
        x_left, x_right = coordinates[outer_ids, 0]
        midpoint = 0.5 * (x_left + x_right)
        jacobian = 0.5 * (x_right - x_left)
        for point in gauss_points:
            accumulate(midpoint + jacobian * point, element)

    domain_left = float(coordinates[0, 0])
    domain_right = float(coordinates[-1, 0])
    for x in np.asarray(tuple(extra_points), dtype=np.float64).reshape(-1):
        if x < domain_left or x > domain_right:
            raise ValueError("extra point lies outside the outer domain")
        if x == domain_right:
            element = len(elements) - 1
        else:
            right_coordinates = coordinates[elements[:, 1], 0]
            element = int(np.searchsorted(right_coordinates, x, side="right"))
            element = min(element, len(elements) - 1)
        accumulate(float(x), element)

    return {
        "partition_error": partition_error,
        "gradient_sum_error": gradient_sum_error,
        "sample_count": sample_count,
    }


def find_second_layer_dof(second_layer, physical_x, tolerance=1.0e-12):
    """Return the unique second-layer nodal DOF at a physical coordinate."""
    if not isinstance(second_layer, SecondLayerState1D):
        raise TypeError("second_layer must be a SecondLayerState1D")
    tolerance = float(tolerance)
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    matches = np.flatnonzero(
        np.abs(second_layer.nodes - float(physical_x)) <= tolerance
    )
    if matches.size == 0:
        raise ValueError("no second-layer DOF exists at the requested coordinate")
    if matches.size > 1:
        raise ValueError("multiple second-layer DOFs match the requested coordinate")
    return int(matches[0])


def apply_dirichlet_constraints(stiffness, rhs, dof_ids, values):
    """Apply strong Dirichlet constraints by symmetric sparse elimination.

    New matrix and right-hand-side objects are returned; the unconstrained
    inputs are not modified.  Nonzero prescribed values are included through
    the standard right-hand-side lifting before constrained rows and columns
    are replaced.
    """
    if not issparse(stiffness):
        raise TypeError("stiffness must be a SciPy sparse matrix")
    matrix = stiffness.tocsc(copy=True)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("stiffness matrix must be square")

    load = np.asarray(rhs, dtype=np.float64).reshape(-1).copy()
    if load.size != matrix.shape[0]:
        raise ValueError("rhs size does not match the stiffness matrix")
    constrained_ids = np.asarray(dof_ids, dtype=np.int64).reshape(-1)
    constrained_values = np.asarray(values, dtype=np.float64).reshape(-1)
    if constrained_ids.size != constrained_values.size:
        raise ValueError("dof_ids and values must have the same size")
    if constrained_ids.size == 0:
        return matrix, load
    if np.unique(constrained_ids).size != constrained_ids.size:
        raise ValueError("Dirichlet DOF IDs must be unique")
    if np.any(constrained_ids < 0) or np.any(constrained_ids >= matrix.shape[0]):
        raise ValueError("Dirichlet DOF ID is out of range")

    load -= matrix[:, constrained_ids].toarray() @ constrained_values
    constrained = matrix.tolil(copy=True)
    for dof, value in zip(constrained_ids, constrained_values):
        constrained[:, int(dof)] = 0.0
        constrained[int(dof), :] = 0.0
        constrained[int(dof), int(dof)] = 1.0
        load[int(dof)] = value
    return constrained.tocsc(), load


def get_second_layer_relative_errors(solution, outer_coordinates,
                                     outer_elements, second_layer, length,
                                     exact_displacement, exact_gradient,
                                     gauss_num=20):
    """Integrate relative L2 and full H1 errors on all local knot spans."""
    coordinates, elements = _validate_state_for_outer_mesh(
        outer_coordinates, outer_elements, second_layer
    )
    coefficients = np.asarray(solution, dtype=np.float64).reshape(-1)
    if coefficients.size != second_layer.dof_count:
        raise ValueError("solution size does not match second-layer DOFs")
    if int(gauss_num) < 1:
        raise ValueError("gauss_num must be positive")

    gauss_points, gauss_weights = np.polynomial.legendre.leggauss(
        int(gauss_num)
    )
    l2_numerator = 0.0
    l2_denominator = 0.0
    h1_numerator = 0.0
    h1_denominator = 0.0

    for element in range(len(elements)):
        breaks = second_layer.element_breaks[element]
        for x_left, x_right in zip(breaks[:-1], breaks[1:]):
            if x_right <= x_left:
                continue
            jacobian = 0.5 * (x_right - x_left)
            midpoint = 0.5 * (x_left + x_right)
            for point, weight in zip(gauss_points, gauss_weights):
                x = midpoint + jacobian * point
                physical_weight = jacobian * weight
                values, gradients, active = evaluate_global_second_layer_basis(
                    x, element, coordinates, elements, second_layer
                )
                numerical = float(values[active] @ coefficients[active])
                numerical_gradient = float(
                    gradients[active] @ coefficients[active]
                )
                exact = float(np.asarray(
                    exact_displacement(x, length)
                ).reshape(-1)[0])
                exact_grad = float(np.asarray(
                    exact_gradient(x, length)
                ).reshape(-1)[0])
                value_error = exact - numerical
                gradient_error = exact_grad - numerical_gradient
                l2_numerator += value_error ** 2 * physical_weight
                l2_denominator += exact ** 2 * physical_weight
                h1_numerator += (
                    value_error ** 2 + gradient_error ** 2
                ) * physical_weight
                h1_denominator += (
                    exact ** 2 + exact_grad ** 2
                ) * physical_weight

    if l2_denominator <= 0.0 or h1_denominator <= 0.0:
        raise ValueError("exact solution has a zero error-norm denominator")
    return (
        float(np.sqrt(l2_numerator / l2_denominator)),
        float(np.sqrt(h1_numerator / h1_denominator)),
    )


def estimate_second_layer_element_errors(
        solution, outer_coordinates, outer_elements, second_layer, E, A,
        length, body_force, gauss_num=8, right_traction=None):
    """Return residual-and-flux-jump error indicators for every outer element."""
    coordinates, elements = _validate_state_for_outer_mesh(
        outer_coordinates, outer_elements, second_layer
    )
    coefficients = np.asarray(solution, dtype=np.float64).reshape(-1)
    if coefficients.size != second_layer.dof_count:
        raise ValueError("solution size does not match second-layer DOFs")
    moduli = np.asarray(E, dtype=np.float64)
    areas = np.asarray(A, dtype=np.float64)
    if moduli.shape != (len(elements),) or areas.shape != (len(elements),):
        raise ValueError("E and A must contain one value per outer element")
    if int(gauss_num) < 1:
        raise ValueError("gauss_num must be positive")

    gauss_points, gauss_weights = np.polynomial.legendre.leggauss(
        int(gauss_num)
    )
    indicator_squared = np.zeros(len(elements), dtype=np.float64)
    element_lengths = np.zeros(len(elements), dtype=np.float64)

    for element, outer_ids in enumerate(elements):
        element_lengths[element] = (
            coordinates[outer_ids[1], 0] - coordinates[outer_ids[0], 0]
        )
        residual_integral = 0.0
        for x_left, x_right in zip(
            second_layer.element_breaks[element][:-1],
            second_layer.element_breaks[element][1:],
        ):
            jacobian = 0.5 * (x_right - x_left)
            midpoint = 0.5 * (x_left + x_right)
            for point, weight in zip(gauss_points, gauss_weights):
                x = midpoint + jacobian * point
                second_derivatives, active = (
                    evaluate_global_second_layer_second_derivative(
                        x, element, coordinates, elements, second_layer
                    )
                )
                numerical_second = float(
                    second_derivatives[active] @ coefficients[active]
                )
                force = float(np.asarray(
                    body_force(jnp.asarray([[[x]]]), length)
                ).reshape(-1)[0])
                residual = (
                    areas[element] * force
                    + moduli[element] * areas[element] * numerical_second
                )
                residual_integral += residual ** 2 * jacobian * weight
        indicator_squared[element] += (
            element_lengths[element] ** 2 * residual_integral
        )

    for interface in range(1, len(elements)):
        x = float(coordinates[elements[interface, 0], 0])
        left_element = interface - 1
        right_element = interface
        _, left_gradients, left_active = evaluate_global_second_layer_basis(
            np.nextafter(x, -np.inf), left_element,
            coordinates, elements, second_layer
        )
        _, right_gradients, right_active = evaluate_global_second_layer_basis(
            np.nextafter(x, np.inf), right_element,
            coordinates, elements, second_layer
        )
        left_flux = (
            moduli[left_element] * areas[left_element]
            * float(left_gradients[left_active] @ coefficients[left_active])
        )
        right_flux = (
            moduli[right_element] * areas[right_element]
            * float(right_gradients[right_active] @ coefficients[right_active])
        )
        jump_squared = (left_flux - right_flux) ** 2
        indicator_squared[left_element] += (
            0.5 * element_lengths[left_element] * jump_squared
        )
        indicator_squared[right_element] += (
            0.5 * element_lengths[right_element] * jump_squared
        )

    if right_traction is not None:
        last = len(elements) - 1
        x_right = float(coordinates[-1, 0])
        _, gradients, active = evaluate_global_second_layer_basis(
            np.nextafter(x_right, -np.inf), last,
            coordinates, elements, second_layer
        )
        flux = (
            moduli[last] * areas[last]
            * float(gradients[active] @ coefficients[active])
        )
        boundary_residual = flux - float(right_traction)
        indicator_squared[last] += (
            element_lengths[last] * boundary_residual ** 2
        )

    return np.sqrt(np.maximum(indicator_squared, 0.0))


def select_second_layer_refinement_point(
        indicators, outer_coordinates, outer_elements, second_layer,
        tolerance=1.0e-12):
    """Select the largest unresolved second-layer gap in the worst element."""
    coordinates, elements = _validate_state_for_outer_mesh(
        outer_coordinates, outer_elements, second_layer
    )
    indicators = np.asarray(indicators, dtype=np.float64).reshape(-1)
    if indicators.shape != (len(elements),):
        raise ValueError("indicators must contain one value per outer element")
    if np.any(~np.isfinite(indicators)) or np.any(indicators < 0.0):
        raise ValueError("indicators must be finite and nonnegative")
    tolerance = float(tolerance)
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")

    order = np.argsort(-indicators, kind="stable")
    for element in order:
        outer_ids = elements[element]
        x_left, x_right = coordinates[outer_ids, 0]
        local_nodes = second_layer.nodes[
            (second_layer.nodes >= x_left - tolerance)
            & (second_layer.nodes <= x_right + tolerance)
        ]
        local_nodes = np.unique(np.concatenate((
            np.asarray([x_left]), local_nodes, np.asarray([x_right])
        )))
        gaps = np.diff(local_nodes)
        if gaps.size == 0 or float(np.max(gaps)) <= 2.0 * tolerance:
            continue
        gap_id = int(np.argmax(gaps))
        point = 0.5 * (local_nodes[gap_id] + local_nodes[gap_id + 1])
        return {
            "element": int(element),
            "point": float(point),
            "indicator": float(indicators[element]),
        }
    raise ValueError("no admissible second-layer refinement point remains")


def adaptive_refine_second_layer(
        state, solution, outer_coordinates, outer_elements, E, A, length,
        body_force, gauss_num=8, right_traction=None, tolerance=1.0e-12):
    """Estimate, mark one element, select a point, and refine the second layer."""
    indicators = estimate_second_layer_element_errors(
        solution, outer_coordinates, outer_elements, state, E, A, length,
        body_force, gauss_num=gauss_num, right_traction=right_traction,
    )
    selection = select_second_layer_refinement_point(
        indicators, outer_coordinates, outer_elements, state,
        tolerance=tolerance,
    )
    refined = refine_second_layer(
        state,
        selection["point"],
        outer_coordinates,
        outer_elements,
        tolerance=tolerance,
    )
    return refined, indicators, selection


def get_A_b_C_MFIGA_second_layer(outer_coordinates, outer_elements, E, A,
                                  gauss_num, second_layer, length,
                                  body_force=None):
    """Assemble C-MFIGA through ``SecondLayerState1D``.

    ``body_force`` follows the existing vectorized ``vv_b_fun(points, L)``
    convention.  When omitted, the configured function in ``C_MFIGA`` is used.
    """
    coordinates, elements = _validate_state_for_outer_mesh(
        outer_coordinates, outer_elements, second_layer
    )
    moduli = np.asarray(E, dtype=np.float64)
    areas = np.asarray(A, dtype=np.float64)
    if moduli.shape != (len(elements),) or areas.shape != (len(elements),):
        raise ValueError("E and A must contain one value per outer element")
    if int(gauss_num) < 1:
        raise ValueError("gauss_num must be positive")
    if body_force is None:
        try:
            body_force = C_MFIGA.vv_b_fun
        except AttributeError as error:
            raise ValueError("body_force has not been configured") from error

    stiffness = lil_matrix((second_layer.dof_count, second_layer.dof_count))
    rhs = np.zeros(second_layer.dof_count, dtype=np.float64)
    gauss_points, gauss_weights = np.polynomial.legendre.leggauss(
        int(gauss_num)
    )

    for element in range(len(elements)):
        breaks = second_layer.element_breaks[element]
        for x_left, x_right in zip(breaks[:-1], breaks[1:]):
            if x_right <= x_left:
                continue
            jacobian = 0.5 * (x_right - x_left)
            midpoint = 0.5 * (x_left + x_right)
            for point, weight in zip(gauss_points, gauss_weights):
                x = midpoint + jacobian * point
                physical_weight = jacobian * weight
                values, gradients, active = evaluate_global_second_layer_basis(
                    x, element, coordinates, elements, second_layer
                )
                force = float(np.asarray(
                    body_force(jnp.asarray([[[x]]]), length)
                ).reshape(-1)[0])
                rhs[active] += (
                    values[active] * areas[element] * force * physical_weight
                )
                local_stiffness = (
                    moduli[element]
                    * areas[element]
                    * np.outer(gradients[active], gradients[active])
                    * physical_weight
                )
                for local_row, global_row in enumerate(active):
                    stiffness[global_row, active] += local_stiffness[local_row]

    return stiffness.tocsc(), jnp.asarray(rhs)
