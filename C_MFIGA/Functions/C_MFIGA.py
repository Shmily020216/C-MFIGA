"""C-MFIGA: outer linear FEM blended with local nodal B-spline patches.

Only method-specific basis and assembly code lives here.  Graph adjacency and
patch topology are shared with :mod:`C_HiDeNN`, so the two methods are compared
on exactly the same physical nodes and graph patches.
"""

from .common_imports import *
from .FEM_shape_KF import get_shape_grads
from .C_HiDeNN import get_adj_mat, get_dex_max, get_patch_info
from scipy.sparse import lil_matrix


VALID_BASIS_MODES = ("nodal_corrected", "raw_bspline")


def validate_basis_mode(basis_mode):
    """Validate the local C-MFIGA basis construction mode."""
    if basis_mode not in VALID_BASIS_MODES:
        raise ValueError(
            f"basis_mode must be one of {VALID_BASIS_MODES}, got {basis_mode!r}"
        )
    return basis_mode


def degree_from_mbasis(mbasis):
    """Translate the tutorial's polynomial-term count to spline degree."""
    mbasis = int(mbasis)
    if mbasis == 0:
        return 0
    return mbasis - 1


def open_knot_vector(basis_count, degree):
    """Return an open uniform vector with ``basis_count`` B-splines."""
    basis_count = int(basis_count)
    degree = int(degree)
    if basis_count < 1:
        raise ValueError("a C-MFIGA patch must contain at least one node")
    if degree < 0 or degree >= basis_count:
        raise ValueError(
            f"degree {degree} is invalid for {basis_count} patch nodes"
        )
    internal_count = basis_count - degree - 1
    internal = (
        onp.linspace(0.0, 1.0, internal_count + 2)[1:-1]
        if internal_count > 0 else onp.empty(0, dtype=onp.double)
    )
    return onp.concatenate((
        onp.zeros(degree + 1, dtype=onp.double),
        internal,
        onp.ones(degree + 1, dtype=onp.double),
    ))


def bspline_basis_all(xi, degree, knots):
    """Evaluate all Cox-de Boor B-splines on the local interval [0, 1]."""
    xi = float(onp.clip(xi, 0.0, 1.0))
    if xi == 1.0:
        xi = onp.nextafter(1.0, 0.0)
    knots = onp.asarray(knots, dtype=onp.double)
    level = onp.zeros(len(knots) - 1, dtype=onp.double)
    for i in range(level.size):
        if knots[i] <= xi < knots[i + 1]:
            level[i] = 1.0
    for current_degree in range(1, degree + 1):
        next_level = onp.zeros(level.size - 1, dtype=onp.double)
        for i in range(next_level.size):
            left_denominator = knots[i + current_degree] - knots[i]
            right_denominator = knots[i + current_degree + 1] - knots[i + 1]
            if left_denominator > 0.0:
                next_level[i] += (
                    (xi - knots[i]) / left_denominator * level[i]
                )
            if right_denominator > 0.0:
                next_level[i] += (
                    (knots[i + current_degree + 1] - xi)
                    / right_denominator * level[i + 1]
                )
        level = next_level
    return level[:len(knots) - degree - 1]


def bspline_derivative_all(xi, degree, knots):
    """Evaluate first parametric derivatives of all local B-splines."""
    basis_count = len(knots) - degree - 1
    if degree == 0:
        return onp.zeros(basis_count, dtype=onp.double)
    lower = bspline_basis_all(xi, degree - 1, knots)
    derivative = onp.zeros(basis_count, dtype=onp.double)
    for i in range(basis_count):
        left_denominator = knots[i + degree] - knots[i]
        right_denominator = knots[i + degree + 1] - knots[i + 1]
        if left_denominator > 0.0:
            derivative[i] += degree * lower[i] / left_denominator
        if right_denominator > 0.0:
            derivative[i] -= degree * lower[i + 1] / right_denominator
    return derivative

def build_mfiga_patch(physical_coordinates, degree,
                       basis_mode="nodal_corrected"):
    """Build one patch using either nodal correction or raw B-splines."""
    basis_mode = validate_basis_mode(basis_mode)
    coordinates = onp.asarray(
        physical_coordinates,
        dtype=onp.double,
    ).reshape(-1)

    if coordinates.size < degree + 1:
        raise ValueError(
            "patch does not contain enough nodes "
            "for its degree"
        )

    if onp.any(
        onp.diff(coordinates) <= 0.0
    ):
        raise ValueError(
            "C-MFIGA patch coordinates must be strictly increasing"
        )

    length = float(
        coordinates[-1] - coordinates[0]
    )

    knots = open_knot_vector(
        coordinates.size,
        degree,
    )
    parameters = (coordinates - coordinates[0]) / length
    interpolation = onp.vstack([
        bspline_basis_all(xi, degree, knots) for xi in parameters
    ])
    if basis_mode == "nodal_corrected":
        correction = onp.linalg.solve(
            interpolation, onp.eye(coordinates.size, dtype=onp.double)
        )
    else:
        correction = onp.eye(coordinates.size, dtype=onp.double)
    return coordinates, length, knots, interpolation, correction


def evaluate_mfiga_patch(x, patch_data, degree):
    """Evaluate the selected local C-MFIGA basis and physical derivative."""
    coordinates, length, knots, _, correction = patch_data
    xi = (float(x) - coordinates[0]) / length
    raw = bspline_basis_all(xi, degree, knots)
    raw_gradient = bspline_derivative_all(xi, degree, knots) / length
    return raw @ correction, raw_gradient @ correction


def _patch_data(node, indices, indptr, coordinates, degree, cache,
                basis_mode):
    node = int(node)
    patch_ids = onp.sort(
        onp.asarray(indices[indptr[node]:indptr[node + 1]], dtype=onp.int32)
    )
    key = (tuple(int(i) for i in patch_ids), degree, basis_mode)
    if key not in cache:
        cache[key] = build_mfiga_patch(
            coordinates[patch_ids, 0], degree, basis_mode=basis_mode
        )
    return patch_ids, cache[key]


def evaluate_global_c_mfiga_basis(x, element, element_nodes, coordinates,
                                  indices, indptr, degree, cache=None,
                                  basis_mode="nodal_corrected"):
    """Evaluate final two-layer values and gradients at one physical point."""
    if cache is None:
        cache = {}
    basis_mode = validate_basis_mode(basis_mode)
    outer_ids = onp.asarray(element_nodes[element], dtype=onp.int32)
    x_left, x_right = coordinates[outer_ids, 0]
    element_length = float(x_right - x_left)
    outer_values = onp.array(
        [(x_right - x) / element_length, (x - x_left) / element_length],
        dtype=onp.double,
    )
    outer_gradients = onp.array(
        [-1.0 / element_length, 1.0 / element_length], dtype=onp.double
    )
    values = onp.zeros(coordinates.shape[0], dtype=onp.double)
    gradients = onp.zeros_like(values)
    active_ids = []
    for local_outer, outer_id in enumerate(outer_ids):
        patch_ids, local_patch = _patch_data(
            outer_id, indices, indptr, coordinates, degree, cache, basis_mode
        )
        phi, grad_phi = evaluate_mfiga_patch(x, local_patch, degree)
        values[patch_ids] += outer_values[local_outer] * phi
        gradients[patch_ids] += (
            outer_gradients[local_outer] * phi
            + outer_values[local_outer] * grad_phi
        )
        active_ids.extend(int(i) for i in patch_ids)
    return values, gradients, onp.unique(active_ids)


def build_c_mfiga_sampling_matrix(coordinates, element_nodes, indices,
                                  indptr, degree,
                                  basis_mode="nodal_corrected"):
    """Build S_JI = N_til_I(x_J) for boundary and DOF diagnostics."""
    basis_mode = validate_basis_mode(basis_mode)
    coordinates = onp.asarray(coordinates, dtype=onp.double)
    if coordinates.ndim == 1:
        coordinates = coordinates[:, None]
    element_nodes = onp.asarray(element_nodes, dtype=onp.int32)
    sampling = onp.zeros((coordinates.shape[0], coordinates.shape[0]))
    cache = {}
    x_nodes = coordinates[:, 0]
    for row, x in enumerate(x_nodes):
        element = int(onp.searchsorted(x_nodes, x, side="right") - 1)
        element = max(0, min(element, element_nodes.shape[0] - 1))
        values, _, _ = evaluate_global_c_mfiga_basis(
            float(x), element, element_nodes, coordinates, indices, indptr,
            degree, cache, basis_mode=basis_mode
        )
        sampling[row] = values
    return sampling


def diagnose_c_mfiga_sampling(coordinates, element_nodes, indices, indptr,
                              degree, basis_mode="nodal_corrected"):
    """Return nodal identity and endpoint-delta diagnostics."""
    sampling = build_c_mfiga_sampling_matrix(
        coordinates, element_nodes, indices, indptr, degree,
        basis_mode=basis_mode
    )
    identity = onp.eye(sampling.shape[0])
    return {
        "sampling_matrix": sampling,
        "max_identity_error": float(onp.max(onp.abs(sampling - identity))),
        "left_delta_error": float(onp.max(onp.abs(sampling[0] - identity[0]))),
        "right_delta_error": float(onp.max(onp.abs(sampling[-1] - identity[-1]))),
        "sampling_condition_number": float(onp.linalg.cond(sampling)),
    }


def _element_breaks(element, element_nodes, coordinates, indices, indptr,
                    degree, cache, basis_mode, tolerance=1.0e-14):
    """Split an outer element at knot breaks of both active local patches."""
    outer_ids = onp.asarray(element_nodes[element], dtype=onp.int32)
    x_left, x_right = coordinates[outer_ids, 0]
    breaks = [float(x_left), float(x_right)]
    for outer_id in outer_ids:
        _, local_patch = _patch_data(
            outer_id, indices, indptr, coordinates, degree, cache, basis_mode
        )
        patch_coordinates, patch_length, knots, _, _ = local_patch
        for knot in onp.unique(knots):
            x_break = float(patch_coordinates[0] + knot * patch_length)
            if x_left + tolerance < x_break < x_right - tolerance:
                breaks.append(x_break)
    breaks = onp.array(sorted(set(breaks)), dtype=onp.double)
    return tuple(
        (float(a), float(b))
        for a, b in zip(breaks[:-1], breaks[1:])
        if b - a > tolerance
    )


def get_C_MFIGA_shape_fun(elem_idx, nelem_per, XY, XY_host, Elem_nodes,
                           Elem_nodes_host, shape_vals, Gauss_Num, dim,
                           elem_type, nodes_per_elem, indices, indptr,
                           s_patch, edex_max, ndex_max, mbasis,
                           basis_mode="nodal_corrected"):
    """Evaluate C-MFIGA shapes in the padded arrays used by the tutorial."""
    if dim != 1 or elem_type != 'D1LN2N' or nodes_per_elem != 2:
        raise NotImplementedError("C-MFIGA currently supports D1LN2N only")
    elem_idx_host = onp.asarray(elem_idx, dtype=onp.int32)
    selected_host = onp.asarray(Elem_nodes_host)[elem_idx_host]
    selected = np.asarray(Elem_nodes)[np.asarray(elem_idx_host)]
    _, JxW = get_shape_grads(Gauss_Num, dim, elem_type, XY, selected)
    elemental_patch_nodes, _, _, _, _, _ = get_patch_info(
        indices, indptr, edex_max, ndex_max, selected_host,
        nelem_per, nodes_per_elem, dim
    )
    coordinates = onp.asarray(XY, dtype=onp.double)
    element_nodes = onp.asarray(selected, dtype=onp.int32)
    outer_values = onp.asarray(shape_vals, dtype=onp.double)
    degree = degree_from_mbasis(mbasis)
    basis_mode = validate_basis_mode(basis_mode)
    values = onp.zeros((nelem_per, outer_values.shape[0], edex_max))
    gradients = onp.zeros((nelem_per, outer_values.shape[0], edex_max, 1))
    cache = {}
    padded_nodes = onp.array(
        elemental_patch_nodes, dtype=onp.int32, copy=True
    )
    for local_element, global_element in enumerate(elem_idx_host):
        active_global = onp.unique(onp.concatenate([
            onp.asarray(indices[indptr[node]:indptr[node + 1]], dtype=onp.int32)
            for node in element_nodes[local_element]
        ]))
        active_global.sort()
        global_to_padded = {
            int(global_id): local_id
            for local_id, global_id in enumerate(active_global)
        }
        for quadrature in range(outer_values.shape[0]):
            x_element = coordinates[element_nodes[local_element], 0]
            x = float(outer_values[quadrature] @ x_element)
            global_values, global_gradients, active = evaluate_global_c_mfiga_basis(
                x, global_element, onp.asarray(Elem_nodes_host), coordinates,
                indices, indptr, degree, cache, basis_mode=basis_mode
            )
            for global_id in active:
                local_id = global_to_padded[int(global_id)]
                values[local_element, quadrature, local_id] = global_values[global_id]
                gradients[local_element, quadrature, local_id, 0] = global_gradients[global_id]
        padded_nodes[local_element, :active_global.size] = active_global

    partition_error = float(onp.max(onp.abs(onp.sum(values, axis=2) - 1.0)))
    gradient_sum_error = float(onp.max(onp.abs(onp.sum(gradients, axis=2))))
    if partition_error > 1.0e-9 or gradient_sum_error > 1.0e-8:
        raise ValueError(
            "C-MFIGA partition check failed: "
            f"N={partition_error:.3e}, Grad_N={gradient_sum_error:.3e}"
        )
    return np.asarray(values), np.asarray(gradients), JxW, np.asarray(padded_nodes), selected


def get_A_b_C_MFIGA(XY, XY_host, Elem_nodes, Elem_nodes_host, E, A,
                     Gauss_Num, dim, elem_type, nodes_per_elem, indices,
                     indptr, s_patch, edex_max, ndex_max, mbasis, L,
                     basis_mode="nodal_corrected"):
    """Assemble C-MFIGA using knot-aware split Gauss quadrature."""
    if dim != 1 or elem_type != 'D1LN2N' or nodes_per_elem != 2:
        raise NotImplementedError("C-MFIGA currently supports D1LN2N only")
    coordinates = onp.asarray(XY, dtype=onp.double)
    element_nodes = onp.asarray(Elem_nodes_host, dtype=onp.int32)
    moduli = onp.asarray(E, dtype=onp.double)
    areas = onp.asarray(A, dtype=onp.double)
    degree = degree_from_mbasis(mbasis)
    basis_mode = validate_basis_mode(basis_mode)
    stiffness = lil_matrix((coordinates.shape[0], coordinates.shape[0]))
    rhs = onp.zeros(coordinates.shape[0], dtype=onp.double)
    gauss_points, gauss_weights = onp.polynomial.legendre.leggauss(Gauss_Num)
    cache = {}
    for element in range(element_nodes.shape[0]):
        for x_left, x_right in _element_breaks(
            element, element_nodes, coordinates, indices, indptr, degree,
            cache, basis_mode
        ):
            jacobian = 0.5 * (x_right - x_left)
            midpoint = 0.5 * (x_left + x_right)
            for point, weight in zip(gauss_points, gauss_weights):
                x = midpoint + jacobian * point
                physical_weight = jacobian * weight
                values, gradients, active = evaluate_global_c_mfiga_basis(
                    x, element, element_nodes, coordinates,
                    indices, indptr, degree, cache, basis_mode=basis_mode
                )
                body_force = float(onp.asarray(
                    vv_b_fun(np.asarray([[[x]]]), L)
                ).reshape(-1)[0])
                rhs[active] += values[active] * areas[element] * body_force * physical_weight
                local_stiffness = (
                    moduli[element] * areas[element]
                    * onp.outer(gradients[active], gradients[active])
                    * physical_weight
                )
                for local_row, global_row in enumerate(active):
                    stiffness[global_row, active] += local_stiffness[local_row]
    return stiffness.tocsc(), np.asarray(rhs)


# Compatibility names for scripts created before the C-MFIGA naming cleanup.
_build_rkiga_patch = build_mfiga_patch
_evaluate_rkiga_patch = evaluate_mfiga_patch
get_RKIGA_shape_fun = get_C_MFIGA_shape_fun


def get_A_b_RKIGA(XY, XY_host, Elem_nodes, Elem_nodes_host, E, A,
                  Gauss_Num, dim, elem_type, nodes_per_elem, indices, indptr,
                  s_patch, edex_max, ndex_max, a_dil, mbasis, L,
                  basis_mode="nodal_corrected"):
    """Compatibility wrapper; ``a_dil`` is intentionally unused by C-MFIGA."""
    return get_A_b_C_MFIGA(
        XY, XY_host, Elem_nodes, Elem_nodes_host, E, A, Gauss_Num,
        dim, elem_type, nodes_per_elem, indices, indptr, s_patch,
        edex_max, ndex_max, mbasis, L, basis_mode=basis_mode
    )
