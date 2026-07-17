"""Core construction and evaluation of the one-dimensional two-layer RKIGA basis.

This module owns only basis-related operations.  It does not assemble a
governing equation, impose boundary conditions, solve a linear system, or plot.

The final basis is

    N_til_I(x) = sum_a N_a^FEM(x) Phi_aI(x),

where ``Phi_aI`` is a locally nodal-corrected RKIGA/B-spline patch basis.
"""

from dataclasses import dataclass

import numpy as np

from bspline import (
    bspline_basis_all,
    open_knot_vector,
    reproducing_powers_for_basis,
)
from monomial_vector import rk_iga_shape_1d


@dataclass(frozen=True)
class OuterMesh1D:
    nodes: np.ndarray
    connectivity: np.ndarray
    element_lengths: np.ndarray

    @property
    def node_count(self) -> int:
        return int(self.nodes.size)

    @property
    def element_count(self) -> int:
        return int(self.connectivity.shape[0])


@dataclass(frozen=True)
class LocalPatch1D:
    center_node: int
    center_local_index: int
    global_node_ids: np.ndarray
    physical_coordinates: np.ndarray
    local_coordinates: np.ndarray
    x_min: float
    x_max: float
    length: float
    degree: int
    knots: np.ndarray
    reproduction_matrix: np.ndarray
    interpolation_matrix: np.ndarray
    correction_matrix: np.ndarray
    interpolation_condition_number: float

    @property
    def node_count(self) -> int:
        return int(self.global_node_ids.size)

    def physical_to_local(self, x):
        return (np.asarray(x, dtype=float) - self.x_min) / self.length

    def local_to_physical(self, xi):
        return self.x_min + self.length * np.asarray(xi, dtype=float)


@dataclass(frozen=True)
class LocalPatchShape1D:
    x: float
    xi: float
    global_node_ids: np.ndarray
    shape: np.ndarray
    gradient: np.ndarray
    active_local_ids: np.ndarray
    moment_condition_number: float


@dataclass(frozen=True)
class TwoLayerShape1D:
    x: float
    element_index: int
    element_nodes: np.ndarray
    outer_shape: np.ndarray
    outer_gradient: np.ndarray
    shape: np.ndarray
    gradient: np.ndarray


def _validate_nodes(nodes, degree: int, patch_size: int) -> np.ndarray:
    nodes = np.asarray(nodes, dtype=float)
    if nodes.ndim != 1:
        raise ValueError("nodes must be one-dimensional")
    if nodes.size < 2:
        raise ValueError("at least two physical nodes are required")
    if not np.all(np.isfinite(nodes)):
        raise ValueError("nodes must contain only finite values")
    if np.any(np.diff(nodes) <= 0.0):
        raise ValueError("physical nodes must be strictly increasing")
    if degree < 1:
        raise ValueError("degree must be >= 1")
    if patch_size < degree + 1:
        raise ValueError("patch_size must be at least degree + 1")
    if patch_size > nodes.size:
        raise ValueError("patch_size cannot exceed the physical node count")
    return nodes


def build_outer_mesh_1d(length: float, element_count: int) -> OuterMesh1D:
    """Build the outer two-node linear FEM mesh on ``[0, length]``."""

    length = float(length)
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("length must be a positive finite value")
    if not isinstance(element_count, (int, np.integer)) or element_count < 1:
        raise ValueError("element_count must be a positive integer")
    nodes = np.linspace(0.0, length, element_count + 1, dtype=float)
    left = np.arange(element_count, dtype=int)
    return OuterMesh1D(
        nodes=nodes,
        connectivity=np.column_stack((left, left + 1)),
        element_lengths=np.diff(nodes),
    )


def patch_node_ids_1d(
    center_node: int,
    node_count: int,
    patch_size: int,
) -> np.ndarray:
    """Return a fixed-size consecutive patch shifted inward at boundaries."""

    if not 0 <= center_node < node_count:
        raise IndexError("center_node is outside the global node range")
    start = center_node - patch_size // 2
    start = max(0, min(start, node_count - patch_size))
    return np.arange(start, start + patch_size, dtype=int)


def build_local_patches_1d(
    nodes,
    degree: int = 2,
    patch_size: int = 5,
) -> tuple[LocalPatch1D, ...]:
    """Build all local patches and their physical-node correction matrices."""

    nodes = _validate_nodes(nodes, degree, patch_size)
    local_knots = open_knot_vector(patch_size - degree, degree)
    reproduction_matrix = np.column_stack(
        [
            reproducing_powers_for_basis(i, degree, local_knots)
            for i in range(patch_size)
        ]
    )
    patches = []

    for center_node in range(nodes.size):
        global_ids = patch_node_ids_1d(
            center_node, nodes.size, patch_size
        )
        physical = nodes[global_ids]
        x_min = float(physical[0])
        x_max = float(physical[-1])
        length = x_max - x_min
        local = (physical - x_min) / length
        interpolation = np.vstack(
            [
                bspline_basis_all(xi, degree, local_knots)
                for xi in local
            ]
        )
        condition_number = float(np.linalg.cond(interpolation))
        if not np.isfinite(condition_number):
            raise np.linalg.LinAlgError(
                f"singular interpolation matrix for patch {center_node}"
            )
        correction = np.linalg.solve(
            interpolation, np.eye(patch_size, dtype=float)
        )
        center_local_index = int(
            np.flatnonzero(global_ids == center_node)[0]
        )
        patches.append(
            LocalPatch1D(
                center_node=center_node,
                center_local_index=center_local_index,
                global_node_ids=global_ids.copy(),
                physical_coordinates=physical.copy(),
                local_coordinates=local.copy(),
                x_min=x_min,
                x_max=x_max,
                length=length,
                degree=degree,
                knots=local_knots.copy(),
                reproduction_matrix=reproduction_matrix.copy(),
                interpolation_matrix=interpolation.copy(),
                correction_matrix=correction.copy(),
                interpolation_condition_number=condition_number,
            )
        )
    return tuple(patches)


def evaluate_raw_patch_basis(
    x: float,
    patch: LocalPatch1D,
    tolerance: float = 1e-12,
) -> LocalPatchShape1D:
    """Evaluate the uncorrected local RKIGA/B-spline basis and physical gradient."""

    x = float(x)
    physical_tolerance = tolerance * max(1.0, patch.length)
    if x < patch.x_min - physical_tolerance or x > patch.x_max + physical_tolerance:
        raise ValueError("evaluation point lies outside the patch")

    xi = float(np.clip(patch.physical_to_local(x), 0.0, 1.0))
    xi_derivative = 1.0 - tolerance if abs(xi - 1.0) <= tolerance else xi
    shape, derivative_xi, active = rk_iga_shape_1d(
        xi_derivative, patch.degree, patch.knots
    )
    if xi_derivative != xi:
        shape, _, _ = rk_iga_shape_1d(xi, patch.degree, patch.knots)
    gradient = derivative_xi / patch.length
    active = np.asarray(active, dtype=int)
    q_active = patch.reproduction_matrix[:, active]
    moment = q_active @ q_active.T
    return LocalPatchShape1D(
        x=x,
        xi=xi,
        global_node_ids=patch.global_node_ids.copy(),
        shape=shape,
        gradient=gradient,
        active_local_ids=active,
        moment_condition_number=float(np.linalg.cond(moment)),
    )


def evaluate_nodal_patch_basis(
    x: float,
    patch: LocalPatch1D,
    tolerance: float = 1e-12,
) -> LocalPatchShape1D:
    """Evaluate ``Phi = B G^(-1)`` on one physical patch."""

    raw = evaluate_raw_patch_basis(x, patch, tolerance=tolerance)
    return LocalPatchShape1D(
        x=raw.x,
        xi=raw.xi,
        global_node_ids=raw.global_node_ids,
        shape=raw.shape @ patch.correction_matrix,
        gradient=raw.gradient @ patch.correction_matrix,
        active_local_ids=raw.active_local_ids,
        moment_condition_number=raw.moment_condition_number,
    )


def find_element_1d(x: float, nodes, tolerance: float = 1e-12) -> int:
    """Return the outer linear element containing ``x``."""

    nodes = np.asarray(nodes, dtype=float)
    x = float(x)
    scale = max(1.0, float(nodes[-1] - nodes[0]))
    tol = tolerance * scale
    if x < nodes[0] - tol or x > nodes[-1] + tol:
        raise ValueError("evaluation point lies outside the physical mesh")
    if x >= nodes[-1] - tol:
        return nodes.size - 2
    return int(np.searchsorted(nodes, x, side="right") - 1)


def linear_outer_shape_1d(x: float, x_left: float, x_right: float):
    """Evaluate the two outer linear FEM functions and physical gradients."""

    length = x_right - x_left
    if length <= 0.0:
        raise ValueError("element coordinates must be strictly increasing")
    coordinate = (x - x_left) / length
    return (
        np.array([1.0 - coordinate, coordinate], dtype=float),
        np.array([-1.0 / length, 1.0 / length], dtype=float),
    )


def evaluate_two_layer_basis(
    x: float,
    nodes,
    patches: tuple[LocalPatch1D, ...],
) -> TwoLayerShape1D:
    """Evaluate the final two-layer basis and its complete product-rule gradient."""

    nodes = np.asarray(nodes, dtype=float)
    if len(patches) != nodes.size:
        raise ValueError("there must be one patch for every physical node")
    element = find_element_1d(x, nodes)
    element_nodes = np.array([element, element + 1], dtype=int)
    outer_shape, outer_gradient = linear_outer_shape_1d(
        x, nodes[element], nodes[element + 1]
    )
    shape = np.zeros(nodes.size, dtype=float)
    gradient = np.zeros(nodes.size, dtype=float)

    for local_a, global_a in enumerate(element_nodes):
        local = evaluate_nodal_patch_basis(x, patches[global_a])
        ids = local.global_node_ids
        shape[ids] += outer_shape[local_a] * local.shape
        gradient[ids] += (
            outer_gradient[local_a] * local.shape
            + outer_shape[local_a] * local.gradient
        )

    return TwoLayerShape1D(
        x=float(x),
        element_index=element,
        element_nodes=element_nodes,
        outer_shape=outer_shape,
        outer_gradient=outer_gradient,
        shape=shape,
        gradient=gradient,
    )


def build_sampling_matrix_1d(
    nodes,
    patches: tuple[LocalPatch1D, ...],
) -> np.ndarray:
    """Build ``G_JI = N_til_I(x_J)`` on the original physical nodes."""

    nodes = np.asarray(nodes, dtype=float)
    return np.vstack(
        [evaluate_two_layer_basis(x_j, nodes, patches).shape for x_j in nodes]
    )


def diagnose_local_patch_1d(
    patch: LocalPatch1D,
    sample_count: int = 101,
) -> dict[str, float]:
    """Diagnose local nodal interpolation and physical linear completeness."""

    if sample_count < 2:
        raise ValueError("sample_count must be >= 2")
    nodal_sampling = np.vstack(
        [
            evaluate_nodal_patch_basis(x_j, patch).shape
            for x_j in patch.physical_coordinates
        ]
    )
    diagnostics = {
        "max_identity_error": float(
            np.max(np.abs(nodal_sampling - np.eye(patch.node_count)))
        ),
        "max_pou_error": 0.0,
        "max_grad_pou_error": 0.0,
        "max_linear_reproduction_error": 0.0,
        "max_linear_gradient_reproduction_error": 0.0,
        "interpolation_condition_number": patch.interpolation_condition_number,
    }
    for x in np.linspace(patch.x_min, patch.x_max, sample_count):
        local = evaluate_nodal_patch_basis(float(x), patch)
        diagnostics["max_pou_error"] = max(
            diagnostics["max_pou_error"], abs(np.sum(local.shape) - 1.0)
        )
        diagnostics["max_grad_pou_error"] = max(
            diagnostics["max_grad_pou_error"], abs(np.sum(local.gradient))
        )
        diagnostics["max_linear_reproduction_error"] = max(
            diagnostics["max_linear_reproduction_error"],
            abs(local.shape @ patch.physical_coordinates - x),
        )
        diagnostics["max_linear_gradient_reproduction_error"] = max(
            diagnostics["max_linear_gradient_reproduction_error"],
            abs(local.gradient @ patch.physical_coordinates - 1.0),
        )
    return diagnostics


def diagnose_two_layer_basis_1d(
    nodes,
    patches: tuple[LocalPatch1D, ...],
    sample_count: int = 201,
) -> dict[str, float]:
    """Diagnose final partition, linear reproduction, nodality, and gradient."""

    nodes = np.asarray(nodes, dtype=float)
    if sample_count < 2:
        raise ValueError("sample_count must be >= 2")
    sampling = build_sampling_matrix_1d(nodes, patches)
    diagnostics = {
        "max_nodal_identity_error": float(
            np.max(np.abs(sampling - np.eye(nodes.size)))
        ),
        "sampling_condition_number": float(np.linalg.cond(sampling)),
        "max_pou_error": 0.0,
        "max_grad_pou_error": 0.0,
        "max_linear_reproduction_error": 0.0,
        "max_linear_gradient_reproduction_error": 0.0,
        "max_gradient_finite_difference_error": 0.0,
    }
    for x in np.linspace(nodes[0], nodes[-1], sample_count):
        result = evaluate_two_layer_basis(float(x), nodes, patches)
        diagnostics["max_pou_error"] = max(
            diagnostics["max_pou_error"], abs(np.sum(result.shape) - 1.0)
        )
        diagnostics["max_grad_pou_error"] = max(
            diagnostics["max_grad_pou_error"], abs(np.sum(result.gradient))
        )
        diagnostics["max_linear_reproduction_error"] = max(
            diagnostics["max_linear_reproduction_error"],
            abs(result.shape @ nodes - x),
        )
        diagnostics["max_linear_gradient_reproduction_error"] = max(
            diagnostics["max_linear_gradient_reproduction_error"],
            abs(result.gradient @ nodes - 1.0),
        )

    for left, right in zip(nodes[:-1], nodes[1:]):
        x = float(left + 0.371 * (right - left))
        h = 1e-7 * float(right - left)
        center = evaluate_two_layer_basis(x, nodes, patches)
        plus = evaluate_two_layer_basis(x + h, nodes, patches)
        minus = evaluate_two_layer_basis(x - h, nodes, patches)
        finite_difference = (plus.shape - minus.shape) / (2.0 * h)
        diagnostics["max_gradient_finite_difference_error"] = max(
            diagnostics["max_gradient_finite_difference_error"],
            float(np.max(np.abs(center.gradient - finite_difference))),
        )
    return diagnostics
