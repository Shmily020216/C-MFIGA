"""Stage-4 two-layer FEM/MFIGA shape construction for a 1D mesh.

Only shape values and first derivatives are constructed here.  This module
does not assemble or solve a governing equation.
"""

from dataclasses import dataclass
import numpy as np
from mfiga_patch import (
    MFIGAPatch1D,
    OuterFEMMesh1D,
    build_nodal_mfiga_patches_1d,
    build_stage1_mfiga_data_1d,
    eval_nodal_mfiga_patch_shape_1d,
)


@dataclass(frozen=True)
class EnhancedShape1D:
    x: float
    element_index: int
    element_nodes: np.ndarray
    fem_shape: np.ndarray
    fem_gradient: np.ndarray
    shape: np.ndarray
    gradient: np.ndarray


def find_element_1d(x: float, nodes, tolerance: float = 1e-12) -> int:
    """Find the linear element containing x, with a left-limit right endpoint."""

    nodes = np.asarray(nodes, dtype=float)
    x = float(x)
    scale = max(1.0, float(nodes[-1] - nodes[0]))
    tol = tolerance * scale
    if x < nodes[0] - tol or x > nodes[-1] + tol:
        raise ValueError("evaluation point lies outside the physical mesh")
    if x >= nodes[-1] - tol:
        return nodes.size - 2
    return int(np.searchsorted(nodes, x, side="right") - 1)


def linear_fem_shape_1d(x: float, x_left: float, x_right: float):
    """Return two-node linear FEM shape values and physical derivatives."""

    length = x_right - x_left
    if length <= 0.0:
        raise ValueError("element coordinates must be strictly increasing")
    xi = (x - x_left) / length
    shape = np.array([1.0 - xi, xi], dtype=float)
    gradient = np.array([-1.0 / length, 1.0 / length], dtype=float)
    return shape, gradient


def build_stage4_two_layer_basis_1d(
    length: float = 1.0,
    element_count: int = 8,
    degree: int = 2,
    patch_size: int = 5,
) -> tuple[OuterFEMMesh1D, tuple[MFIGAPatch1D, ...]]:
    """Build the outer FEM mesh and Stage-3 nodal patches used by Stage 4."""

    mesh, raw_patches = build_stage1_mfiga_data_1d(
        length=length,
        element_count=element_count,
        degree=degree,
        patch_size=patch_size,
    )
    return mesh, build_nodal_mfiga_patches_1d(raw_patches)


def eval_c_hide_nn_mfiga_shape_1d(
    x: float,
    nodes,
    patches: tuple[MFIGAPatch1D, ...],
) -> EnhancedShape1D:
    """Blend two nodal-corrected MFIGA patches with the outer FEM layer."""

    nodes = np.asarray(nodes, dtype=float)
    if len(patches) != nodes.size:
        raise ValueError("there must be one patch for every physical node")

    element = find_element_1d(x, nodes)
    element_nodes = np.array([element, element + 1], dtype=int)
    fem_shape, fem_gradient = linear_fem_shape_1d(
        x, nodes[element], nodes[element + 1]
    )

    enhanced = np.zeros(nodes.size, dtype=float)
    enhanced_gradient = np.zeros(nodes.size, dtype=float)

    for local_a, global_a in enumerate(element_nodes):
        patch_shape = eval_nodal_mfiga_patch_shape_1d(x, patches[global_a])
        ids = patch_shape.global_node_ids
        enhanced[ids] += fem_shape[local_a] * patch_shape.phi
        enhanced_gradient[ids] += (
            fem_gradient[local_a] * patch_shape.phi
            + fem_shape[local_a] * patch_shape.dphi_dx
        )

    return EnhancedShape1D(
        x=float(x),
        element_index=element,
        element_nodes=element_nodes,
        fem_shape=fem_shape,
        fem_gradient=fem_gradient,
        shape=enhanced,
        gradient=enhanced_gradient,
    )


def eval_two_layer_mfiga_shape_1d(
    x: float,
    mesh: OuterFEMMesh1D,
    patches: tuple[MFIGAPatch1D, ...],
) -> EnhancedShape1D:
    """Evaluate the dedicated Stage-4 final two-layer global basis."""

    return eval_c_hide_nn_mfiga_shape_1d(x, mesh.nodes, patches)


def diagnose_c_hide_nn_mfiga_shape_1d(
    nodes,
    patches: tuple[MFIGAPatch1D, ...],
    sample_count: int = 201,
) -> dict[str, float]:
    """Check final PoU and original-physical-node linear reproduction."""

    nodes = np.asarray(nodes, dtype=float)
    if sample_count < 2:
        raise ValueError("sample_count must be >= 2")

    diagnostics = {
        "max_pou_error": 0.0,
        "max_grad_pou_error": 0.0,
        "max_linear_reproduction_error": 0.0,
        "max_linear_gradient_reproduction_error": 0.0,
        "max_nodal_identity_error": 0.0,
        "sampling_condition_number": 0.0,
        "max_gradient_finite_difference_error": 0.0,
        "max_active_support_size": 0.0,
    }

    sampling = np.vstack(
        [
            eval_c_hide_nn_mfiga_shape_1d(x_j, nodes, patches).shape
            for x_j in nodes
        ]
    )
    diagnostics["max_nodal_identity_error"] = float(
        np.max(np.abs(sampling - np.eye(nodes.size)))
    )
    diagnostics["sampling_condition_number"] = float(np.linalg.cond(sampling))

    for x in np.linspace(nodes[0], nodes[-1], sample_count):
        result = eval_c_hide_nn_mfiga_shape_1d(x, nodes, patches)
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
        diagnostics["max_active_support_size"] = max(
            diagnostics["max_active_support_size"],
            float(
                np.count_nonzero(
                    (np.abs(result.shape) > 1e-14)
                    | (np.abs(result.gradient) > 1e-14)
                )
            ),
        )

    # Check the complete product-rule derivative away from element and knot
    # boundaries, where a centred finite difference has an unambiguous limit.
    for left, right in zip(nodes[:-1], nodes[1:]):
        x = float(left + 0.371 * (right - left))
        h = 1e-7 * float(right - left)
        center = eval_c_hide_nn_mfiga_shape_1d(x, nodes, patches)
        plus = eval_c_hide_nn_mfiga_shape_1d(x + h, nodes, patches)
        minus = eval_c_hide_nn_mfiga_shape_1d(x - h, nodes, patches)
        finite_difference = (plus.shape - minus.shape) / (2.0 * h)
        diagnostics["max_gradient_finite_difference_error"] = max(
            diagnostics["max_gradient_finite_difference_error"],
            float(np.max(np.abs(center.gradient - finite_difference))),
        )

    return diagnostics
