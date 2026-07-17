"""Weak-form Galerkin assembly for the Stage-3 FEM/MFIGA basis."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from c_hide_nn_mfiga import eval_c_hide_nn_mfiga_shape_1d
from c_hide_nn_mfiga_boundary import apply_checked_dirichlet_1d
from mfiga_patch import MFIGAPatch1D, build_mfiga_patches_1d
from Bar_problem import BarProblem1D


@dataclass(frozen=True)
class CHiDeNNMFIGAGalerkinResult1D:
    nodes: np.ndarray
    patches: tuple[MFIGAPatch1D, ...]
    stiffness: object
    load: np.ndarray
    coefficients: np.ndarray
    boundary_diagnostics: object


def element_integration_subintervals_1d(
    element_index: int,
    nodes,
    patches: tuple[MFIGAPatch1D, ...],
    tolerance: float = 1e-14,
) -> tuple[tuple[float, float], ...]:
    """Split an FEM element at knot breaks of both active outer patches."""

    nodes = np.asarray(nodes, dtype=float)
    x_left = float(nodes[element_index])
    x_right = float(nodes[element_index + 1])
    breaks = [x_left, x_right]

    for outer_node in (element_index, element_index + 1):
        patch = patches[outer_node]
        for xi in np.unique(patch.knots):
            x_break = float(patch.local_to_physical(xi))
            if x_left + tolerance < x_break < x_right - tolerance:
                breaks.append(x_break)

    breaks = np.array(sorted(set(breaks)), dtype=float)
    return tuple(
        (float(a), float(b))
        for a, b in zip(breaks[:-1], breaks[1:])
        if b - a > tolerance
    )


def assemble_c_hide_nn_mfiga_poisson_1d(
    nodes,
    patches: tuple[MFIGAPatch1D, ...],
    source: Callable[[float], float],
    quad_order: int = 6,
    axial_rigidity: float = 1.0,
    right_traction: float = 0.0,
):
    """Assemble K_ij=int N_i,x N_j,x dx and F_i=int N_i f dx."""

    nodes = np.asarray(nodes, dtype=float)
    if quad_order < 1:
        raise ValueError("quad_order must be >= 1")
    if axial_rigidity <= 0.0:
        raise ValueError("axial_rigidity must be positive")
    if len(patches) != nodes.size:
        raise ValueError("there must be one patch for every physical node")

    stiffness = lil_matrix((nodes.size, nodes.size), dtype=float)
    load = np.zeros(nodes.size, dtype=float)
    gauss_points, gauss_weights = np.polynomial.legendre.leggauss(quad_order)

    for element in range(nodes.size - 1):
        for x_left, x_right in element_integration_subintervals_1d(
            element, nodes, patches
        ):
            jacobian = 0.5 * (x_right - x_left)
            midpoint = 0.5 * (x_left + x_right)
            for point, weight in zip(gauss_points, gauss_weights):
                x = midpoint + jacobian * point
                physical_weight = jacobian * weight
                enhanced = eval_c_hide_nn_mfiga_shape_1d(x, nodes, patches)
                active = np.flatnonzero(
                    (np.abs(enhanced.shape) > 1e-14)
                    | (np.abs(enhanced.gradient) > 1e-14)
                )

                load[active] += (
                    enhanced.shape[active] * source(x) * physical_weight
                )
                local_stiffness = axial_rigidity * np.outer(
                    enhanced.gradient[active], enhanced.gradient[active]
                ) * physical_weight
                for local_i, global_i in enumerate(active):
                    stiffness[global_i, active] += local_stiffness[local_i]

    load[-1] += right_traction
    return stiffness.tocsr(), load


def solve_c_hide_nn_mfiga_poisson_1d(
    nodes,
    source: Callable[[float], float],
    dirichlet: dict[int, float],
    degree: int = 2,
    patch_size: int = 5,
    quad_order: int = 6,
    problem: BarProblem1D = None,
) -> CHiDeNNMFIGAGalerkinResult1D:
    """Build patches, assemble the weak form, impose nodal BCs, and solve."""

    nodes = np.asarray(nodes, dtype=float)
    problem = problem or BarProblem1D(Length=float(nodes[-1] - nodes[0]))
    patches = build_mfiga_patches_1d(
        nodes, degree=degree, patch_size=patch_size
    )
    stiffness, load = assemble_c_hide_nn_mfiga_poisson_1d(
        nodes, patches, source, quad_order=quad_order,
        axial_rigidity=problem.Axial_Rigidity,
        right_traction=problem.Right_traction,
    )
    stiffness_bc, load_bc, boundary_diagnostics = apply_checked_dirichlet_1d(
        stiffness, load, nodes, patches, dirichlet
    )
    coefficients = spsolve(stiffness_bc, load_bc)

    return CHiDeNNMFIGAGalerkinResult1D(
        nodes=nodes.copy(),
        patches=patches,
        stiffness=stiffness,
        load=load,
        coefficients=np.asarray(coefficients, dtype=float),
        boundary_diagnostics=boundary_diagnostics,
    )


def compute_c_hide_nn_mfiga_errors_1d(
    result: CHiDeNNMFIGAGalerkinResult1D,
    exact: Callable[[float], float],
    exact_gradient: Callable[[float], float],
    quad_order: int = 8,
) -> tuple[float, float]:
    """Compute relative L2 and H1-seminorm errors with split quadrature."""

    points, weights = np.polynomial.legendre.leggauss(quad_order)
    error_l2 = error_h1 = norm_l2 = norm_h1 = 0.0

    for element in range(result.nodes.size - 1):
        for x_left, x_right in element_integration_subintervals_1d(
            element, result.nodes, result.patches
        ):
            jacobian = 0.5 * (x_right - x_left)
            midpoint = 0.5 * (x_left + x_right)
            for point, weight in zip(points, weights):
                x = midpoint + jacobian * point
                physical_weight = jacobian * weight
                enhanced = eval_c_hide_nn_mfiga_shape_1d(
                    x, result.nodes, result.patches
                )
                numerical = enhanced.shape @ result.coefficients
                numerical_gradient = enhanced.gradient @ result.coefficients
                exact_value = exact(x)
                exact_gradient_value = exact_gradient(x)

                error_l2 += (numerical - exact_value) ** 2 * physical_weight
                error_h1 += (
                    numerical_gradient - exact_gradient_value
                ) ** 2 * physical_weight
                norm_l2 += exact_value ** 2 * physical_weight
                norm_h1 += exact_gradient_value ** 2 * physical_weight

    return (
        float(np.sqrt(error_l2 / norm_l2)),
        float(np.sqrt(error_h1 / norm_h1)),
    )
