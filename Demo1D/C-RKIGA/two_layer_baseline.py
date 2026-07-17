"""Frozen numerical reference for the current two-layer RKIGA bar solver."""

from dataclasses import dataclass

import numpy as np

from bar_problem import BarProblem1D
from c_hide_nn_mfiga_boundary import evaluate_endpoint_values_1d
from c_hide_nn_mfiga_galerkin import (
    compute_c_hide_nn_mfiga_errors_1d,
    solve_c_hide_nn_mfiga_poisson_1d,
)


BASELINE_ELEMENT_COUNT = 8
BASELINE_DEGREE = 2
BASELINE_PATCH_SIZE = 5
BASELINE_QUAD_ORDER = 8
BASELINE_PROBLEM = BarProblem1D(
    Length=1.0,
    Modulus=1.0,
    Area=1.0,
    Body_force=1.0,
    Left_displacement=0.0,
    Right_traction=0.0,
)

REFERENCE_NODES = np.array(
    [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
    dtype=float,
)
REFERENCE_COEFFICIENTS = np.array(
    [
        0.0,
        0.11718750000000147,
        0.21875000000000244,
        0.30468750000000355,
        0.37500000000000455,
        0.42968750000000505,
        0.4687500000000051,
        0.4921875000000047,
        0.5000000000000061,
    ],
    dtype=float,
)
REFERENCE_LOAD = np.array(
    [
        0.04628251763668447,
        0.14759700176366722,
        0.11805555555555661,
        0.12555114638447953,
        0.12502755731922405,
        0.12555114638447928,
        0.11805555555555734,
        0.14759700176366694,
        0.04628251763668483,
    ],
    dtype=float,
)
REFERENCE_RELATIVE_L2 = 1.1845828204929244e-14
REFERENCE_RELATIVE_H1 = 1.1629856770440445e-14


@dataclass(frozen=True)
class TwoLayerBaselineResult:
    nodes: np.ndarray
    coefficients: np.ndarray
    load: np.ndarray
    relative_l2: float
    relative_h1: float
    sampling_condition_number: float
    sampling_identity_error: float
    left_value: float
    right_value: float
    stiffness_symmetry_error: float
    rigid_mode_residual: float
    total_discrete_load: float


def run_two_layer_baseline() -> TwoLayerBaselineResult:
    """Run the unchanged eight-element two-layer reference calculation."""

    problem = BASELINE_PROBLEM
    nodes = np.linspace(0.0, problem.Length, BASELINE_ELEMENT_COUNT + 1)
    solution = solve_c_hide_nn_mfiga_poisson_1d(
        nodes,
        source=problem.distributed_load,
        dirichlet={0: problem.Left_displacement},
        degree=BASELINE_DEGREE,
        patch_size=BASELINE_PATCH_SIZE,
        quad_order=BASELINE_QUAD_ORDER,
        problem=problem,
    )
    relative_l2, relative_h1 = compute_c_hide_nn_mfiga_errors_1d(
        solution,
        exact=problem.exact_displacement,
        exact_gradient=problem.exact_strain,
        quad_order=12,
    )
    endpoint_values = evaluate_endpoint_values_1d(
        solution.nodes, solution.patches, solution.coefficients
    )
    stiffness_difference = solution.stiffness - solution.stiffness.T
    stiffness_symmetry_error = float(
        np.max(np.abs(stiffness_difference.toarray()))
    )
    rigid_mode_residual = float(
        np.max(
            np.abs(
                solution.stiffness
                @ np.ones(solution.nodes.size, dtype=float)
            )
        )
    )

    return TwoLayerBaselineResult(
        nodes=solution.nodes.copy(),
        coefficients=solution.coefficients.copy(),
        load=solution.load.copy(),
        relative_l2=float(relative_l2),
        relative_h1=float(relative_h1),
        sampling_condition_number=float(
            solution.boundary_diagnostics.sampling_condition_number
        ),
        sampling_identity_error=float(
            solution.boundary_diagnostics.max_identity_error
        ),
        left_value=float(endpoint_values[0]),
        right_value=float(endpoint_values[solution.nodes.size - 1]),
        stiffness_symmetry_error=stiffness_symmetry_error,
        rigid_mode_residual=rigid_mode_residual,
        total_discrete_load=float(np.sum(solution.load)),
    )


def verify_two_layer_baseline() -> TwoLayerBaselineResult:
    """Fail immediately if the current two-layer solver drifts from Stage 2."""

    result = run_two_layer_baseline()
    np.testing.assert_array_equal(result.nodes, REFERENCE_NODES)
    np.testing.assert_allclose(
        result.coefficients,
        REFERENCE_COEFFICIENTS,
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.load,
        REFERENCE_LOAD,
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [result.relative_l2, result.relative_h1],
        [REFERENCE_RELATIVE_L2, REFERENCE_RELATIVE_H1],
        rtol=0.0,
        atol=5e-13,
    )
    if result.sampling_identity_error >= 1e-10:
        raise AssertionError("two-layer sampling matrix lost nodal identity")
    if abs(result.sampling_condition_number - 1.0) >= 1e-10:
        raise AssertionError("two-layer sampling matrix condition number drifted")
    if result.stiffness_symmetry_error >= 1e-12:
        raise AssertionError("two-layer stiffness matrix lost symmetry")
    if result.rigid_mode_residual >= 1e-11:
        raise AssertionError("unconstrained stiffness lost its constant null mode")
    np.testing.assert_allclose(
        [result.left_value, result.right_value, result.total_discrete_load],
        [0.0, 0.5, 1.0],
        rtol=0.0,
        atol=1e-11,
    )
    return result


if __name__ == "__main__":
    baseline = verify_two_layer_baseline()
    print("Two-layer RKIGA baseline: PASS")
    print(f"elements                  : {BASELINE_ELEMENT_COUNT}")
    print(f"global DOFs               : {baseline.nodes.size}")
    print(f"inner degree              : {BASELINE_DEGREE}")
    print(f"patch size                : {BASELINE_PATCH_SIZE}")
    print(f"quadrature order          : {BASELINE_QUAD_ORDER}")
    print(f"relative L2               : {baseline.relative_l2:.16e}")
    print(f"relative H1-semi          : {baseline.relative_h1:.16e}")
    print(f"sampling identity error   : {baseline.sampling_identity_error:.16e}")
    print(f"stiffness symmetry error  : {baseline.stiffness_symmetry_error:.16e}")
    print(f"rigid-mode residual       : {baseline.rigid_mode_residual:.16e}")
    print(f"endpoint values           : ({baseline.left_value:.16e}, {baseline.right_value:.16e})")
