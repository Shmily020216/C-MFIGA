"""Boundary diagnostics and guarded strong Dirichlet enforcement."""

from dataclasses import dataclass

import numpy as np

from Bar1D import apply_dirichlet
from c_hide_nn_mfiga import eval_c_hide_nn_mfiga_shape_1d
from mfiga_patch import MFIGAPatch1D


@dataclass(frozen=True)
class BoundaryDiagnostics1D:
    sampling_matrix: np.ndarray
    sampling_condition_number: float
    max_identity_error: float
    left_delta_error: float
    right_delta_error: float


def build_enhanced_sampling_matrix_1d(
    nodes,
    patches: tuple[MFIGAPatch1D, ...],
) -> np.ndarray:
    """Build G_JI = N_til_I(x_J) at all original physical mesh nodes."""

    nodes = np.asarray(nodes, dtype=float)
    return np.vstack(
        [
            eval_c_hide_nn_mfiga_shape_1d(x_j, nodes, patches).shape
            for x_j in nodes
        ]
    )


def diagnose_enhanced_boundary_1d(
    nodes,
    patches: tuple[MFIGAPatch1D, ...],
) -> BoundaryDiagnostics1D:
    """Measure global nodal interpolation and endpoint delta behavior."""

    nodes = np.asarray(nodes, dtype=float)
    sampling = build_enhanced_sampling_matrix_1d(nodes, patches)
    identity = np.eye(nodes.size)
    return BoundaryDiagnostics1D(
        sampling_matrix=sampling,
        sampling_condition_number=float(np.linalg.cond(sampling)),
        max_identity_error=float(np.max(np.abs(sampling - identity))),
        left_delta_error=float(np.max(np.abs(sampling[0] - identity[0]))),
        right_delta_error=float(np.max(np.abs(sampling[-1] - identity[-1]))),
    )


def validate_endpoint_dirichlet_dofs_1d(
    nodes,
    patches: tuple[MFIGAPatch1D, ...],
    dirichlet: dict[int, float],
    tolerance: float = 1e-9,
) -> BoundaryDiagnostics1D:
    """Reject strong nodal BCs unless requested endpoint rows are cardinal."""

    nodes = np.asarray(nodes, dtype=float)
    allowed = {0, nodes.size - 1}
    requested = set(dirichlet)
    if not requested:
        raise ValueError("at least one Dirichlet boundary value is required")
    if not requested.issubset(allowed):
        raise ValueError("Stage-5 strong Dirichlet DOFs must be mesh endpoints")
    if not all(np.isfinite(value) for value in dirichlet.values()):
        raise ValueError("Dirichlet values must be finite")

    diagnostics = diagnose_enhanced_boundary_1d(nodes, patches)
    if 0 in requested and diagnostics.left_delta_error > tolerance:
        raise ValueError(
            "left endpoint basis is not nodal; use a weak/constraint boundary method"
        )
    if nodes.size - 1 in requested and diagnostics.right_delta_error > tolerance:
        raise ValueError(
            "right endpoint basis is not nodal; use a weak/constraint boundary method"
        )
    return diagnostics


def apply_checked_dirichlet_1d(
    stiffness,
    load,
    nodes,
    patches: tuple[MFIGAPatch1D, ...],
    dirichlet: dict[int, float],
    tolerance: float = 1e-9,
):
    """Validate endpoint interpolation, then apply row/column elimination."""

    diagnostics = validate_endpoint_dirichlet_dofs_1d(
        nodes, patches, dirichlet, tolerance=tolerance
    )
    stiffness_bc, load_bc = apply_dirichlet(stiffness, load, dirichlet)
    return stiffness_bc, load_bc, diagnostics


def evaluate_endpoint_values_1d(
    nodes,
    patches: tuple[MFIGAPatch1D, ...],
    coefficients,
) -> dict[int, float]:
    """Evaluate the represented physical field at both domain endpoints."""

    nodes = np.asarray(nodes, dtype=float)
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.shape != nodes.shape:
        raise ValueError("coefficients must have one value per physical node")
    return {
        0: float(
            eval_c_hide_nn_mfiga_shape_1d(nodes[0], nodes, patches).shape
            @ coefficients
        ),
        nodes.size - 1: float(
            eval_c_hide_nn_mfiga_shape_1d(nodes[-1], nodes, patches).shape
            @ coefficients
        ),
    }
