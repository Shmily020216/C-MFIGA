"""Local one-dimensional MFIGA patch topology and geometry data.

Stage 1 stops at patch construction.  No patch shape functions, FEM blending,
assembly, or boundary-condition operations belong in this module yet.
"""

from dataclasses import dataclass
import numpy as np
from bspline_basis import bspline_basis_all, bspline_derivative_all
from elementary_symmetric_average import reproducing_powers_for_basis
from monomial_vector import active_basis_indices, rk_iga_shape_1d
from open_knot_vector import open_knot_vector


@dataclass(frozen=True)
class OuterFEMMesh1D:
    """Stage-1 uniform linear FEM mesh in physical coordinates."""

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
class MFIGAPatchTopology1D:
    """Pure Stage-1 topology and geometry for one node-centred patch."""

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

    @property
    def node_count(self) -> int:
        return int(self.global_node_ids.size)

    def physical_to_local(self, x):
        """Map physical coordinates to the patch parameter coordinate."""

        return (np.asarray(x, dtype=float) - self.x_min) / self.length

    def local_to_physical(self, xi):
        """Map patch parameter coordinates back to physical coordinates."""

        return self.x_min + self.length * np.asarray(xi, dtype=float)


@dataclass(frozen=True)
class MFIGAPatch1D(MFIGAPatchTopology1D):
    """Later-stage patch data extending the frozen Stage-1 topology."""

    nodal_interpolation_matrix: np.ndarray
    nodal_correction: np.ndarray
    nodal_interpolation_condition_number: float


@dataclass(frozen=True)
class MFIGAPatchShape1D:
    """Second-layer shape data evaluated on one local patch."""

    center_node: int
    x: float
    xi: float
    global_node_ids: np.ndarray
    phi: np.ndarray
    dphi_dx: np.ndarray
    active_local_ids: np.ndarray
    moment_condition_number: float
    mode: str


@dataclass(frozen=True)
class NodalPatchDiagnostics1D:
    """Stage-3 diagnostics for one locally nodal-corrected patch."""

    sampling_matrix: np.ndarray
    interpolation_condition_number: float
    max_identity_error: float
    max_pou_error: float
    max_grad_pou_error: float
    max_linear_reproduction_error: float
    max_linear_gradient_reproduction_error: float


def _validate_patch_inputs(nodes, degree: int, patch_size: int) -> np.ndarray:
    nodes = np.asarray(nodes, dtype=float)

    if nodes.ndim != 1:
        raise ValueError("nodes must be a one-dimensional array")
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
        raise ValueError("patch_size cannot exceed the total number of nodes")

    return nodes


def patch_node_ids_1d(center_node: int, node_count: int, patch_size: int) -> np.ndarray:
    """Return a fixed-size consecutive patch, shifted inward at boundaries."""

    if not 0 <= center_node < node_count:
        raise IndexError("center_node is outside the global node range")

    left_count = patch_size // 2
    start = center_node - left_count
    start = max(0, min(start, node_count - patch_size))

    return np.arange(start, start + patch_size, dtype=int)


def build_uniform_outer_fem_mesh_1d(
    length: float,
    element_count: int,
) -> OuterFEMMesh1D:
    """Build the Stage-1 two-node linear FEM mesh on ``[0, length]``."""

    length = float(length)
    if not np.isfinite(length) or length <= 0.0:
        raise ValueError("length must be a positive finite value")
    if not isinstance(element_count, (int, np.integer)) or element_count < 1:
        raise ValueError("element_count must be a positive integer")

    nodes = np.linspace(0.0, length, element_count + 1, dtype=float)
    left_nodes = np.arange(element_count, dtype=int)
    connectivity = np.column_stack((left_nodes, left_nodes + 1))
    element_lengths = np.diff(nodes)
    return OuterFEMMesh1D(
        nodes=nodes,
        connectivity=connectivity,
        element_lengths=element_lengths,
    )


def build_mfiga_patch_topology_1d(
    nodes,
    degree: int = 2,
    patch_size: int = 5,
) -> tuple[MFIGAPatchTopology1D, ...]:
    """Build only Stage-1 patch topology, geometry, knots, and reproduction data."""

    nodes = _validate_patch_inputs(nodes, degree, patch_size)
    local_num_elems = patch_size - degree
    local_knots = open_knot_vector(local_num_elems, degree)
    reproduction_matrix = np.column_stack(
        [
            reproducing_powers_for_basis(i, degree, local_knots)
            for i in range(patch_size)
        ]
    )
    patches = []

    for center_node in range(nodes.size):
        global_ids = patch_node_ids_1d(center_node, nodes.size, patch_size)
        physical = nodes[global_ids]
        x_min = float(physical[0])
        x_max = float(physical[-1])
        length = x_max - x_min
        local = (physical - x_min) / length
        center_local_index = int(np.flatnonzero(global_ids == center_node)[0])
        patches.append(
            MFIGAPatchTopology1D(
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
            )
        )

    return tuple(patches)


def build_stage1_mfiga_data_1d(
    length: float = 1.0,
    element_count: int = 8,
    degree: int = 2,
    patch_size: int = 5,
) -> tuple[OuterFEMMesh1D, tuple[MFIGAPatchTopology1D, ...]]:
    """Build the complete Stage-1 outer mesh and pure local-patch records."""

    mesh = build_uniform_outer_fem_mesh_1d(length, element_count)
    patches = build_mfiga_patch_topology_1d(
        mesh.nodes, degree=degree, patch_size=patch_size
    )
    return mesh, patches


def build_mfiga_patches_1d(
    nodes,
    degree: int = 2,
    patch_size: int = 5,
) -> tuple[MFIGAPatch1D, ...]:
    """Build one fixed-size local patch for every physical mesh node.

    Patch membership is topological: it is selected by consecutive 1D node
    indices.  Physical distances affect only the stored local coordinates.
    The local open knot vector has exactly ``patch_size`` basis functions.
    """

    topologies = build_mfiga_patch_topology_1d(nodes, degree, patch_size)
    return build_nodal_mfiga_patches_1d(topologies)


def build_nodal_mfiga_patches_1d(
    topologies: tuple[MFIGAPatchTopology1D, ...],
) -> tuple[MFIGAPatch1D, ...]:
    """Add the Stage-3 physical-node interpolation correction to raw patches."""

    if not topologies:
        raise ValueError("at least one Stage-1 patch topology is required")
    patches = []

    for topology in topologies:
        if not isinstance(topology, MFIGAPatchTopology1D):
            raise TypeError("topologies must contain MFIGAPatchTopology1D records")
        nodal_interpolation_matrix = np.vstack(
            [
                bspline_basis_all(xi, topology.degree, topology.knots)
                for xi in topology.local_coordinates
            ]
        )
        nodal_interpolation_condition_number = float(
            np.linalg.cond(nodal_interpolation_matrix)
        )
        if not np.isfinite(nodal_interpolation_condition_number):
            raise np.linalg.LinAlgError(
                f"singular nodal interpolation matrix for patch {topology.center_node}"
            )
        nodal_correction = np.linalg.solve(
            nodal_interpolation_matrix, np.eye(topology.node_count)
        )

        # Give every patch its own arrays so callers cannot accidentally share
        # mutable state between otherwise independent patch records.
        patches.append(
            MFIGAPatch1D(
                center_node=topology.center_node,
                center_local_index=topology.center_local_index,
                global_node_ids=topology.global_node_ids.copy(),
                physical_coordinates=topology.physical_coordinates.copy(),
                local_coordinates=topology.local_coordinates.copy(),
                x_min=topology.x_min,
                x_max=topology.x_max,
                length=topology.length,
                degree=topology.degree,
                knots=topology.knots.copy(),
                reproduction_matrix=topology.reproduction_matrix.copy(),
                nodal_interpolation_matrix=nodal_interpolation_matrix.copy(),
                nodal_correction=nodal_correction.copy(),
                nodal_interpolation_condition_number=(
                    nodal_interpolation_condition_number
                ),
            )
        )

    return tuple(patches)


def eval_mfiga_patch_shape_1d(
    x: float,
    patch: MFIGAPatchTopology1D,
    tolerance: float = 1e-12,
    mode: str = "bspline",
) -> MFIGAPatchShape1D:
    """Evaluate the Stage-2 unit-weight RK-IGA shape on one patch.

    This is the exact B-spline recovery mode: on each nonzero local knot span,
    precisely ``degree + 1`` basis functions are active and all kernel weights
    are one.  The returned derivative is with respect to physical ``x``.
    """

    if mode not in {"bspline", "nodal_corrected"}:
        raise ValueError("mode must be 'bspline' or 'nodal_corrected'")
    if mode == "nodal_corrected" and not isinstance(patch, MFIGAPatch1D):
        raise TypeError(
            "nodal_corrected mode requires later-stage MFIGAPatch1D data"
        )

    x = float(x)
    physical_tolerance = tolerance * max(1.0, patch.length)
    if x < patch.x_min - physical_tolerance or x > patch.x_max + physical_tolerance:
        raise ValueError("evaluation point lies outside the patch domain")

    # Clamp roundoff at the patch endpoints.  The existing RK-IGA evaluator
    # handles xi=1 for values, while its left derivative is obtained by a tiny
    # inward shift to avoid the repeated-knot endpoint convention.
    xi = float(np.clip(patch.physical_to_local(x), 0.0, 1.0))
    xi_eval = xi
    if abs(xi - 1.0) <= tolerance:
        xi_eval = 1.0 - tolerance

    phi, dphi_dxi, active = rk_iga_shape_1d(
        xi_eval, patch.degree, patch.knots
    )
    if xi_eval != xi:
        # Preserve the exact endpoint value/Kronecker property while retaining
        # the physically relevant in-domain left derivative at xi=1.
        phi, _, _ = rk_iga_shape_1d(xi, patch.degree, patch.knots)
    dphi_dx = dphi_dxi / patch.length

    if mode == "nodal_corrected":
        phi = phi @ patch.nodal_correction
        dphi_dx = dphi_dx @ patch.nodal_correction

    active_array = np.asarray(active, dtype=int)
    q_active = patch.reproduction_matrix[:, active_array]
    moment = q_active @ q_active.T
    condition_number = float(np.linalg.cond(moment))

    return MFIGAPatchShape1D(
        center_node=patch.center_node,
        x=x,
        xi=xi,
        global_node_ids=patch.global_node_ids.copy(),
        phi=phi,
        dphi_dx=dphi_dx,
        active_local_ids=active_array,
        moment_condition_number=condition_number,
        mode=mode,
    )


def eval_raw_mfiga_patch_shape_1d(
    x: float,
    patch: MFIGAPatchTopology1D,
    tolerance: float = 1e-12,
) -> MFIGAPatchShape1D:
    """Evaluate only the uncorrected Stage-2 local RK-IGA/B-spline basis."""

    return eval_mfiga_patch_shape_1d(
        x,
        patch,
        tolerance=tolerance,
        mode="bspline",
    )


def eval_nodal_mfiga_patch_shape_1d(
    x: float,
    patch: MFIGAPatch1D,
    tolerance: float = 1e-12,
) -> MFIGAPatchShape1D:
    """Evaluate the Stage-3 physical-node interpolatory local patch basis."""

    return eval_mfiga_patch_shape_1d(
        x,
        patch,
        tolerance=tolerance,
        mode="nodal_corrected",
    )


def diagnose_nodal_mfiga_patch_1d(
    patch: MFIGAPatch1D,
    sample_count: int = 101,
) -> NodalPatchDiagnostics1D:
    """Check local Kronecker interpolation and physical linear reproduction."""

    if sample_count < 2:
        raise ValueError("sample_count must be >= 2")

    sampling = np.vstack(
        [
            eval_nodal_mfiga_patch_shape_1d(x_j, patch).phi
            for x_j in patch.physical_coordinates
        ]
    )
    identity = np.eye(patch.node_count)
    max_pou_error = 0.0
    max_grad_pou_error = 0.0
    max_linear_reproduction_error = 0.0
    max_linear_gradient_reproduction_error = 0.0

    for x in np.linspace(patch.x_min, patch.x_max, sample_count):
        shape = eval_nodal_mfiga_patch_shape_1d(float(x), patch)
        max_pou_error = max(max_pou_error, abs(np.sum(shape.phi) - 1.0))
        max_grad_pou_error = max(
            max_grad_pou_error, abs(np.sum(shape.dphi_dx))
        )
        max_linear_reproduction_error = max(
            max_linear_reproduction_error,
            abs(shape.phi @ patch.physical_coordinates - x),
        )
        max_linear_gradient_reproduction_error = max(
            max_linear_gradient_reproduction_error,
            abs(shape.dphi_dx @ patch.physical_coordinates - 1.0),
        )

    return NodalPatchDiagnostics1D(
        sampling_matrix=sampling,
        interpolation_condition_number=(
            patch.nodal_interpolation_condition_number
        ),
        max_identity_error=float(np.max(np.abs(sampling - identity))),
        max_pou_error=float(max_pou_error),
        max_grad_pou_error=float(max_grad_pou_error),
        max_linear_reproduction_error=float(max_linear_reproduction_error),
        max_linear_gradient_reproduction_error=float(
            max_linear_gradient_reproduction_error
        ),
    )


def diagnose_mfiga_patch_shape_1d(
    patch: MFIGAPatchTopology1D,
    sample_count: int = 101,
) -> dict[str, float]:
    """Return Stage-2 PoU, reproduction, and conditioning diagnostics."""

    if sample_count < 2:
        raise ValueError("sample_count must be >= 2")

    max_pou_error = 0.0
    max_grad_pou_error = 0.0
    max_reproduction_error = 0.0
    max_grad_reproduction_error = 0.0
    max_bspline_basis_error = 0.0
    max_bspline_gradient_error = 0.0
    max_condition_number = 0.0

    for xi in np.linspace(0.0, 1.0, sample_count):
        x = float(patch.local_to_physical(xi))
        shape = eval_raw_mfiga_patch_shape_1d(x, patch)

        reference_basis = bspline_basis_all(xi, patch.degree, patch.knots)
        derivative_xi = 1.0 - 1e-12 if abs(xi - 1.0) <= 1e-12 else xi
        reference_gradient = (
            bspline_derivative_all(derivative_xi, patch.degree, patch.knots)
            / patch.length
        )
        max_bspline_basis_error = max(
            max_bspline_basis_error,
            float(np.max(np.abs(shape.phi - reference_basis))),
        )
        max_bspline_gradient_error = max(
            max_bspline_gradient_error,
            float(np.max(np.abs(shape.dphi_dx - reference_gradient))),
        )

        max_pou_error = max(max_pou_error, abs(np.sum(shape.phi) - 1.0))
        max_grad_pou_error = max(
            max_grad_pou_error, abs(np.sum(shape.dphi_dx))
        )

        # Marsden reproduction coordinates are stored row-wise in Q.  They
        # belong to B-spline control bases and are intentionally not replaced
        # here by the original mesh-node coordinates.
        for order in range(1, patch.degree + 1):
            reproduced = shape.phi @ patch.reproduction_matrix[order]
            target = shape.xi ** order
            max_reproduction_error = max(
                max_reproduction_error, abs(reproduced - target)
            )

            reproduced_grad_x = (
                shape.dphi_dx @ patch.reproduction_matrix[order]
            )
            target_grad_x = (
                order * shape.xi ** (order - 1) / patch.length
            )
            max_grad_reproduction_error = max(
                max_grad_reproduction_error,
                abs(reproduced_grad_x - target_grad_x),
            )

        max_condition_number = max(
            max_condition_number, shape.moment_condition_number
        )

    return {
        "max_pou_error": max_pou_error,
        "max_grad_pou_error": max_grad_pou_error,
        "max_reproduction_error": max_reproduction_error,
        "max_grad_reproduction_error": max_grad_reproduction_error,
        "max_bspline_basis_error": max_bspline_basis_error,
        "max_bspline_gradient_error": max_bspline_gradient_error,
        "max_moment_condition_number": max_condition_number,
    }
