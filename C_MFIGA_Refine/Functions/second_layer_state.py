"""Independent second-layer state for one-dimensional C-MFIGA.

The initial state deliberately contains no refinement.  Its second-layer
nodes and patch topology reproduce the current C-MFIGA implementation exactly,
while keeping the data separate from the outer FEM mesh so later refinement
does not need to mutate ``outer_coordinates`` or ``outer_elements``.
"""

from dataclasses import dataclass

import numpy as np

from .C_MFIGA import build_mfiga_patch


PatchData1D = tuple[
    np.ndarray,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]


@dataclass(frozen=True)
class SecondLayerState1D:
    """Unrefined C-MFIGA second-layer nodes, DOFs, and local patches.

    ``nodes`` contains physical coordinates and therefore also defines the
    global second-layer DOF numbering.  The outer FEM mesh is intentionally
    not stored in this class.
    """

    degree: int
    nodes: np.ndarray
    patch_domains: tuple[tuple[float, float], ...]
    patch_dof_ids: tuple[np.ndarray, ...]
    patch_data: tuple[PatchData1D, ...]
    element_dof_ids: tuple[np.ndarray, ...]
    element_breaks: tuple[tuple[float, ...], ...]
    refinement_points: np.ndarray

    @property
    def dof_count(self):
        """Number of independent second-layer solution DOFs."""
        return int(self.nodes.size)


def _validate_outer_mesh(outer_coordinates, outer_elements, indices, indptr,
                         degree):
    coordinates = np.asarray(outer_coordinates, dtype=np.float64)
    if coordinates.ndim == 1:
        coordinates = coordinates[:, None]
    if coordinates.ndim != 2 or coordinates.shape[1] != 1:
        raise ValueError("SecondLayerState1D requires one-dimensional coordinates")
    if coordinates.shape[0] < 2 or np.any(np.diff(coordinates[:, 0]) <= 0.0):
        raise ValueError("outer coordinates must be strictly increasing")

    elements = np.asarray(outer_elements, dtype=np.int32)
    if elements.ndim != 2 or elements.shape[1] != 2:
        raise ValueError("SecondLayerState1D requires two-node outer elements")
    if elements.size and (elements.min() < 0 or elements.max() >= len(coordinates)):
        raise ValueError("outer element contains an invalid node id")

    graph_indices = np.asarray(indices, dtype=np.int32)
    graph_indptr = np.asarray(indptr, dtype=np.int32)
    if graph_indptr.shape != (len(coordinates) + 1,):
        raise ValueError("indptr must contain one row pointer per outer node")
    if graph_indptr[0] != 0 or graph_indptr[-1] != graph_indices.size:
        raise ValueError("indices and indptr do not define a valid adjacency graph")
    if np.any(np.diff(graph_indptr) < 0):
        raise ValueError("indptr must be nondecreasing")
    if graph_indices.size and (
        graph_indices.min() < 0 or graph_indices.max() >= len(coordinates)
    ):
        raise ValueError("adjacency graph contains an invalid outer node id")

    degree = int(degree)
    if degree < 0:
        raise ValueError("degree must be nonnegative")
    return coordinates, elements, graph_indices, graph_indptr, degree


def _physical_knot_breaks(patch_data):
    patch_coordinates, patch_length, knots, _, _ = patch_data
    x_start = float(patch_coordinates[0])
    return np.asarray(
        x_start + patch_length * np.unique(knots),
        dtype=np.float64,
    )


def _build_patch_dof_ids(nodes, patch_domains, degree, tolerance):
    patch_dof_ids = []
    for outer_id, (x_left, x_right) in enumerate(patch_domains):
        dof_ids = np.flatnonzero(
            (nodes >= x_left - tolerance)
            & (nodes <= x_right + tolerance)
        ).astype(np.int32, copy=False)
        if dof_ids.size < degree + 1:
            raise ValueError(
                f"outer patch {outer_id} has {dof_ids.size} nodes, "
                f"but degree {degree} requires at least {degree + 1}"
            )
        patch_dof_ids.append(dof_ids)
    return tuple(patch_dof_ids)


def _build_patch_data(nodes, patch_dof_ids, degree):
    patch_data = []
    for dof_ids in patch_dof_ids:
        patch_data.append(build_mfiga_patch(nodes[dof_ids], degree))
    return tuple(patch_data)


def _build_element_data(coordinates, elements, patch_dof_ids, patch_data,
                        tolerance, previous_breaks=None,
                        rebuilt_patch_ids=None):
    element_dof_ids = []
    element_breaks = []
    rebuilt_patch_ids = (
        None if rebuilt_patch_ids is None
        else set(int(i) for i in rebuilt_patch_ids)
    )
    for element_id, element in enumerate(elements):
        active = np.unique(np.concatenate([
            patch_dof_ids[int(outer_id)] for outer_id in element
        ])).astype(np.int32, copy=False)
        element_dof_ids.append(active)

        if (
            previous_breaks is not None
            and rebuilt_patch_ids is not None
            and rebuilt_patch_ids.isdisjoint(int(i) for i in element)
        ):
            element_breaks.append(previous_breaks[element_id])
            continue

        x_left, x_right = coordinates[element, 0]
        breaks = [float(x_left), float(x_right)]
        for outer_id in element:
            local_breaks = _physical_knot_breaks(patch_data[int(outer_id)])
            breaks.extend(local_breaks.tolist())
        clipped = sorted({
            float(x) for x in breaks
            if x_left - tolerance <= x <= x_right + tolerance
        })
        element_breaks.append(tuple(clipped))
    return tuple(element_dof_ids), tuple(element_breaks)


def initialize_second_layer(outer_coordinates, outer_elements, indices,
                            indptr, degree, tolerance=1.0e-12):
    """Build an independent, unrefined state matching today's C-MFIGA basis.

    At initialization, second-layer node ``I`` is colocated with outer node
    ``I`` and every second-layer patch uses the same graph IDs as the existing
    implementation.  Copies are used throughout so modifying the returned
    state cannot mutate the supplied outer mesh arrays.
    """
    (
        coordinates,
        elements,
        graph_indices,
        graph_indptr,
        degree,
    ) = _validate_outer_mesh(
        outer_coordinates, outer_elements, indices, indptr, degree
    )

    tolerance = float(tolerance)
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")

    nodes = np.array(coordinates[:, 0], dtype=np.float64, copy=True)
    patch_domains = []
    for outer_id in range(len(coordinates)):
        outer_patch_ids = np.sort(np.array(
            graph_indices[graph_indptr[outer_id]:graph_indptr[outer_id + 1]],
            dtype=np.int32,
            copy=True,
        ))
        if outer_patch_ids.size == 0:
            raise ValueError(f"outer patch {outer_id} is empty")
        patch_domains.append((
            float(nodes[outer_patch_ids[0]]),
            float(nodes[outer_patch_ids[-1]]),
        ))

    patch_domains = tuple(patch_domains)
    patch_dof_ids = _build_patch_dof_ids(
        nodes, patch_domains, degree, tolerance
    )
    patch_data = _build_patch_data(nodes, patch_dof_ids, degree)
    element_dof_ids, element_breaks = _build_element_data(
        coordinates, elements, patch_dof_ids, patch_data, tolerance
    )

    return SecondLayerState1D(
        degree=degree,
        nodes=nodes,
        patch_domains=patch_domains,
        patch_dof_ids=patch_dof_ids,
        patch_data=patch_data,
        element_dof_ids=element_dof_ids,
        element_breaks=element_breaks,
        refinement_points=np.empty(0, dtype=np.float64),
    )


def refine_second_layer(state, physical_x, outer_coordinates, outer_elements,
                        tolerance=1.0e-12, rebuild_all=False):
    """Insert one physical node and rebuild only affected local patches.

    This operation never mutates the supplied state or outer mesh.  All patch
    DOF IDs are rebuilt because inserting into the sorted global node array can
    shift IDs even for patches whose physical coordinates are unchanged.  Set
    ``rebuild_all=True`` to retain the earlier full-rebuild reference path.
    """
    if not isinstance(state, SecondLayerState1D):
        raise TypeError("state must be a SecondLayerState1D")
    tolerance = float(tolerance)
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")

    coordinates = np.asarray(outer_coordinates, dtype=np.float64)
    if coordinates.ndim == 1:
        coordinates = coordinates[:, None]
    elements = np.asarray(outer_elements, dtype=np.int32)
    if coordinates.ndim != 2 or coordinates.shape[1] != 1:
        raise ValueError("only one-dimensional outer coordinates are supported")
    if elements.ndim != 2 or elements.shape[1] != 2:
        raise ValueError("only two-node outer elements are supported")
    if len(state.patch_domains) != len(coordinates):
        raise ValueError("second-layer patch count does not match the outer mesh")

    physical_x = float(physical_x)
    domain_left = float(coordinates[0, 0])
    domain_right = float(coordinates[-1, 0])
    if not domain_left + tolerance < physical_x < domain_right - tolerance:
        raise ValueError("refinement point must lie strictly inside the domain")
    if np.any(np.abs(state.nodes - physical_x) <= tolerance):
        raise ValueError("refinement point already exists in the second layer")

    nodes = np.sort(np.append(state.nodes, physical_x)).astype(
        np.float64, copy=False
    )
    patch_dof_ids = _build_patch_dof_ids(
        nodes, state.patch_domains, state.degree, tolerance
    )
    physically_affected = tuple(
        outer_id
        for outer_id, (x_left, x_right) in enumerate(state.patch_domains)
        if x_left - tolerance <= physical_x <= x_right + tolerance
    )
    rebuilt_patch_ids = (
        tuple(range(len(state.patch_domains)))
        if rebuild_all else physically_affected
    )
    rebuilt_patch_id_set = set(rebuilt_patch_ids)
    patch_data = []
    for outer_id, dof_ids in enumerate(patch_dof_ids):
        if outer_id in rebuilt_patch_id_set:
            patch_data.append(build_mfiga_patch(nodes[dof_ids], state.degree))
            continue

        old_coordinates = state.nodes[state.patch_dof_ids[outer_id]]
        new_coordinates = nodes[dof_ids]
        if not np.allclose(
            old_coordinates, new_coordinates, rtol=0.0, atol=tolerance
        ):
            raise RuntimeError(
                f"unaffected patch {outer_id} changed physical coordinates"
            )
        patch_data.append(state.patch_data[outer_id])
    patch_data = tuple(patch_data)
    element_dof_ids, element_breaks = _build_element_data(
        coordinates,
        elements,
        patch_dof_ids,
        patch_data,
        tolerance,
        previous_breaks=state.element_breaks,
        rebuilt_patch_ids=rebuilt_patch_ids,
    )
    refinement_points = np.sort(np.append(
        state.refinement_points, physical_x
    )).astype(np.float64, copy=False)

    return SecondLayerState1D(
        degree=state.degree,
        nodes=nodes,
        patch_domains=state.patch_domains,
        patch_dof_ids=patch_dof_ids,
        patch_data=patch_data,
        element_dof_ids=element_dof_ids,
        element_breaks=element_breaks,
        refinement_points=refinement_points,
    )
