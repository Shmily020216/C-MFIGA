"""Method-independent boundary-condition utilities for 1D solvers."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def validate_dirichlet_data(
    system_size: int,
    dirichlet: Mapping[int, float],
    *,
    allowed_dofs=None,
    require_nonempty: bool = True,
) -> dict[int, float]:
    """Validate and normalize prescribed values indexed by global DOF."""

    if system_size < 1:
        raise ValueError("system_size must be positive")
    if not isinstance(dirichlet, Mapping):
        raise TypeError("dirichlet must map global DOFs to prescribed values")
    if require_nonempty and not dirichlet:
        raise ValueError("at least one Dirichlet boundary value is required")

    normalized = {}
    for dof, value in dirichlet.items():
        if not isinstance(dof, (int, np.integer)):
            raise TypeError("Dirichlet DOFs must be integer indices")
        dof = int(dof)
        if dof < 0 or dof >= system_size:
            raise IndexError(
                f"Dirichlet DOF {dof} is outside [0, {system_size - 1}]"
            )
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("Dirichlet values must be finite")
        normalized[dof] = value

    if allowed_dofs is not None:
        allowed = {int(dof) for dof in allowed_dofs}
        unsupported = set(normalized).difference(allowed)
        if unsupported:
            raise ValueError(
                "Dirichlet DOFs are not permitted here: "
                + ", ".join(str(dof) for dof in sorted(unsupported))
            )
    return normalized


def apply_dirichlet(
    stiffness,
    load,
    dirichlet: Mapping[int, float],
):
    """Apply prescribed DOFs by symmetric row/column elimination.

    The input matrix and vector are not modified.  The returned matrix is CSR,
    matching the sparse solve path used by both one- and two-layer solvers.
    """

    if not hasattr(stiffness, "shape") or len(stiffness.shape) != 2:
        raise TypeError("stiffness must be a two-dimensional matrix")
    row_count, column_count = stiffness.shape
    if row_count != column_count:
        raise ValueError("stiffness matrix must be square")

    load = np.asarray(load, dtype=float)
    if load.ndim != 1 or load.size != row_count:
        raise ValueError("load must be a vector matching the system size")
    prescribed = validate_dirichlet_data(row_count, dirichlet)

    constrained_stiffness = stiffness.tolil(copy=True)
    constrained_load = load.copy()
    for dof, value in prescribed.items():
        column = constrained_stiffness[:, dof].toarray().ravel()
        constrained_load -= column * value
        constrained_stiffness[:, dof] = 0.0
        constrained_stiffness[dof, :] = 0.0
        constrained_stiffness[dof, dof] = 1.0
        constrained_load[dof] = value

    return constrained_stiffness.tocsr(), constrained_load
