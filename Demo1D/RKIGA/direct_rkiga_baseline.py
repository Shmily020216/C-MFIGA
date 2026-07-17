"""Frozen reference for the uniformly loaded bar used by C_HiDeNN_Original.

This module deliberately contains no alternative patch or C-HiDeNN logic.  It
provides a named entry point and reference data so later implementations can be
developed alongside the original direct method without silently changing it.
"""

from dataclasses import dataclass
import numpy as np

from Bar1D import (
    compute_errors,
    compute_strong_collocation_residual,
    solve_poisson_1d,
)


@dataclass(frozen=True)
class DirectRKIGABaselineResult:
    form: str
    degree: int
    num_elems: int
    length: float
    knots: np.ndarray
    coefficients: np.ndarray
    relative_l2: float
    relative_h1: float
    strong_residual_inf: float | None


# The direct B-spline coefficients are control values, not physical nodal values.
BASELINE_DEGREE = 2
BASELINE_NUM_ELEMS = 8
BASELINE_LENGTH = 1.0

REFERENCE_KNOTS = np.array(
    [0.0, 0.0, 0.0, 0.125, 0.25, 0.375, 0.5, 0.625,
     0.75, 0.875, 1.0, 1.0, 1.0],
    dtype=float,
)

REFERENCE = {
    "strong": {
        "coefficients": np.array(
            [0.0, 0.0625, 0.171875, 0.265625, 0.34375,
             0.40625, 0.453125, 0.484375, 0.5, 0.5],
            dtype=float,
        ),
        "relative_l2": 3.437752432545461e-13,
        "relative_h1": 4.241165960830486e-13,
        "strong_residual_inf": 1.4210854715202004e-14,
    },
    "weak": {
        "coefficients": np.array(
            [0.0, 0.0625, 0.171875, 0.265625, 0.34375,
             0.40625, 0.453125, 0.484375, 0.5, 0.5],
            dtype=float,
        ),
        "relative_l2": 2.0609115646055935e-14,
        "relative_h1": 1.7137232525607075e-13,
        "strong_residual_inf": None,
    },
}


def run_direct_rkiga_baseline(form: str = "weak") -> DirectRKIGABaselineResult:
    """Run the unchanged direct RK-IGA solver for the frozen Stage-0 case."""

    if form not in REFERENCE:
        raise ValueError("form must be 'strong' or 'weak'")

    knots, coefficients = solve_poisson_1d(
        degree=BASELINE_DEGREE,
        num_elems=BASELINE_NUM_ELEMS,
        L=BASELINE_LENGTH,
        form=form,
    )
    relative_l2, relative_h1 = compute_errors(
        BASELINE_DEGREE, knots, coefficients, L=BASELINE_LENGTH
    )
    residual = None
    if form == "strong":
        residual = compute_strong_collocation_residual(
            BASELINE_DEGREE, knots, coefficients, L=BASELINE_LENGTH
        )

    return DirectRKIGABaselineResult(
        form=form,
        degree=BASELINE_DEGREE,
        num_elems=BASELINE_NUM_ELEMS,
        length=BASELINE_LENGTH,
        knots=knots,
        coefficients=coefficients,
        relative_l2=float(relative_l2),
        relative_h1=float(relative_h1),
        strong_residual_inf=residual,
    )
