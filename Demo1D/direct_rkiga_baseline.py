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
from Bar_problem import BarProblem1D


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
BASELINE_PROBLEM = BarProblem1D(
    Length=BASELINE_LENGTH,
    Modulus=1.0,
    Area=1.0,
    Body_force=1.0,
    Left_displacement=0.0,
    Right_traction=0.0,
)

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
        "relative_l2": 2.2770793870504269e-14,
        "relative_h1": 1.7264162765013266e-13,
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
        problem=BASELINE_PROBLEM,
    )
    relative_l2, relative_h1 = compute_errors(
        BASELINE_DEGREE,
        knots,
        coefficients,
        L=BASELINE_LENGTH,
        problem=BASELINE_PROBLEM,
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


def run_direct_rkiga_weak_baseline() -> DirectRKIGABaselineResult:
    """Run the frozen direct weak-form RK-IGA reference case."""

    return run_direct_rkiga_baseline(form="weak")


def verify_direct_rkiga_weak_baseline() -> DirectRKIGABaselineResult:
    """Fail if the current direct weak solver drifts from the frozen reference."""

    result = run_direct_rkiga_weak_baseline()
    reference = REFERENCE["weak"]
    np.testing.assert_array_equal(result.knots, REFERENCE_KNOTS)
    np.testing.assert_allclose(
        result.coefficients,
        reference["coefficients"],
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [result.relative_l2, result.relative_h1],
        [reference["relative_l2"], reference["relative_h1"]],
        rtol=0.0,
        atol=5e-13,
    )
    return result


if __name__ == "__main__":
    baseline = verify_direct_rkiga_weak_baseline()
    print("Direct RK-IGA weak-form baseline: PASS")
    print(f"degree           : {baseline.degree}")
    print(f"elements         : {baseline.num_elems}")
    print(f"basis functions  : {baseline.coefficients.size}")
    print(f"relative L2      : {baseline.relative_l2:.16e}")
    print(f"relative H1-semi : {baseline.relative_h1:.16e}")
