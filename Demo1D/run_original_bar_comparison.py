"""Run both Demo1D methods on the C_HiDeNN_Original bar benchmark."""

import numpy as np

from Bar1D import compute_errors, solve_poisson_1d
from Bar_problem import ORIGINAL_C_HIDENN_BAR
from c_hide_nn_mfiga_galerkin import (
    compute_c_hide_nn_mfiga_errors_1d,
    solve_c_hide_nn_mfiga_poisson_1d,
)


def run_comparison():
    problem = ORIGINAL_C_HIDENN_BAR
    element_count = 32

    knots, direct_coefficients = solve_poisson_1d(
        degree=2,
        num_elems=element_count,
        form="weak",
        problem=problem,
    )
    direct_errors = compute_errors(
        2,
        knots,
        direct_coefficients,
        problem=problem,
        quad_order=20,
        return_full_h1=True,
    )

    nodes = np.linspace(0.0, problem.Length, element_count + 1)
    enhanced = solve_c_hide_nn_mfiga_poisson_1d(
        nodes,
        source=problem.distributed_load,
        dirichlet={0: problem.Left_displacement},
        degree=2,
        patch_size=5,
        quad_order=8,
        problem=problem,
    )
    enhanced_l2, enhanced_h1 = compute_c_hide_nn_mfiga_errors_1d(
        enhanced,
        exact=problem.exact_displacement,
        exact_gradient=problem.exact_strain,
        quad_order=20,
    )

    print("C_HiDeNN_Original uniform-bar benchmark")
    print(f"elements: {element_count}, L={problem.Length}, E={problem.Modulus}, A={problem.Area}")
    print(f"body force b={problem.Body_force}, u(0)={problem.Left_displacement}, traction(L)={problem.Right_traction}")
    print(f"direct RK-IGA weak : L2={direct_errors[0]:.6e}, H1-semi={direct_errors[1]:.6e}, H1={direct_errors[2]:.6e}")
    print(f"C-HiDeNN/MF-IGA   : L2={enhanced_l2:.6e}, H1-semi={enhanced_h1:.6e}")
    return direct_errors, (enhanced_l2, enhanced_h1)


if __name__ == "__main__":
    run_comparison()
