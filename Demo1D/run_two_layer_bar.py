"""Solve and plot the uniformly loaded bar with the final two-layer basis."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from Bar_problem import ORIGINAL_C_HIDENN_BAR
from c_hide_nn_mfiga import eval_c_hide_nn_mfiga_shape_1d
from c_hide_nn_mfiga_galerkin import (
    compute_c_hide_nn_mfiga_errors_1d,
    solve_c_hide_nn_mfiga_poisson_1d,
)


def plot_two_layer_basis_and_solution(
    result,
    problem=ORIGINAL_C_HIDENN_BAR,
    sample_count: int = 400,
    show: bool = True,
    save_dir=None,
):
    """Plot final bases, displacement comparison, and pointwise error."""

    if sample_count < 2:
        raise ValueError("sample_count must be >= 2")

    x_values = np.linspace(result.nodes[0], result.nodes[-1], sample_count)
    basis = np.zeros((sample_count, result.nodes.size), dtype=float)
    numerical = np.zeros(sample_count, dtype=float)

    for row, x in enumerate(x_values):
        enhanced = eval_c_hide_nn_mfiga_shape_1d(
            float(x), result.nodes, result.patches
        )
        basis[row] = enhanced.shape
        numerical[row] = enhanced.shape @ result.coefficients

    exact = np.asarray(problem.exact_displacement(x_values), dtype=float)
    pointwise_error = numerical - exact
    figures = []

    fig = plt.figure()
    for basis_id in range(result.nodes.size):
        plt.plot(x_values, basis[:, basis_id])
    plt.title("Two-layer C-HiDeNN / MFIGA basis")
    plt.xlabel("x")
    plt.ylabel(r"$\widetilde{N}_I(x)$")
    plt.grid(True)
    figures.append((fig, "two_layer_basis.png"))

    fig = plt.figure()
    plt.plot(x_values, exact, label="exact")
    plt.plot(x_values, numerical, "--", label="two-layer numerical")
    plt.title("1D uniformly loaded bar solution")
    plt.xlabel("x")
    plt.ylabel("u")
    plt.legend()
    plt.grid(True)
    figures.append((fig, "two_layer_solution.png"))

    fig = plt.figure()
    plt.plot(x_values, pointwise_error)
    plt.title("two-layer pointwise displacement error")
    plt.xlabel("x")
    plt.ylabel(r"$u_h-u_{exact}$")
    plt.grid(True)
    figures.append((fig, "two_layer_pointwise_error.png"))

    if save_dir is not None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        for figure, filename in figures:
            figure.savefig(save_path / filename, dpi=200, bbox_inches="tight")
        print(f"data saved to: {save_path.resolve()}")

    if show:
        plt.show(block=True)
    else:
        plt.close("all")

    return {
        "x": x_values,
        "basis": basis,
        "numerical": numerical,
        "exact": exact,
        "pointwise_error": pointwise_error,
    }


def run_two_layer_bar(
    element_count: int = 8,
    degree: int = 2,
    patch_size: int = 5,
    quad_order: int = 8,
    plot: bool = True,
    save_plots=None,
):
    """Solve the original bar with the final two-layer basis and optionally plot."""

    problem = ORIGINAL_C_HIDENN_BAR
    nodes = np.linspace(0.0, problem.Length, element_count + 1)
    result = solve_c_hide_nn_mfiga_poisson_1d(
        nodes,
        source=problem.distributed_load,
        dirichlet={0: problem.Left_displacement},
        degree=degree,
        patch_size=patch_size,
        quad_order=quad_order,
        problem=problem,
    )
    relative_l2, relative_h1 = compute_c_hide_nn_mfiga_errors_1d(
        result,
        exact=problem.exact_displacement,
        exact_gradient=problem.exact_strain,
        quad_order=max(quad_order, 12),
    )

    print("=" * 64)
    print("Two-layer C-HiDeNN / MFIGA uniformly loaded bar")
    print(f"outer FEM elements : {element_count}")
    print(f"global DOFs        : {nodes.size}")
    print(f"inner degree       : {degree}")
    print(f"patch size         : {patch_size}")
    print(f"quadrature order   : {quad_order}")
    print(f"relative L2 error  : {relative_l2:.6e}")
    print(f"relative H1 error  : {relative_h1:.6e}")
    print(
        "sampling identity error: "
        f"{result.boundary_diagnostics.max_identity_error:.6e}"
    )

    plot_data = None
    if plot or save_plots is not None:
        plot_data = plot_two_layer_basis_and_solution(
            result,
            problem=problem,
            show=plot,
            save_dir=save_plots,
        )
    return result, relative_l2, relative_h1, plot_data


def main():
    parser = argparse.ArgumentParser(
        description="Solve and plot the bar with the final two-layer basis."
    )
    parser.add_argument("--num-elems", type=int, default=8)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=5)
    parser.add_argument("--quad-order", type=int, default=8)
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Run without opening Matplotlib windows.",
    )
    parser.add_argument(
        "--save-data",
        default=None,
        help="Optional output directory for PNG figures.",
    )
    args = parser.parse_args()
    run_two_layer_bar(
        element_count=args.num_elems,
        degree=args.degree,
        patch_size=args.patch_size,
        quad_order=args.quad_order,
        plot=not args.no_plot,
        save_plots=args.save_plots,
    )


if __name__ == "__main__":
    main()
