"""Complete one-dimensional bar benchmark using the two-layer RK-IGA basis.

The numerical basis construction lives in :mod:`two_layer_rkiga`.  This file
is the benchmark-level entry point, analogous to ``Bar1D.py``: it defines the
mesh and problem, calls the Galerkin solver, evaluates errors, reconstructs
the physical solution, and produces the comparison figures.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bar_problem import BarProblem1D, ORIGINAL_C_HIDENN_BAR
from c_hide_nn_mfiga_galerkin import (
    CHiDeNNMFIGAGalerkinResult1D,
    compute_c_hide_nn_mfiga_errors_1d,
    solve_c_hide_nn_mfiga_poisson_1d,
)
from two_layer_rkiga import build_outer_mesh_1d, evaluate_two_layer_basis


@dataclass(frozen=True)
class TwoLayerBarResult1D:
    """Numerical solution and error measures for one benchmark run."""

    solution: CHiDeNNMFIGAGalerkinResult1D
    problem: BarProblem1D
    degree: int
    patch_size: int
    quadrature_order: int
    relative_l2_error: float
    relative_h1_error: float

    @property
    def nodes(self) -> np.ndarray:
        return self.solution.nodes

    @property
    def coefficients(self) -> np.ndarray:
        return self.solution.coefficients


def solve_two_layer_bar_1d(
    element_count: int = 8,
    degree: int = 2,
    patch_size: int = 5,
    quadrature_order: int = 8,
    problem: BarProblem1D = ORIGINAL_C_HIDENN_BAR,
) -> TwoLayerBarResult1D:
    """Build the outer mesh and solve the bar by two-layer RK-IGA Galerkin."""

    if degree < 1:
        raise ValueError("degree must be >= 1")
    if patch_size < degree + 1:
        raise ValueError("patch_size must be at least degree + 1")
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be >= 1")

    mesh = build_outer_mesh_1d(
        length=problem.Length,
        element_count=element_count,
    )
    solution = solve_c_hide_nn_mfiga_poisson_1d(
        mesh.nodes,
        source=problem.distributed_load,
        dirichlet={0: problem.Left_displacement},
        degree=degree,
        patch_size=patch_size,
        quad_order=quadrature_order,
        problem=problem,
    )
    relative_l2, relative_h1 = compute_c_hide_nn_mfiga_errors_1d(
        solution,
        exact=problem.exact_displacement,
        exact_gradient=problem.exact_strain,
        quad_order=max(quadrature_order, 12),
    )
    return TwoLayerBarResult1D(
        solution=solution,
        problem=problem,
        degree=degree,
        patch_size=patch_size,
        quadrature_order=quadrature_order,
        relative_l2_error=relative_l2,
        relative_h1_error=relative_h1,
    )


def reconstruct_two_layer_bar_1d(
    result: TwoLayerBarResult1D,
    sample_count: int = 400,
) -> dict[str, np.ndarray]:
    """Evaluate the final basis, displacement, strain, and exact solution."""

    if sample_count < 2:
        raise ValueError("sample_count must be >= 2")

    solution = result.solution
    x = np.linspace(solution.nodes[0], solution.nodes[-1], sample_count)
    basis = np.empty((sample_count, solution.nodes.size), dtype=float)
    basis_gradient = np.empty_like(basis)

    for row, coordinate in enumerate(x):
        evaluated = evaluate_two_layer_basis(
            float(coordinate), solution.nodes, solution.patches
        )
        basis[row] = evaluated.shape
        basis_gradient[row] = evaluated.gradient

    displacement = basis @ solution.coefficients
    strain = basis_gradient @ solution.coefficients
    exact_displacement = np.asarray(
        result.problem.exact_displacement(x), dtype=float
    )
    exact_strain = np.asarray(result.problem.exact_strain(x), dtype=float)
    return {
        "x": x,
        "basis": basis,
        "basis_gradient": basis_gradient,
        "displacement": displacement,
        "strain": strain,
        "exact_displacement": exact_displacement,
        "exact_strain": exact_strain,
        "displacement_error": displacement - exact_displacement,
    }


def plot_two_layer_bar_1d(
    result: TwoLayerBarResult1D,
    sample_count: int = 400,
    show: bool = True,
    save_dir=None,
) -> dict[str, np.ndarray]:
    """Plot final bases, displacement comparison, and pointwise error."""

    data = reconstruct_two_layer_bar_1d(result, sample_count=sample_count)
    figures = []

    figure, axes = plt.subplots()
    axes.plot(data["x"], data["basis"])
    axes.set_title("Two-layer RK-IGA basis")
    axes.set_xlabel("x")
    axes.set_ylabel(r"$\widetilde{N}_I(x)$")
    axes.grid(True)
    figures.append((figure, "two_layer_basis.png"))

    figure, axes = plt.subplots()
    axes.plot(data["x"], data["exact_displacement"], label="exact")
    axes.plot(
        data["x"], data["displacement"], "--", label="two-layer RK-IGA"
    )
    axes.plot(result.nodes, result.coefficients, "o", label="physical DOFs")
    axes.set_title("1D uniformly loaded bar displacement")
    axes.set_xlabel("x")
    axes.set_ylabel("u")
    axes.legend()
    axes.grid(True)
    figures.append((figure, "two_layer_solution.png"))

    figure, axes = plt.subplots()
    axes.plot(data["x"], data["displacement_error"])
    axes.set_title("Two-layer RK-IGA pointwise displacement error")
    axes.set_xlabel("x")
    axes.set_ylabel(r"$u_h-u_{exact}$")
    axes.grid(True)
    figures.append((figure, "two_layer_pointwise_error.png"))

    if save_dir is not None:
        output_directory = Path(save_dir)
        output_directory.mkdir(parents=True, exist_ok=True)
        for figure, filename in figures:
            figure.savefig(
                output_directory / filename, dpi=200, bbox_inches="tight"
            )
        print(f"data saved to: {output_directory.resolve()}")

    if show:
        plt.show(block=True)
    else:
        plt.close("all")
    return data


def print_two_layer_bar_summary(result: TwoLayerBarResult1D) -> None:
    """Print the main discretization and accuracy diagnostics."""

    diagnostics = result.solution.boundary_diagnostics
    print("=" * 64)
    print("1D two-layer RK-IGA uniformly loaded bar")
    print(f"outer FEM elements       : {result.nodes.size - 1}")
    print(f"global physical DOFs     : {result.nodes.size}")
    print(f"local RK-IGA degree      : {result.degree}")
    print(f"local patch size         : {result.patch_size}")
    print(f"quadrature order         : {result.quadrature_order}")
    print(f"relative L2 error        : {result.relative_l2_error:.6e}")
    print(f"relative H1-semi error   : {result.relative_h1_error:.6e}")
    print(f"sampling identity error : {diagnostics.max_identity_error:.6e}")
    print(f"sampling condition no.  : {diagnostics.sampling_condition_number:.6e}")


def run_demo(
    element_count: int = 8,
    degree: int = 2,
    patch_size: int = 5,
    quadrature_order: int = 8,
    problem: BarProblem1D = ORIGINAL_C_HIDENN_BAR,
    plot: bool = True,
    save_plots=None,
    sample_count: int = 400,
) -> TwoLayerBarResult1D:
    """Run the complete two-layer bar workflow."""

    result = solve_two_layer_bar_1d(
        element_count=element_count,
        degree=degree,
        patch_size=patch_size,
        quadrature_order=quadrature_order,
        problem=problem,
    )
    print_two_layer_bar_summary(result)
    if plot or save_plots is not None:
        plot_two_layer_bar_1d(
            result,
            sample_count=sample_count,
            show=plot,
            save_dir=save_plots,
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete 1D two-layer RK-IGA bar benchmark."
    )
    parser.add_argument("--num-elems", type=int, default=8)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=5)
    parser.add_argument("--quad-order", type=int, default=8)
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Run without opening Matplotlib windows.",
    )
    parser.add_argument(
        "--save-data",
        default=None,
        help="Optional output directory for the three PNG figures.",
    )
    args = parser.parse_args()
    run_demo(
        element_count=args.num_elems,
        degree=args.degree,
        patch_size=args.patch_size,
        quadrature_order=args.quad_order,
        plot=not args.no_plot,
        save_plots=args.save_plots,
        sample_count=args.samples,
    )


if __name__ == "__main__":
    main()
