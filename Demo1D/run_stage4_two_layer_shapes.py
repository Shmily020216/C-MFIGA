"""Construct and diagnose the final two-layer FEM/MFIGA shape functions."""

import argparse

import numpy as np

from Bar_problem import ORIGINAL_C_HIDENN_BAR
from c_hide_nn_mfiga import (
    build_stage4_two_layer_basis_1d,
    diagnose_c_hide_nn_mfiga_shape_1d,
    eval_two_layer_mfiga_shape_1d,
)


def run_stage4_two_layer_shapes(
    element_count: int = 8,
    degree: int = 2,
    patch_size: int = 5,
    sample_count: int = 201,
):
    """Build the final two-layer basis without assembling a PDE."""

    mesh, patches = build_stage4_two_layer_basis_1d(
        length=ORIGINAL_C_HIDENN_BAR.Length,
        element_count=element_count,
        degree=degree,
        patch_size=patch_size,
    )
    diagnostics = diagnose_c_hide_nn_mfiga_shape_1d(
        mesh.nodes, patches, sample_count=sample_count
    )

    print("Stage 4: final two-layer FEM/MFIGA shape functions")
    print(f"outer FEM elements : {mesh.element_count}")
    print(f"global DOFs        : {mesh.node_count}")
    print(f"inner degree       : {degree}")
    print(f"patch size         : {patch_size}")
    print("representative element-interior evaluations:")
    for element in sorted({0, mesh.element_count // 2, mesh.element_count - 1}):
        left, right = mesh.nodes[element], mesh.nodes[element + 1]
        x = float(left + 0.63 * (right - left))
        result = eval_two_layer_mfiga_shape_1d(x, mesh, patches)
        active = np.flatnonzero(
            (np.abs(result.shape) > 1e-14)
            | (np.abs(result.gradient) > 1e-14)
        )
        print(f" element {element:2d}, x={x:.6f}, outer nodes={result.element_nodes}")
        print(f"   N_FEM       = {np.array2string(result.fem_shape, precision=8)}")
        print(f"   dN_FEM/dx   = {np.array2string(result.fem_gradient, precision=8)}")
        print(f"   active I    = {active}")
        print(f"   N_til[I]    = {np.array2string(result.shape[active], precision=8)}")
        print(f"   dN_til/dx   = {np.array2string(result.gradient[active], precision=8)}")

    print("global diagnostics:")
    for key, value in diagnostics.items():
        print(f" {key:40s}: {value:.6e}")
    print("Stage-4 stop: no quadrature, assembly, solve, or BCs.")
    return mesh, patches, diagnostics


def main():
    parser = argparse.ArgumentParser(
        description="Construct the Stage-4 final two-layer FEM/MFIGA basis."
    )
    parser.add_argument("--num-elems", type=int, default=8)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=5)
    parser.add_argument("--samples", type=int, default=201)
    args = parser.parse_args()
    run_stage4_two_layer_shapes(
        element_count=args.num_elems,
        degree=args.degree,
        patch_size=args.patch_size,
        sample_count=args.samples,
    )


if __name__ == "__main__":
    main()
