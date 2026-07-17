"""Evaluate and diagnose the independent raw local MFIGA patch shapes."""

import argparse

import numpy as np

from Bar_problem import ORIGINAL_C_HIDENN_BAR
from mfiga_patch import (
    build_stage1_mfiga_data_1d,
    diagnose_mfiga_patch_shape_1d,
    eval_raw_mfiga_patch_shape_1d,
)


def run_stage2_patch_shapes(
    element_count: int = 8,
    degree: int = 2,
    patch_size: int = 5,
    sample_count: int = 101,
):
    """Run raw-patch diagnostics without nodal correction or FEM blending."""

    mesh, patches = build_stage1_mfiga_data_1d(
        length=ORIGINAL_C_HIDENN_BAR.Length,
        element_count=element_count,
        degree=degree,
        patch_size=patch_size,
    )
    diagnostics = tuple(
        diagnose_mfiga_patch_shape_1d(patch, sample_count=sample_count)
        for patch in patches
    )

    print("Stage 2: independent raw local MFIGA patch shapes")
    print(f"outer FEM elements : {mesh.element_count}")
    print(f"patch count        : {len(patches)}")
    print(f"patch degree       : {degree}")
    print(f"patch size         : {patch_size}")
    print(f"samples per patch  : {sample_count}")
    print("representative values at local xi=0.5:")
    for patch_id in sorted({0, len(patches) // 2, len(patches) - 1}):
        patch = patches[patch_id]
        shape = eval_raw_mfiga_patch_shape_1d(
            float(patch.local_to_physical(0.5)), patch
        )
        print(
            f" patch {patch_id:2d}, global ids={patch.global_node_ids}, "
            f"active={shape.active_local_ids}"
        )
        print(f"   B       = {np.array2string(shape.phi, precision=8)}")
        print(f"   dB/dx   = {np.array2string(shape.dphi_dx, precision=8)}")
        print(f"   cond(M) = {shape.moment_condition_number:.6e}")

    keys = (
        "max_pou_error",
        "max_grad_pou_error",
        "max_reproduction_error",
        "max_grad_reproduction_error",
        "max_bspline_basis_error",
        "max_bspline_gradient_error",
        "max_moment_condition_number",
    )
    print("global maxima over all raw patches:")
    for key in keys:
        print(f" {key:36s}: {max(item[key] for item in diagnostics):.6e}")
    print("Stage-2 stop: no nodal correction, FEM blending, assembly, solve, or BCs.")
    return mesh, patches, diagnostics


def main():
    parser = argparse.ArgumentParser(
        description="Diagnose raw independent Stage-2 MFIGA patch shapes."
    )
    parser.add_argument("--num-elems", type=int, default=8)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=5)
    parser.add_argument("--samples", type=int, default=101)
    args = parser.parse_args()
    run_stage2_patch_shapes(
        element_count=args.num_elems,
        degree=args.degree,
        patch_size=args.patch_size,
        sample_count=args.samples,
    )


if __name__ == "__main__":
    main()
