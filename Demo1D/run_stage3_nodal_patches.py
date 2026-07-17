"""Transform raw local B-spline patches into physical-node interpolatory bases."""

import argparse

import numpy as np

from Bar_problem import ORIGINAL_C_HIDENN_BAR
from mfiga_patch import (
    build_nodal_mfiga_patches_1d,
    build_stage1_mfiga_data_1d,
    diagnose_nodal_mfiga_patch_1d,
    eval_nodal_mfiga_patch_shape_1d,
    eval_raw_mfiga_patch_shape_1d,
)


def run_stage3_nodal_patches(
    element_count: int = 8,
    degree: int = 2,
    patch_size: int = 5,
    sample_count: int = 101,
):
    """Build and diagnose local nodal corrections without outer FEM blending."""

    mesh, raw_patches = build_stage1_mfiga_data_1d(
        length=ORIGINAL_C_HIDENN_BAR.Length,
        element_count=element_count,
        degree=degree,
        patch_size=patch_size,
    )
    nodal_patches = build_nodal_mfiga_patches_1d(raw_patches)
    diagnostics = tuple(
        diagnose_nodal_mfiga_patch_1d(patch, sample_count=sample_count)
        for patch in nodal_patches
    )

    print("Stage 3: physical-node interpolatory local MFIGA bases")
    print(f"outer FEM elements : {mesh.element_count}")
    print(f"patch count        : {len(nodal_patches)}")
    print(f"patch degree       : {degree}")
    print(f"patch size         : {patch_size}")
    print("representative raw/corrected values at local xi=0.5:")
    for patch_id in sorted({0, len(nodal_patches) // 2, len(nodal_patches) - 1}):
        raw_patch = raw_patches[patch_id]
        nodal_patch = nodal_patches[patch_id]
        x = float(raw_patch.local_to_physical(0.5))
        raw = eval_raw_mfiga_patch_shape_1d(x, raw_patch)
        corrected = eval_nodal_mfiga_patch_shape_1d(x, nodal_patch)
        print(f" patch {patch_id:2d}, global ids={nodal_patch.global_node_ids}")
        print(f"   B             = {np.array2string(raw.phi, precision=8)}")
        print(f"   Phi=B*G^(-1)  = {np.array2string(corrected.phi, precision=8)}")
        print(
            "   cond(G)       = "
            f"{nodal_patch.nodal_interpolation_condition_number:.6e}"
        )

    print("global maxima over all nodal-corrected patches:")
    print(
        f" max Kronecker identity error       : "
        f"{max(d.max_identity_error for d in diagnostics):.6e}"
    )
    print(
        f" max partition-of-unity error       : "
        f"{max(d.max_pou_error for d in diagnostics):.6e}"
    )
    print(
        f" max gradient-sum error             : "
        f"{max(d.max_grad_pou_error for d in diagnostics):.6e}"
    )
    print(
        f" max physical-linear error          : "
        f"{max(d.max_linear_reproduction_error for d in diagnostics):.6e}"
    )
    print(
        f" max physical-linear gradient error : "
        f"{max(d.max_linear_gradient_reproduction_error for d in diagnostics):.6e}"
    )
    print(
        f" max cond(G)                        : "
        f"{max(d.interpolation_condition_number for d in diagnostics):.6e}"
    )
    print("Stage-3 stop: no outer FEM blending, assembly, solve, or BCs.")
    return mesh, raw_patches, nodal_patches, diagnostics


def main():
    parser = argparse.ArgumentParser(
        description="Build Stage-3 physical-node interpolatory local patches."
    )
    parser.add_argument("--num-elems", type=int, default=8)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=5)
    parser.add_argument("--samples", type=int, default=101)
    args = parser.parse_args()
    run_stage3_nodal_patches(
        element_count=args.num_elems,
        degree=args.degree,
        patch_size=args.patch_size,
        sample_count=args.samples,
    )


if __name__ == "__main__":
    main()
