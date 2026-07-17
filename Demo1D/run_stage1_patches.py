"""Build and report the pure Stage-1 outer FEM mesh and local patch topology."""

import argparse

import numpy as np

from Bar_problem import ORIGINAL_C_HIDENN_BAR
from mfiga_patch import build_stage1_mfiga_data_1d


def run_stage1_patches(
    element_count: int = 8,
    degree: int = 2,
    patch_size: int = 5,
):
    """Build Stage 1 for the frozen bar geometry without evaluating shapes."""

    mesh, patches = build_stage1_mfiga_data_1d(
        length=ORIGINAL_C_HIDENN_BAR.Length,
        element_count=element_count,
        degree=degree,
        patch_size=patch_size,
    )

    print("Stage 1: outer linear FEM mesh and local MFIGA patches")
    print(f"physical interval : [0, {mesh.nodes[-1]:g}]")
    print(f"FEM elements      : {mesh.element_count}")
    print(f"FEM nodes         : {mesh.node_count}")
    print(f"patch degree      : {degree}")
    print(f"patch size        : {patch_size}")
    print(f"FEM nodes x_a     : {np.array2string(mesh.nodes, precision=6)}")
    print(f"connectivity      :\n{mesh.connectivity}")
    print("patch table:")
    print(" center | center-local | global node ids | physical range | local coordinates")
    for patch in patches:
        ids = np.array2string(patch.global_node_ids, separator=",")
        local = np.array2string(patch.local_coordinates, precision=4, separator=",")
        print(
            f" {patch.center_node:6d} | {patch.center_local_index:12d} | "
            f"{ids:>20s} | [{patch.x_min:.6g}, {patch.x_max:.6g}] | {local}"
        )
    print(f"local knot vector : {np.array2string(patches[0].knots, precision=6)}")
    print(f"reproduction shape: {patches[0].reproduction_matrix.shape}")
    print("Stage-1 stop: no patch shapes, FEM blending, assembly, solve, or BCs.")
    return mesh, patches


def main():
    parser = argparse.ArgumentParser(
        description="Build the Stage-1 outer FEM mesh and local patch topology."
    )
    parser.add_argument("--num-elems", type=int, default=8)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=5)
    args = parser.parse_args()
    run_stage1_patches(
        element_count=args.num_elems,
        degree=args.degree,
        patch_size=args.patch_size,
    )


if __name__ == "__main__":
    main()
