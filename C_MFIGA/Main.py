"""Unified comparison of FEM, HiDeNN-FEM, C-HiDeNN, and C-MFIGA."""

import argparse
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from Functions import (
    C_HiDeNN,
    C_MFIGA,
    FormatStrFormatter,
    Solve,
    configure_problem_globals,
    get_C_HiDeNN_norm,
    get_C_MFIGA_norm,
    get_FEM_norm,
    get_A_b_FEM,
    get_shape_grads,
    get_shape_vals,
    jax,
    np,
    onp,
    plt,
    time,
    uniform_mesh,
)

#
# @jax.jit
# def exact_displacement(x, length):
#     return 0.5 * (2.0 * length * x - x ** 2)
#
# @jax.jit
# def exact_strain(x, length):
#     return length - x
#
# @jax.jit
# def body_force(x, length):
#     return 1.0

#
# @jax.jit
# def exact_displacement(x, length):
#     return 3.0 * length * x ** 2 - 2.0 * x ** 3
#
# @jax.jit
# def exact_strain(x, length):
#     return 6.0 * length * x - 6.0 * x ** 2
#
# @jax.jit
# def body_force(x, length):
#     return 12.0 * x - 6.0 * length


@jax.jit
def exact_displacement(x, length):
    return np.sin(0.5 * np.pi * x / length)

@jax.jit
def exact_strain(x, length):
    return (
        0.5 * np.pi / length
        * np.cos(0.5 * np.pi * x / length)
    )

@jax.jit
def body_force(x, length):
    wave_number = 0.5 * np.pi / length
    return wave_number ** 2 * np.sin(wave_number * x)


def _problem_vectorizations(dim):
    return (
        jax.vmap(jax.vmap(body_force, in_axes=(0, None)), in_axes=(0, None)),
        jax.vmap(jax.vmap(exact_displacement, in_axes=(0, None)), in_axes=(0, None)),
        jax.vmap(jax.vmap(exact_strain, in_axes=(0, None)), in_axes=(0, None)),
    )


def _reconstruct_fem(solution, XY, Elem_nodes, moduli, gauss_num, dim, elem_type):
    shape_values = get_shape_vals(gauss_num, dim, elem_type)
    shape_gradients, _ = get_shape_grads(
        gauss_num, dim, elem_type, XY, Elem_nodes
    )
    physical_coordinates = np.take(XY, Elem_nodes, axis=0)
    x = np.sum(
        shape_values[None, :, :, None] * physical_coordinates[:, None, :, :],
        axis=2,
    ).reshape(-1)
    coefficients = np.take(solution, Elem_nodes, axis=0)
    displacement = np.sum(
        shape_values[None, :, :] * coefficients[:, None, :], axis=2
    ).reshape(-1)
    strain = np.sum(
        shape_gradients * coefficients[:, None, :, None], axis=2
    ).reshape(-1)
    stress = (
        moduli[:, None, None]
        * np.sum(shape_gradients * coefficients[:, None, :, None], axis=2)
    ).reshape(-1)
    return {"x": x, "displacement": displacement, "strain": strain, "stress": stress}


def _reconstruct_enhanced(solution, XY, XY_host, Elem_nodes, Elem_nodes_host,
                          moduli, gauss_num, dim, elem_type, nodes_per_elem,
                          shape_evaluator, shape_arguments):
    nelem = len(Elem_nodes)
    shape_values = get_shape_vals(gauss_num, dim, elem_type)
    N_til, Grad_N_til, _, patch_nodes, selected_elements = shape_evaluator(
        onp.arange(nelem), nelem, XY, XY_host, Elem_nodes, Elem_nodes_host,
        shape_values, gauss_num, dim, elem_type, nodes_per_elem,
        *shape_arguments
    )
    physical_coordinates = np.take(XY, selected_elements, axis=0)
    x = np.sum(
        shape_values[None, :, :, None] * physical_coordinates[:, None, :, :],
        axis=2,
    ).reshape(-1)
    coefficients = np.take(solution, patch_nodes, axis=0)
    displacement = np.sum(N_til * coefficients[:, None, :], axis=2).reshape(-1)
    strain = np.sum(
        Grad_N_til * coefficients[:, None, :, None], axis=2
    ).reshape(-1)
    stress = (
        moduli[:, None, None]
        * np.sum(Grad_N_til * coefficients[:, None, :, None], axis=2)
    ).reshape(-1)
    return {"x": x, "displacement": displacement, "strain": strain, "stress": stress}


def _print_summary(results):
    print("\n" + "=" * 72)
    print("Unified method comparison")
    print(f"{'method':<18}{'relative L2':>18}{'relative H1':>18}")
    print("-" * 54)
    for name, result in results.items():
        display_name = result.get("display_name", name)
        print(f"{display_name:<28}{float(result['L2']):>18.6e}{float(result['H1']):>18.6e}")


def _plot_comparison(results, length, modulus):
    x_exact = onp.linspace(0.0, length, 1001)
    displacement_exact = onp.asarray(exact_displacement(x_exact, length))
    stress_exact = modulus * onp.asarray(exact_strain(x_exact, length))
    colors = {
        "FEM": "tab:blue",
        "HiDeNN-FEM": "tab:green",
        "C-HiDeNN": "tab:red",
        "C-MFIGA": "tab:purple",
    }

    figure, axes = plt.subplots(num="Displacement comparison", figsize=(8, 6), clear=True)
    axes.plot(x_exact, displacement_exact, color="black", linewidth=2, label="Exact")
    for name, result in results.items():
        field = result["field"]
        display_name = result.get("display_name", name)
        axes.plot(
            field["x"], field["displacement"], color=colors[name], linewidth=1.4,
            label=f"{display_name} (H1={float(result['H1']):.2e})"
        )
    axes.set_xlabel("Position, x", fontsize=16)
    axes.set_ylabel("Displacement, u", fontsize=16)
    axes.legend(fontsize=11)
    axes.grid(True, alpha=0.3)
    axes.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    figure.tight_layout()

    figure, axes = plt.subplots(num="Stress comparison", figsize=(8, 6), clear=True)
    axes.plot(x_exact, stress_exact, color="black", linewidth=2, label="Exact")
    for name, result in results.items():
        field = result["field"]
        display_name = result.get("display_name", name)
        axes.plot(
            field["x"], field["stress"], color=colors[name], linewidth=1.4,
            label=display_name,
        )
    axes.set_xlabel("Position, x", fontsize=16)
    axes.set_ylabel(r"Stress, $\sigma$", fontsize=16)
    axes.legend(fontsize=11)
    axes.grid(True, alpha=0.3)
    axes.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    figure.tight_layout()
    plt.show(block=True)



def run_comparison(element_count=16, s_patch=3, degree=2, alpha_dil=2.0,
                   run_fem=True, run_hidenn=True, run_c_hidenn=True,
                   run_c_mfiga=True, plot=True,
                   c_mfiga_basis_mode="nodal_corrected"):
    """Run all selected methods on one mesh and return comparable results."""
    length = modulus = area = 1.0
    dim, nodes_per_elem, elem_type = 1, 2, "D1LN2N"
    if element_count < 2 * s_patch:
        raise ValueError("element_count must be at least 2 * s_patch")
    if degree > s_patch:
        raise ValueError("degree must not exceed s_patch")
    p_to_mbasis = {0: 0, 1: 2, 2: 3, 3: 4}
    if degree not in p_to_mbasis:
        raise ValueError("degree must be one of 0, 1, 2, 3")
    mbasis = p_to_mbasis[degree]
    c_mfiga_basis_mode = C_MFIGA.validate_basis_mode(c_mfiga_basis_mode)

    gauss_fem, gauss_enhanced, gauss_norm = 8, 8, 20
    XY_host, Elem_nodes_host, nelem, nnode, dof_global = uniform_mesh(
        length, element_count, dim, nodes_per_elem, elem_type, False
    )
    XY = np.array(XY_host)
    Elem_nodes = np.array(Elem_nodes_host)
    moduli = np.ones(nelem, dtype=np.double) * modulus
    areas = np.ones(nelem, dtype=np.double) * area
    displacement_dofs = np.array([0])
    displacement_values = np.array([0.0], dtype=np.double)
    vv_b_fun, vv_u_fun, vv_grad_u_fun = _problem_vectorizations(dim)
    configure_problem_globals(
        dim=dim, vv_b_fun=vv_b_fun,
        vv_u_fun=vv_u_fun, vv_Grad_u_fun=vv_grad_u_fun,
    )
    results = {}

    fem_solution = None
    if run_fem or run_hidenn:
        stiffness, load = get_A_b_FEM(
            XY, Elem_nodes, moduli, areas, gauss_fem, dim,
            elem_type, nodes_per_elem, dof_global, length
        )
        fem_solution = Solve(
            stiffness, load, dof_global, nodes_per_elem,
            displacement_dofs, displacement_values
        )
    if run_fem:
        l2_error, h1_error = get_FEM_norm(
            XY, Elem_nodes, fem_solution, gauss_norm, dim, elem_type,
            length, label="FEM"
        )
        results["FEM"] = {
            "solution": fem_solution, "L2": l2_error, "H1": h1_error,
            "field": _reconstruct_fem(
                fem_solution, XY, Elem_nodes, moduli, gauss_norm, dim, elem_type
            ),
        }

    if run_hidenn:
        hidenn_solution = fem_solution
        masking = np.ones(dof_global, dtype=np.int32)
        masking = masking.at[np.array([0, -1])].set(0)
        learning_rate = 5.0
        energy_gradient = jax.grad(C_HiDeNN.get_PE, argnums=1)
        for _ in range(10):
            coordinate_gradient = energy_gradient(
                hidenn_solution, XY, Elem_nodes, gauss_fem, dim, elem_type,
                nodes_per_elem, dof_global, modulus, area, length
            )
            XY -= learning_rate * masking[:, None] * coordinate_gradient
            learning_rate *= 0.9
            stiffness, load = get_A_b_FEM(
                XY, Elem_nodes, moduli, areas, gauss_fem, dim,
                elem_type, nodes_per_elem, dof_global, length
            )
            hidenn_solution = Solve(
                stiffness, load, dof_global, nodes_per_elem,
                displacement_dofs, displacement_values
            )
        l2_error, h1_error = get_FEM_norm(
            XY, Elem_nodes, hidenn_solution, gauss_norm, dim, elem_type,
            length, label="HiDeNN-FEM"
        )
        results["HiDeNN-FEM"] = {
            "solution": hidenn_solution, "L2": l2_error, "H1": h1_error,
            "field": _reconstruct_fem(
                hidenn_solution, XY, Elem_nodes, moduli, gauss_norm, dim, elem_type
            ),
        }

    indices, indptr = C_HiDeNN.get_adj_mat(Elem_nodes_host, nnode, s_patch)
    edex_max, ndex_max = C_HiDeNN.get_dex_max(
        indices, indptr, s_patch, Elem_nodes_host, nelem, nodes_per_elem, dim
    )
    print(
        f"Common graph patches: s={s_patch}, edex_max={edex_max}, "
        f"ndex_max={ndex_max}"
    )
 
    if run_c_hidenn:
        a_dil = alpha_dil * length / element_count
        start = time.time()
        stiffness, load = C_HiDeNN.get_A_b_C_HiDeNN(
            XY, XY_host, Elem_nodes, Elem_nodes_host, moduli, areas,
            gauss_enhanced, dim, elem_type, nodes_per_elem, indices, indptr,
            s_patch, edex_max, ndex_max, a_dil, mbasis, length
        )
        solution = Solve(
            stiffness, load, dof_global, nodes_per_elem,
            displacement_dofs, displacement_values
        )
        l2_error, h1_error = get_C_HiDeNN_norm(
            solution, XY, XY_host, Elem_nodes, Elem_nodes_host, gauss_norm,
            dim, elem_type, nodes_per_elem, indices, indptr, s_patch,
            edex_max, ndex_max, a_dil, mbasis, length
        )
        shape_arguments = (
            indices, indptr, s_patch, edex_max, ndex_max, a_dil, mbasis
        )
        results["C-HiDeNN"] = {
            "solution": solution, "L2": l2_error, "H1": h1_error,
            "assembly_seconds": time.time() - start,
            "field": _reconstruct_enhanced(
                solution, XY, XY_host, Elem_nodes, Elem_nodes_host, moduli,
                gauss_norm, dim, elem_type, nodes_per_elem,
                C_HiDeNN.get_C_HiDeNN_shape_fun, shape_arguments
            ),
        }

    if run_c_mfiga:
        start = time.time()
        sampling_diagnostics = C_MFIGA.diagnose_c_mfiga_sampling(
            XY, Elem_nodes_host, indices, indptr, degree,
            basis_mode=c_mfiga_basis_mode
        )
        print(
            f"C-MFIGA [{c_mfiga_basis_mode}] sampling: "
            f"identity={sampling_diagnostics['max_identity_error']:.4e}, "
            f"left={sampling_diagnostics['left_delta_error']:.4e}, "
            f"right={sampling_diagnostics['right_delta_error']:.4e}, "
            f"cond={sampling_diagnostics['sampling_condition_number']:.4e}"
        )
        stiffness, load = C_MFIGA.get_A_b_C_MFIGA(
            XY, XY_host, Elem_nodes, Elem_nodes_host, moduli, areas,
            gauss_enhanced, dim, elem_type, nodes_per_elem, indices, indptr,
            s_patch, edex_max, ndex_max, mbasis, length,
            basis_mode=c_mfiga_basis_mode
        )
        solution = Solve(
            stiffness, load, dof_global, nodes_per_elem,
            displacement_dofs, displacement_values
        )
        l2_error, h1_error = get_C_MFIGA_norm(
            solution, XY, XY_host, Elem_nodes, Elem_nodes_host, gauss_norm,
            dim, elem_type, nodes_per_elem, indices, indptr, s_patch,
            edex_max, ndex_max, mbasis, length,
            basis_mode=c_mfiga_basis_mode
        )
        shape_arguments = (
            indices, indptr, s_patch, edex_max, ndex_max, mbasis,
            c_mfiga_basis_mode
        )
        results["C-MFIGA"] = {
            "solution": solution, "L2": l2_error, "H1": h1_error,
            "basis_mode": c_mfiga_basis_mode,
            "display_name": f"C-MFIGA [{c_mfiga_basis_mode}]",
            "sampling_diagnostics": sampling_diagnostics,
            "assembly_seconds": time.time() - start,
            "field": _reconstruct_enhanced(
                solution, XY, XY_host, Elem_nodes, Elem_nodes_host, moduli,
                gauss_norm, dim, elem_type, nodes_per_elem,
                C_MFIGA.get_C_MFIGA_shape_fun, shape_arguments
            ),
        }

    _print_summary(results)
    if plot:
        _plot_comparison(results, length, modulus)
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Compare C-HiDeNN and C-MFIGA on the same 1D bar."
    )
    parser.add_argument("--num-elems", type=int, default=32)
    parser.add_argument("--s-patch", type=int, default=5)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--alpha-dil", type=float, default=5,
                        help="C-HiDeNN radial support scale only.")
    parser.add_argument(
        "--c-mfiga-basis-mode",
        choices=C_MFIGA.VALID_BASIS_MODES,
        default="nodal_corrected",
        help="Use nodal correction or raw local B-splines in C-MFIGA.",
    )
    parser.add_argument("--skip-fem", action="store_true")
    parser.add_argument("--skip-hidenn", action="store_true")
    parser.add_argument("--skip-c-hidenn", action="store_true")
    parser.add_argument("--skip-c-mfiga", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    run_comparison(
        element_count=args.num_elems,
        s_patch=args.s_patch,
        degree=args.degree,
        alpha_dil=args.alpha_dil,
        run_fem=not args.skip_fem,
        # run_hidenn=not args.skip_hidenn,
        run_hidenn= False,
        run_c_hidenn=not args.skip_c_hidenn,
        run_c_mfiga=not args.skip_c_mfiga,
        plot=not args.no_plot,
        c_mfiga_basis_mode=args.c_mfiga_basis_mode,
    )


if __name__ == "__main__":
    main()
