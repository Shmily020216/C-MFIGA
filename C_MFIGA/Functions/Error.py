"""Shared error integration and linear solver for all comparison branches."""

from .common_imports import *
from .FEM_shape_KF import get_shape_vals, get_shape_grads
from . import C_HiDeNN
from . import C_MFIGA


def _relative_norms(u_exact, grad_exact, u_h, grad_h, JxW):
    l2_numerator = np.sum((u_exact - u_h) ** 2 * JxW)
    l2_denominator = np.sum(u_exact ** 2 * JxW)
    h1_numerator = np.sum(
        ((u_exact - u_h) ** 2 + np.sum((grad_exact - grad_h) ** 2, axis=2))
        * JxW
    )
    h1_denominator = np.sum(
        (u_exact ** 2 + np.sum(grad_exact ** 2, axis=2)) * JxW
    )
    return (l2_numerator / l2_denominator) ** 0.5, (h1_numerator / h1_denominator) ** 0.5


def get_FEM_norm(XY, Elem_nodes, u, Gauss_Num_norm, dim, elem_type, L,
                 label="FEM"):
    """Compute relative L2 and full H1 errors for a standard FEM field."""
    quad_num = Gauss_Num_norm ** dim
    nelem = len(Elem_nodes)
    shape_vals = get_shape_vals(Gauss_Num_norm, dim, elem_type)
    shape_grads, JxW = get_shape_grads(
        Gauss_Num_norm, dim, elem_type, XY, Elem_nodes
    )
    physical_coordinates = np.take(XY, Elem_nodes, axis=0)
    points = np.sum(
        shape_vals[None, :, :, None] * physical_coordinates[:, None, :, :],
        axis=2,
    )
    exact = vv_u_fun(points, L).reshape(nelem, quad_num)
    exact_gradient = vv_Grad_u_fun(points, L)
    coefficients = np.take(u, Elem_nodes, axis=0)
    numerical = np.sum(shape_vals[None, :, :] * coefficients[:, None, :], axis=2)
    numerical_gradient = np.sum(
        shape_grads * coefficients[:, None, :, None], axis=2
    )
    l2_norm, h1_norm = _relative_norms(
        exact, exact_gradient, numerical, numerical_gradient, JxW
    )
    print(f"{label} relative L2 / H1: {l2_norm:.4e} / {h1_norm:.4e}")
    return l2_norm, h1_norm


def _get_enhanced_norm(u, XY, XY_host, Elem_nodes, Elem_nodes_host,
                       Gauss_Num_norm, dim, elem_type, nodes_per_elem,
                       shape_evaluator, shape_arguments, L, label):
    """Shared reconstruction/error path for C-HiDeNN and C-MFIGA."""
    quad_num = Gauss_Num_norm ** dim
    nelem = len(Elem_nodes)
    shape_vals = get_shape_vals(Gauss_Num_norm, dim, elem_type)
    N_til, Grad_N_til, JxW, patch_nodes, selected_elements = shape_evaluator(
        onp.arange(nelem), nelem, XY, XY_host, Elem_nodes, Elem_nodes_host,
        shape_vals, Gauss_Num_norm, dim, elem_type, nodes_per_elem,
        *shape_arguments
    )
    physical_coordinates = np.take(XY, selected_elements, axis=0)
    points = np.sum(
        shape_vals[None, :, :, None] * physical_coordinates[:, None, :, :],
        axis=2,
    )
    exact = vv_u_fun(points, L).reshape(nelem, quad_num)
    exact_gradient = vv_Grad_u_fun(points, L)
    coefficients = np.take(u, patch_nodes, axis=0)
    numerical = np.sum(N_til * coefficients[:, None, :], axis=2)
    numerical_gradient = np.sum(
        Grad_N_til * coefficients[:, None, :, None], axis=2
    )
    l2_norm, h1_norm = _relative_norms(
        exact, exact_gradient, numerical, numerical_gradient, JxW
    )
    print(f"{label} relative L2 / H1: {l2_norm:.4e} / {h1_norm:.4e}")
    return l2_norm, h1_norm


def get_C_HiDeNN_norm(u, XY, XY_host, Elem_nodes, Elem_nodes_host,
                      Gauss_Num_norm, dim, elem_type, nodes_per_elem,
                      indices, indptr, s_patch, edex_max, ndex_max,
                      a_dil, mbasis, L):
    return _get_enhanced_norm(
        u, XY, XY_host, Elem_nodes, Elem_nodes_host, Gauss_Num_norm,
        dim, elem_type, nodes_per_elem, C_HiDeNN.get_C_HiDeNN_shape_fun,
        (indices, indptr, s_patch, edex_max, ndex_max, a_dil, mbasis),
        L, "C-HiDeNN"
    )


def get_C_MFIGA_norm(u, XY, XY_host, Elem_nodes, Elem_nodes_host,
                     Gauss_Num_norm, dim, elem_type, nodes_per_elem,
                     indices, indptr, s_patch, edex_max, ndex_max,
                     mbasis, L, basis_mode="nodal_corrected"):
    return _get_enhanced_norm(
        u, XY, XY_host, Elem_nodes, Elem_nodes_host, Gauss_Num_norm,
        dim, elem_type, nodes_per_elem, C_MFIGA.get_C_MFIGA_shape_fun,
        (indices, indptr, s_patch, edex_max, ndex_max, mbasis, basis_mode),
        L, f"C-MFIGA [{basis_mode}]"
    )


# Original tutorial compatibility.
get_CFEM_norm = get_C_HiDeNN_norm


def get_RKIGA_norm(u, XY, XY_host, Elem_nodes, Elem_nodes_host,
                   Gauss_Num_norm, dim, elem_type, nodes_per_elem,
                   indices, indptr, s_patch, edex_max, ndex_max,
                   a_dil, mbasis, L, basis_mode="nodal_corrected"):
    return get_C_MFIGA_norm(
        u, XY, XY_host, Elem_nodes, Elem_nodes_host, Gauss_Num_norm,
        dim, elem_type, nodes_per_elem, indices, indptr, s_patch,
        edex_max, ndex_max, mbasis, L, basis_mode=basis_mode
    )


@jax.jit
def get_residual(sol, A_sp, b, disp_BC_idx):
    residual = b - A_sp @ sol
    return residual.at[disp_BC_idx].set(0)


@jax.jit
def get_Ap(direction, A_sp, disp_BC_idx):
    product = A_sp @ direction
    return product.at[disp_BC_idx].set(0)


def CG_solver_PC(M_inv, residual_function, product_function, sol, A_sp, b,
                 disp_BC_idx, dof_global, tol):
    start_time = time.time()
    residual_old = residual_function(sol, A_sp, b, disp_BC_idx)
    z_old = M_inv * residual_old
    direction = z_old
    for step in range(dof_global * 1000000):
        product = product_function(direction, A_sp, disp_BC_idx)
        alpha = np.dot(residual_old, z_old) / np.dot(direction, product)
        sol += alpha * direction
        residual_new = residual_old - alpha * product
        squared_norm = np.dot(residual_new, residual_new)
        if step % 1000 == 0:
            print(f"step = {step}, res l_2 = {squared_norm ** 0.5}")
        if squared_norm ** 0.5 < tol:
            break
        z_new = M_inv * residual_new
        beta = np.dot(residual_new, z_new) / np.dot(residual_old, z_old)
        direction = z_new + beta * direction
        residual_old = residual_new
        z_old = z_new
    print(f"CG solver took {time.time() - start_time:.4f} seconds")
    return sol


def Solve(A_sp_scipy, b, dof_global, nodes_per_elem, disp_BC_idx, disp_BC):
    """Preconditioned conjugate-gradient solver retained from the tutorial."""
    sol = np.zeros(dof_global, dtype=np.double)
    sol = sol.at[disp_BC_idx].set(disp_BC)
    diagonal = np.array(A_sp_scipy.diagonal())
    inverse_diagonal = 1 / diagonal
    sparse_matrix = BCOO.from_scipy_sparse(A_sp_scipy)
    return CG_solver_PC(
        inverse_diagonal, get_residual, get_Ap, sol, sparse_matrix,
        np.array(b), disp_BC_idx, dof_global, 1e-15
    )
