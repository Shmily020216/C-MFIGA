from .Gauss_quadratures import get_quad_points
from .common_imports import *

def get_shape_val_functions(elem_type):
    """ Shape function generator
    """
    ############ 1D ##################
    if elem_type == 'D1LN2N':  # 1D linear element
        f1 = lambda x: 1. / 2. * (1 - x[0])
        f2 = lambda x: 1. / 2. * (1 + x[0])
        shape_fun = [f1, f2]

    return shape_fun

def get_shape_grad_functions(elem_type):
    """ Shape function gradient in the parent domain
    """
    shape_fns = get_shape_val_functions(elem_type)
    return [jax.grad(f) for f in shape_fns]

@partial(jax.jit, static_argnames=['Gauss_Num', 'dim', 'elem_type'])  # necessary
def get_shape_vals(Gauss_Num, dim, elem_type):
    """ Meature shape function values at quadrature points
    """
    shape_val_fns = get_shape_val_functions(elem_type)
    quad_points, quad_weights = get_quad_points(Gauss_Num, dim)
    shape_vals = []
    for quad_point in quad_points:
        physical_shape_vals = []
        for shape_val_fn in shape_val_fns:
            physical_shape_val = shape_val_fn(quad_point)
            physical_shape_vals.append(physical_shape_val)

        shape_vals.append(physical_shape_vals)

    shape_vals = np.array(shape_vals)  # (quad_num, nodes_per_elem)
    return shape_vals

@partial(jax.jit, static_argnames=['Gauss_Num', 'dim', 'elem_type'])  # necessary
def get_shape_grads(Gauss_Num, dim, elem_type, XY, Elem_nodes):
    """ Meature shape function gradient values at quadrature points
    --- Outputs
    shape_grads_physical: shape function gradient in physcial coordinate (nelem, quad_num, nodes_per_elem, dim)
    JxW: Jacobian determinant times Gauss quadrature weights (nelem, quad_num)
    """
    shape_grad_fns = get_shape_grad_functions(elem_type)
    quad_points, quad_weights = get_quad_points(Gauss_Num, dim)
    shape_grads = []
    for quad_point in quad_points:
        physical_shape_grads = []
        for shape_grad_fn in shape_grad_fns:
            physical_shape_grad = shape_grad_fn(quad_point)
            physical_shape_grads.append(physical_shape_grad)
        shape_grads.append(physical_shape_grads)

    shape_grads = np.array(shape_grads)  # (quad_num, nodes_per_elem, dim)
    physical_coos = np.take(XY, Elem_nodes, axis=0)  # (nelem, nodes_per_elem, dim)
    jacobian_dx_deta = np.sum(physical_coos[:, None, :, :, None] * shape_grads[None, :, :, None, :], axis=2,
                              keepdims=True)  # dx/deta
    # (nelem, quad_num, nodes_per_elem, dim, dim) -> (nelem, quad_num, 1, dim, dim)

    jacbian_det = np.squeeze(np.linalg.det(jacobian_dx_deta))  # det(J) (nelem, quad_num)
    jacobian_deta_dx = np.linalg.inv(jacobian_dx_deta)  # deta/dx (nelem, quad_num, 1, dim, dim)
    shape_grads_physical = (shape_grads[None, :, :, None, :] @ jacobian_deta_dx)[:, :, :, 0, :]
    JxW = jacbian_det * quad_weights[None, :]
    return shape_grads_physical, JxW


def get_A_b_FEM(XY, Elem_nodes, E, A, Gauss_Num_FEM, dim, elem_type, nodes_per_elem, dof_global, L):
    """ Compute FEM A matrix (stiffness) and b vector (force)
    """
    quad_num_FEM = Gauss_Num_FEM ** dim
    nelem = len(Elem_nodes)

    # A matrix ~ stiffness matrix
    shape_vals = get_shape_vals(Gauss_Num_FEM, dim, elem_type)  # (quad_num, nodes_per_elem)
    shape_grads_physical, JxW = get_shape_grads(Gauss_Num_FEM, dim, elem_type, XY, Elem_nodes)
    BTB = E[:, None, None, None] * A[:, None, None, None] * np.matmul(shape_grads_physical,
                                                                      np.transpose(shape_grads_physical, (0, 1, 3,
                                                                                                          2)))  # (nelem, quad_num, nodes_per_elem, nodes_per_elem)

    V = np.sum(BTB * JxW[:, :, None, None], axis=(1)).reshape(-1)  # (nelem, nodes_per_elem, nodes_per_elem) -> (1 ,)
    I = np.repeat(Elem_nodes, nodes_per_elem, axis=1).reshape(-1)
    J = np.repeat(Elem_nodes, nodes_per_elem, axis=0).reshape(-1)
    A_sp_scipy = csc_matrix((V, (I, J)), shape=(dof_global, dof_global))  # assemble into sparse matrix

    # b vector ~ force vector
    physical_coos = np.take(XY, Elem_nodes, axis=0)  # (nelem, nodes_per_elem, dim)
    XYs = np.sum(shape_vals[None, :, :, None] * physical_coos[:, None, :, :], axis=2)  # (nelem, quad_num, dim)
    body_force = A[:, None] * vv_b_fun(XYs, L).reshape(nelem, quad_num_FEM)  # (nelem, quad_num)
    v_vals = np.repeat(shape_vals[None, :, :], nelem, axis=0)  # (nelem, quad_num, nodes_per_elem)
    rhs_vals = np.sum(v_vals * body_force[:, :, None] * JxW[:, :, None], axis=1).reshape(
        -1)  # (nelem, nodes_per_elem) -> (nelem*nodes_per_elem)
    rhs = np.zeros(dof_global, dtype=np.double)
    rhs = rhs.at[Elem_nodes.reshape(-1)].add(rhs_vals)  # assemble
    return A_sp_scipy, rhs

