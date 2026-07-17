from .common_imports import *
from .FEM_shape_KF import get_shape_vals, get_shape_grads

# HiDeNN-FEM automatic r-adaptivity
def get_PE(u, XY, Elem_nodes, Gauss_Num_FEM, dim, elem_type, nodes_per_elem, dof_global, E, A, L):
    """ Compute potential energy (PE) for HiDeNN-FEM
    """
    quad_num_FEM = Gauss_Num_FEM ** dim
    nelem = len(Elem_nodes)

    shape_vals = get_shape_vals(Gauss_Num_FEM, dim, elem_type)  # (quad_num, nodes_per_elem)
    shape_grads_physical, JxW = get_shape_grads(Gauss_Num_FEM, dim, elem_type, XY,
                                                Elem_nodes)  # (nelem, quad_num, nodes_per_elem, dim)

    # Strain energy
    u_coos = np.take(u, Elem_nodes, axis=0)  # (nelem, nodes_per_elem)
    Grad_uh = np.squeeze(
        np.sum(shape_grads_physical[:, :, :, :] * u_coos[:, None, :, None], axis=2))  # (nelem, quad_num)
    U = 0.5 * E * A * np.sum(Grad_uh ** 2 * JxW)

    # Virtual work
    uh = np.sum(shape_vals[None, :, :] * u_coos[:, None, :], axis=2)  # (nelem, quad_num)
    physical_coos = np.take(XY, Elem_nodes, axis=0)  # (nelem, nodes_per_elem, dim)
    XYs = np.sum(shape_vals[None, :, :, None] * physical_coos[:, None, :, :], axis=2)  # (nelem, quad_num, dim)
    body_force = vv_b_fun(XYs, L).reshape(nelem, quad_num_FEM)  # (nelem, quad_num)
    W = np.sum(A * body_force * uh * JxW)

    return U - W

# Convolution HiDeNN (or C-FEM)
# Compute adjacency matrix of graph theory
def get_adj_mat(Elem_nodes, nnode, s_patch):
    """ Use graph theory to get nodal connectivity information
    --- Outputs ---
    indices, indptr: sparse matrix pointers
    """
    # get adjacency matrix of graph theory based on nodal connectivity
    adj_rows, adj_cols = [], []
    # self connection
    for inode in range(nnode):
        adj_rows += [inode]
        adj_cols += [inode]

    for ielem, elem_nodes in enumerate(Elem_nodes):
        for (inode, jnode) in combinations(list(elem_nodes), 2):
            adj_rows += [inode, jnode]
            adj_cols += [jnode, inode]
    adj_values = onp.ones(len(adj_rows), dtype=onp.int32)
    adj_rows = onp.array(adj_rows, dtype=onp.int32)
    adj_cols = onp.array(adj_cols, dtype=onp.int32)

    # build sparse matrix
    adj_sp = csc_matrix((adj_values,
                         (adj_rows, adj_cols)),
                        shape=(nnode, nnode))
    adj_s = csc_matrix((adj_values,
                        (adj_rows, adj_cols)),
                       shape=(nnode, nnode))

    # compute s th power of the adjacency matrix to get s th order of connectivity
    for itr in range(s_patch - 1):
        adj_s = adj_s.dot(adj_sp)

    indices = adj_s.indices
    indptr = adj_s.indptr

    return indices, indptr

# Get patch information
def get_dex_max(indices, indptr, s_patch, Elem_nodes, nelem, nodes_per_elem, dim):  # delete d_c, XY, nnode
    """ Pre-compute the maximum number of elemental patch nodes (edex_max) and nodal patch nodes (ndex_max)
    """
    edex_max = (2 + 2 * s_patch) ** dim  # estimated value of edex_max
    edexes = onp.zeros(nelem, dtype=onp.int32)  # (num_elements, )
    ndexes = onp.zeros((nelem, nodes_per_elem), dtype=onp.int32)  # static, (nelem, nodes_per_elem)

    for ielem, elem_nodes in enumerate(Elem_nodes):
        if len(elem_nodes) == 2 and dim == 1:  # 1D Linear element
            nodal_patch_nodes0 = indices[indptr[elem_nodes[0]]: indptr[elem_nodes[0] + 1]]  # global index, # node_idx 0
            nodal_patch_nodes1 = indices[indptr[elem_nodes[1]]: indptr[elem_nodes[1] + 1]]  # global index
            ndexes[ielem, :] = onp.array([len(nodal_patch_nodes0), len(nodal_patch_nodes1)])
            elemental_patch_nodes = onp.unique(onp.concatenate((nodal_patch_nodes0, nodal_patch_nodes1)))

        edexes[ielem] = len(elemental_patch_nodes)
    edex_max = onp.max(edexes)
    ndex_max = onp.max(ndexes)
    return edex_max, ndex_max

def get_patch_info(indices, indptr, edex_max, ndex_max, Elem_nodes, nelem, nodes_per_elem,
                   dim):  # for block, delete s_patch, d_c, XY
    """ Compute patch information for given elements
    --- Outputs ---
    """
    # Assign memory to variables
    ## Elemental patch
    Elemental_patch_nodes_st = onp.zeros((nelem, edex_max), dtype=onp.int32)  # edex_max should be grater than 100!
    edexes = onp.zeros(nelem, dtype=onp.int32)  # (num_elements, )
    ## Nodal patch
    Nodal_patch_nodes_st = (-1) * onp.ones((nelem, nodes_per_elem, ndex_max),
                                           dtype=onp.int32)  # static, (nelem, nodes_per_elem, ndex_max)
    Nodal_patch_nodes_bool = onp.zeros((nelem, nodes_per_elem, ndex_max),
                                       dtype=onp.int32)  # static, (nelem, nodes_per_elem, ndex_max)
    Nodal_patch_nodes_idx = (-1) * onp.ones((nelem, nodes_per_elem, ndex_max),
                                            dtype=onp.int32)  # static, (nelem, nodes_per_elem, ndex_max)
    ndexes = onp.zeros((nelem, nodes_per_elem), dtype=onp.int32)  # static, (nelem, nodes_per_elem)

    for ielem, elem_nodes in enumerate(Elem_nodes):

        # 1. for loop: nodal_patch_nodes in global nodal index
        for inode_idx, inode in enumerate(elem_nodes):
            nodal_patch_nodes = onp.sort(
                indices[indptr[elem_nodes[inode_idx]]: indptr[elem_nodes[inode_idx] + 1]])  # global index
            ndex = len(nodal_patch_nodes)
            ndexes[ielem, inode_idx] = ndex
            Nodal_patch_nodes_st[ielem, inode_idx, :ndex] = nodal_patch_nodes  # global nodal index
            Nodal_patch_nodes_bool[ielem, inode_idx, :ndex] = onp.where(nodal_patch_nodes >= 0, 1, 0)

        # 2. get elemental_patch_nodes
        if len(elem_nodes) == 2 and dim == 1:  # 1D Linear element
            elemental_patch_nodes = onp.unique(onp.concatenate((Nodal_patch_nodes_st[ielem, 0, :ndexes[ielem, 0]],
                                                                Nodal_patch_nodes_st[
                                                                    ielem, 1, :ndexes[ielem, 1]])))  # node_idx 1

        edex = len(elemental_patch_nodes)
        edexes[ielem] = edex
        Elemental_patch_nodes_st[ielem, :edex] = elemental_patch_nodes

        # 3. for loop: get nodal_patch_nodes_idx
        for inode_idx, inode in enumerate(elem_nodes):
            nodal_patch_nodes_idx = onp.searchsorted(
                elemental_patch_nodes, Nodal_patch_nodes_st[ielem, inode_idx, :ndexes[ielem, inode_idx]])  # local index
            Nodal_patch_nodes_idx[ielem, inode_idx, :ndexes[ielem, inode_idx]] = nodal_patch_nodes_idx

    # Convert everything to device array
    Elemental_patch_nodes_st = np.array(Elemental_patch_nodes_st)
    edexes = np.array(edexes)
    Nodal_patch_nodes_st = np.array(Nodal_patch_nodes_st)
    Nodal_patch_nodes_bool = np.array(Nodal_patch_nodes_bool)
    Nodal_patch_nodes_idx = np.array(Nodal_patch_nodes_idx)
    ndexes = np.array(ndexes)

    return Elemental_patch_nodes_st, edexes, Nodal_patch_nodes_st, Nodal_patch_nodes_bool, Nodal_patch_nodes_idx, ndexes

# Compute radial basis functions
@partial(jax.jit, static_argnames=['ndex_max', 'mbasis'])  # This will slower the function
def Compute_RadialBasis_1D(xy, xv, ndex, ndex_max, nodal_patch_nodes_bool,
                           a_dil, mbasis=0):
    """
    --- Inputs ---
    # xy: point of interest
    # xv: nodal coordinates of patch nodes. ()
    # ndex: number of nodes in the nodal patch
    # ndex_max: max of ndex, precomputed value
    # nodal_patch_nodes_bool: boolean vector that tells ~~~
    # a_dil: dilation parameter for cubic spline
    # mbasis: number of polynomial terms
    """

    RP = np.zeros(ndex_max + mbasis, dtype=np.double)
    for i in range(ndex_max):
        ndex_bool = nodal_patch_nodes_bool[i]
        zI = np.linalg.norm(xy - xv[i]) / a_dil  # by defining support domain, zI is bounded btw 0 and 1.

        bool1 = np.ceil(0.50001 - zI)  # returns 1 when 0 < zI <= 0.5 and 0 when 0.5 < zI <1
        bool2 = np.ceil(zI - 0.50001)  # returns 0 when 0 < zI <= 0.5 and 1 when 0.5 < zI <1
        bool3 = np.heaviside(1 - zI, 1)  # returns 1 when zI <= 1 // 0 when 1 < zI

        # Cubic spline
        RP = RP.at[i].add(((2 / 3 - 4 * zI ** 2 + 4 * zI ** 3) * bool1 +  # phi_i
                           (4 / 3 - 4 * zI + 4 * zI ** 2 - 4 / 3 * zI ** 3) * bool2) * bool3 * ndex_bool)  # phi_i

    if dim == 1:
        if mbasis > 0:  # 1st
            RP = RP.at[ndex].set(1)  # N
            RP = RP.at[ndex + 1].set(xy[0])  # N
        if mbasis > 2:  # 2nd
            RP = RP.at[ndex + 2].set(xy[0] ** 2)  # N
        if mbasis > 3:  # 3nd
            RP = RP.at[ndex + 3].set(xy[0] ** 3)  # N

    return RP


@partial(jax.jit, static_argnames=['ndex_max', 'mbasis'])  # This will slower the function
def Compute_RadialBasis(xy, xv, ndex, ndex_max, nodal_patch_nodes_bool,
                        a_dil, mbasis=0):
    RP = np.zeros((ndex_max + mbasis, 1 + dim), dtype=np.double)

    for i in range(ndex_max):
        ndex_bool = nodal_patch_nodes_bool[i]
        zI = np.linalg.norm(xy - xv[i]) / a_dil  # by defining support domain, zI is bounded btw 0 and 1.

        bool1 = np.ceil(0.50001 - zI)  # returns 1 when 0 < zI <= 0.5 and 0 when 0.5 < zI <1
        bool2 = np.ceil(zI - 0.50001)  # returns 0 when 0 < zI <= 0.5 and 1 when 0.5 < zI <1
        bool3 = np.heaviside(1 - zI, 1)  # returns 1 when zI <= 1 // 0 when 1 < zI

        # Cubic spline
        RP = RP.at[i, 0].add(((2 / 3 - 4 * zI ** 2 + 4 * zI ** 3) * bool1 +  # phi_i
                              (4 / 3 - 4 * zI + 4 * zI ** 2 - 4 / 3 * zI ** 3) * bool2) * bool3 * ndex_bool)  # phi_i
        dzIdx = (xy[0] - xv[i, 0]) / (a_dil ** 2 * zI)
        RP = RP.at[i, 1].add(((-8 * zI + 12 * zI ** 2) * dzIdx * bool1 +  # phi_i,x
                              (-4 + 8 * zI - 4 * zI ** 2) * dzIdx * bool2) * bool3 * ndex_bool)  # phi_i,x

    if mbasis > 0:  # 1st
        RP = RP.at[ndex, 0].set(1)  # N
        RP = RP.at[ndex + 1, 0].set(xy[0])  # N

        RP = RP.at[ndex + 1, 1].set(1)  # dNdx

    if mbasis > 2:  # 2nd
        RP = RP.at[ndex + 2, 0].set(xy[0] ** 2)  # N
        RP = RP.at[ndex + 2, 1].set(2 * xy[0])  # dNdx

    if mbasis > 3:  # 3nd
        RP = RP.at[ndex + 3, 0].set(xy[0] ** 3)  # N
        RP = RP.at[ndex + 3, 1].set(3 * xy[0] ** 2)  # dNdx

    return RP

# Compute assembled moment matrix G and vectorize
def get_G(ndex, nodal_patch_nodes, nodal_patch_nodes_bool, XY, ndex_max, a_dil, mbasis):
    # nodal_patch_nodes_bool: (ndex_max,)
    G = np.zeros((ndex_max + mbasis, ndex_max + mbasis), dtype=np.double)
    xv = XY[nodal_patch_nodes, :]

    # Build RP
    for idx, (X, ndex_bool) in enumerate(zip(xv, nodal_patch_nodes_bool)):
        RP = Compute_RadialBasis_1D(X, xv, ndex, ndex_max, nodal_patch_nodes_bool,
                                    a_dil, mbasis)  # (edex_max,) but only 'ndex+1' nonzero terms
        G = G.at[:, idx].set(RP * ndex_bool)

        # Make symmetric matrix
    G = np.tril(G) + np.triu(G.T, 1)

    # Build diagonal terms to nullify dimensions
    for idx, ndex_bool in enumerate(nodal_patch_nodes_bool):
        G = G.at[idx + mbasis, idx + mbasis].add(abs(ndex_bool - 1))
    return G  # G matrix


vv_get_G = jax.vmap(jax.vmap(get_G, in_axes=(0, 0, 0, None, None, None, None)),
                    in_axes=(0, 0, 0, None, None, None, None))

# Compute convolution patch function W (or Phi) and vectorize
@partial(jax.jit, static_argnames=['ndex_max', 'edex_max', 'a_dil', 'mbasis', 'dim'])  # must
def get_Phi(G, nodal_patch_nodes, nodal_patch_nodes_bool, nodal_patch_nodes_idx, ndex, shape_val, elem_nodes,
            XY, ndex_max, edex_max, a_dil, mbasis, dim):  # 7

    xy_elem = XY[elem_nodes, :]  # (nodes_per_elem, dim)
    xv = XY[nodal_patch_nodes, :]

    xy = np.sum(shape_val[:, None] * xy_elem, axis=0, keepdims=False)
    RP = Compute_RadialBasis(xy, xv, ndex, ndex_max, nodal_patch_nodes_bool,
                             a_dil, mbasis)
    phi_org = np.linalg.solve(G.T, RP)[:ndex_max, :] * nodal_patch_nodes_bool[:, None]
    phi = np.zeros((edex_max + 1, 1 + dim))  # trick, add dummy node at the end
    # print(phi_org.shape)
    phi = phi.at[nodal_patch_nodes_idx, :].set(phi_org)
    phi = phi[:edex_max, :]  # trick, delete dummy node

    return phi


vvv_get_Phi = jax.vmap(
    jax.vmap(jax.vmap(get_Phi, in_axes=(0, 0, 0, 0, 0, None, None, None, None, None, None, None, None)),
             in_axes=(None, None, None, None, None, 0, None, None, None, None, None, None, None)),
    in_axes=(0, 0, 0, 0, 0, None, 0, None, None, None, None, None, None))

# Compute C-HiDeNN shape function and shape function gradients
def get_CFEM_shape_fun(elem_idx, nelem_per,
                       XY, XY_host, Elem_nodes, Elem_nodes_host, shape_vals, Gauss_Num, dim, elem_type, nodes_per_elem,
                       indices, indptr, s_patch, edex_max, ndex_max,
                       a_dil, mbasis):
    # Define parameters
    quad_num = Gauss_Num ** dim
    elem_idx_host = onp.array(elem_idx)  # cpu
    elem_idx = np.array(elem_idx)  # gpu
    Elem_nodes_host = Elem_nodes_host[elem_idx_host]  # cpu
    Elem_nodes = Elem_nodes[elem_idx]  # gpu
    shape_grads_physical, JxW = get_shape_grads(Gauss_Num, dim, elem_type, XY, Elem_nodes)  # gpu

    # Get patch information
    (Elemental_patch_nodes_st, edexes,
     Nodal_patch_nodes_st, Nodal_patch_nodes_bool, Nodal_patch_nodes_idx, ndexes
     ) = get_patch_info(indices, indptr, edex_max, ndex_max, Elem_nodes_host, nelem_per, nodes_per_elem, dim)

    # Compute assembled moment matrix G
    Gs = vv_get_G(ndexes, Nodal_patch_nodes_st, Nodal_patch_nodes_bool, XY, ndex_max, a_dil, mbasis)
    # Gs: (nelem, nodes_per_elem, ndex_max+mbasis, ndex_max+mbasis)

    # Compute convolution patch functions
    # Phi: [nelem_per, quad_num, nodes_per_elem, edex_max, 1+dim]
    Phi = vvv_get_Phi(Gs, Nodal_patch_nodes_st, Nodal_patch_nodes_bool, Nodal_patch_nodes_idx, ndexes, shape_vals,
                      Elem_nodes,
                      XY, ndex_max, edex_max, a_dil, mbasis, dim)
    N_til = np.sum(shape_vals[None, :, :, None] * Phi[:, :, :, :, 0], axis=2)  # (nelem, quad_num, edex_max)
    Grad_N_til = (np.sum(shape_grads_physical[:, :, :, None, :] * Phi[:, :, :, :, :1], axis=2)
                  + np.sum(shape_vals[None, :, :, None, None] * Phi[:, :, :, :, 1:], axis=2))

    # Check partition of unity
    if not (np.allclose(np.sum(N_til, axis=2), np.ones((nelem_per, quad_num), dtype=np.double)) and
            np.allclose(np.sum(Grad_N_til, axis=2), np.zeros((nelem_per, quad_num, dim), dtype=np.double))):
        print(f"PoU Check failed at element {elem_idx[0]}~{elem_idx[-1]}")
        PoU_Check_N = (np.linalg.norm(np.sum(N_til, axis=2) - np.ones((nelem_per, quad_num), dtype=np.float64)) ** 2 / (
                    nelem_per * quad_num)) ** 0.5
        PoU_Check_Grad_N = (np.linalg.norm(np.sum(Grad_N_til, axis=2)) ** 2 / (nelem_per * quad_num * dim)) ** 0.5
        print(f'PoU check N / Grad_N: {PoU_Check_N:.4e} / {PoU_Check_Grad_N:.4e}')

    return N_til, Grad_N_til, JxW, Elemental_patch_nodes_st, Elem_nodes


# CFEM global stiffness and force vector builder
def get_A_b_CFEM(XY, XY_host, Elem_nodes, Elem_nodes_host, E, A, Gauss_Num_CFEM, dim, elem_type, nodes_per_elem,
                 indices, indptr, s_patch, edex_max, ndex_max, a_dil, mbasis, L):
    quad_num_CFEM = Gauss_Num_CFEM ** dim
    nelem = len(Elem_nodes)
    dof_global = len(XY) * dim
    shape_vals = get_shape_vals(Gauss_Num_CFEM, dim, elem_type)  # (quad_num, nodes_per_elem)

    # A matrix ~ stiffness matrix
    (N_til, Grad_N_til, JxW,
     Elemental_patch_nodes_st, Elem_nodes) = get_CFEM_shape_fun(onp.arange(nelem), nelem,
                                                                XY, XY_host, Elem_nodes, Elem_nodes_host, shape_vals,
                                                                Gauss_Num_CFEM, dim, elem_type, nodes_per_elem,
                                                                indices, indptr, s_patch, edex_max, ndex_max,
                                                                a_dil, mbasis)

    BTB = E[:, None, None, None] * A[:, None, None, None] * np.matmul(Grad_N_til, np.transpose(Grad_N_til, (0, 1, 3,
                                                                                                            2)))  # (nelem, quad_num, edex_max, edex_max)
    V = np.sum(BTB * JxW[:, :, None, None], axis=(1)).reshape(-1)  # (nelem, nodes_per_elem, nodes_per_elem) -> (1 ,)
    I = np.repeat(Elemental_patch_nodes_st, edex_max, axis=1).reshape(-1)
    J = np.repeat(Elemental_patch_nodes_st, edex_max, axis=0).reshape(-1)
    A_sp_scipy = csc_matrix((V, (I, J)), shape=(dof_global, dof_global))

    # b vector ~ force vector
    physical_coos = np.take(XY, Elem_nodes, axis=0)  # (nelem, nodes_per_elem, dim)
    XYs = np.sum(shape_vals[None, :, :, None] * physical_coos[:, None, :, :], axis=2)
    body_force = A[:, None] * vv_b_fun(XYs, L).reshape(nelem, quad_num_CFEM)
    rhs_vals = np.sum(N_til * body_force[:, :, None] * JxW[:, :, None], axis=1).reshape(
        -1)  # (nelem, nodes_per_elem) -> (nelem*nodes_per_elem)
    rhs = np.zeros(dof_global, dtype=np.double)
    rhs = rhs.at[Elemental_patch_nodes_st.reshape(-1)].add(rhs_vals)  # assemble

    return A_sp_scipy, rhs


# Explicit method names used by the unified comparison driver.  The original
# CFEM names remain available for compatibility with the tutorial code.
get_C_HiDeNN_shape_fun = get_CFEM_shape_fun
get_A_b_C_HiDeNN = get_A_b_CFEM
