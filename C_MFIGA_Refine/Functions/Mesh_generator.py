from .common_imports import *

def uniform_mesh(L, nelem_x, dim, nodes_per_elem, elem_type, non_uniform_mesh_bool=False):
    """ Mesh generator
    --- Inputs ---
    L: length of the domain
    nelem_x: number of elements in x-direction
    dim: problem dimension
    nodes_per_elem: number of nodes in one elements
    elem_type: element type
    --- Outputs ---
    XY: nodal coordinates (nnode, dim)
    Elem_nodes: elemental nodes (nelem, nodes_per_elem)
    connectivity: elemental connectivity (nelem, node_per_elem*dim)
    nnode: number of nodes
    dof_global: global degrees of freedom
    """

    if elem_type == 'D1LN2N':  # 1D 2-node linear element
        nelem = nelem_x
        nnode = nelem + 1  # number of nodes
        dof_global = nnode * dim

        ## Nodes ##
        XY = onp.zeros([nnode, dim], dtype=onp.double)
        dx = L / nelem  # increment in the x direction

        n = 0  # This will allow us to go through rows in NL
        for i in range(1, nelem + 2):
            if i == 1 or i == nelem + 1:  # boundary nodes
                XY[n, 0] = (i - 1) * dx
            else:  # inside nodes
                XY[n, 0] = (i - 1) * dx
                if non_uniform_mesh_bool:
                    XY[n, 0] += onp.random.normal(0, 0.2) * dx  # for x values
            n += 1

        ## elements ##
        Elem_nodes = onp.zeros([nelem, nodes_per_elem], dtype=onp.int32)
        for j in range(1, nelem + 1):
            Elem_nodes[j - 1, 0] = j - 1
            Elem_nodes[j - 1, 1] = j

    return XY, Elem_nodes, nelem, nnode, dof_global
