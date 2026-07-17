"""Public API for the unified C-HiDeNN / C-MFIGA benchmark."""

from . import C_HiDeNN
from . import C_MFIGA
from . import Error as _Error
from . import FEM_shape_KF as _FEM_shape_KF

from .common_imports import *
from .C_HiDeNN import *
from .C_MFIGA import (
    degree_from_mbasis,
    open_knot_vector,
    bspline_basis_all,
    bspline_derivative_all,
    bspline_second_derivative_all,
    build_mfiga_patch,
    evaluate_mfiga_patch,
    evaluate_mfiga_patch_second_derivative,
    evaluate_global_c_mfiga_basis,
    get_C_MFIGA_shape_fun,
    get_A_b_C_MFIGA,
    get_RKIGA_shape_fun,
    get_A_b_RKIGA,
)
from .second_layer_state import (
    SecondLayerState1D,
    initialize_second_layer,
    refine_second_layer,
)
from .C_MFIGA_refinement import (
    evaluate_global_second_layer_basis,
    evaluate_global_second_layer_second_derivative,
    second_layer_partition_errors,
    find_second_layer_dof,
    apply_dirichlet_constraints,
    get_second_layer_relative_errors,
    estimate_second_layer_element_errors,
    select_second_layer_refinement_point,
    adaptive_refine_second_layer,
    get_A_b_C_MFIGA_second_layer,
)
from .FEM_shape_KF import *
from .Gauss_quadratures import *
from .Mesh_generator import *
from .Error import *


def configure_problem_globals(**kwargs):
    """Give every numerical layer the same problem functions and dimension."""
    for module in (C_HiDeNN, C_MFIGA, _Error, _FEM_shape_KF):
        for name, value in kwargs.items():
            setattr(module, name, value)
