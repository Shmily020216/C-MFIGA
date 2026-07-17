import numpy as np

from open_knot_vector import num_basis

# ============================================================
# 2. 标准 Cox-de Boor B 样条基函数，用于对照验证
# ============================================================

def bspline_basis_one(i: int, p: int, xi: float, U: np.ndarray) -> float:
    """
    Cox-de Boor 递推公式计算单个 B 样条基函数 N_i^p(xi)。

    这是标准等几何基函数。
    后面我们会验证：再生核无网格形式得到的 Phi_i
    与这里的 N_i^p 完全一致。
    """

    if p == 0:
        left_closed = U[i] <= xi < U[i + 1]

        # 处理最右端 xi = 1 的特殊情况
        right_end = abs(xi - U[-1]) < 1e-14 and U[i] <= xi <= U[i + 1]

        return 1.0 if (left_closed or right_end) else 0.0

    val = 0.0

    den1 = U[i + p] - U[i]
    den2 = U[i + p + 1] - U[i + 1]

    if den1 > 1e-14:
        val += (xi - U[i]) / den1 * bspline_basis_one(i, p - 1, xi, U)

    if den2 > 1e-14:
        val += (U[i + p + 1] - xi) / den2 * bspline_basis_one(i + 1, p - 1, xi, U)

    return val


def bspline_basis_derivative_one(i: int, p: int, xi: float, U: np.ndarray) -> float:
    """
    Cox-de Boor B 样条基函数的一阶导数。
    """

    if p == 0:
        return 0.0

    val = 0.0

    den1 = U[i + p] - U[i]
    den2 = U[i + p + 1] - U[i + 1]

    if den1 > 1e-14:
        val += p / den1 * bspline_basis_one(i, p - 1, xi, U)

    if den2 > 1e-14:
        val -= p / den2 * bspline_basis_one(i + 1, p - 1, xi, U)

    return val


def bspline_basis_all(xi: float, degree: int, knots: np.ndarray):
    """
    计算所有 B 样条基函数值。
    """
    n = num_basis(knots, degree)
    return np.array([bspline_basis_one(i, degree, xi, knots) for i in range(n)])


def bspline_derivative_all(xi: float, degree: int, knots: np.ndarray):
    """
    计算所有 B 样条基函数对 xi 的导数。
    """
    n = num_basis(knots, degree)
    return np.array([bspline_basis_derivative_one(i, degree, xi, knots) for i in range(n)])
