
import numpy as np
from bspline import num_basis,  reproducing_powers_for_basis

# ============================================================
# 4. 再生核无网格等几何形函数
# ============================================================

def monomial_vector(xi: float, degree: int) -> np.ndarray:
    """ p(xi) = [1, xi, xi^2, ..., xi^p]^T """
    return np.array([xi ** k for k in range(degree + 1)], dtype=float)

def monomial_derivative_vector(xi: float, degree: int) -> np.ndarray:
    """ d p(xi) / d xi """
    d = np.zeros(degree + 1, dtype=float)
    for k in range(1, degree + 1):
        d[k] = k * xi ** (k - 1)
    return d

def monomial_second_derivative_vector(xi: float, degree: int) -> np.ndarray:
    """
    d^2 p(xi) / d xi^2
    """
    d2 = np.zeros(degree + 1, dtype=float)
    for k in range(2, degree + 1):
        d2[k] = k * (k - 1) * xi ** (k - 2)
    return d2


def active_basis_indices(xi: float, degree: int, knots: np.ndarray):
    """
    找出当前 xi 所在 knot span 内的 p+1 个活动基函数。
    对于 p 次 B 样条，一个非零 knot span 内有 p+1 个非零基函数。
    这也对应无网格等几何中当前点的局部支持节点。
    """
    n = num_basis(knots, degree)
    # 右端点特殊处理
    if abs(xi - knots[-1]) < 1e-14:
        span = n - 1
    else:
        span = int(np.searchsorted(knots, xi, side="right") - 1)
        span = max(degree, min(span, n - 1))
    active = list(range(span - degree, span + 1))
    return [i for i in active if 0 <= i < n]


def rk_iga_shape_1d(xi: float, degree: int, knots: np.ndarray):
    """
    计算一维再生核无网格等几何形函数 Phi_I(xi)
    以及其导数 dPhi_I/dxi。
    核心公式：
        Phi_I(xi) = p^T(xi) M^{-1} q_I w_I

    其中：
        q_I = [1, xi_I^[1], (xi_I^[2])^2, ..., (xi_I^[p])^p]^T
        M = sum_I q_I q_I^T w_I

    这里教学版取局部核权重 w_I = 1。
    在每个 knot span 内，活动节点数正好是 p+1，
    因此该公式会精确退化为 B 样条基函数。
    """

    active = active_basis_indices(xi, degree, knots)
    if len(active) != degree + 1:
        raise RuntimeError(
            f"活动基函数数量错误: {len(active)} != degree+1, xi={xi}, active={active}"
        )
    # Q 的每一列是一个 q_I
    Q = np.column_stack(
        [reproducing_powers_for_basis(i, degree, knots) for i in active]
    )

    # 教学版核权重，取单位阵
    W = np.eye(degree + 1)

    # 矩量矩阵
    M = Q @ W @ Q.T

    # A = M^{-1} Q W
    A = np.linalg.solve(M, Q @ W)

    p_x = monomial_vector(xi, degree)
    dp_x = monomial_derivative_vector(xi, degree)

    phi_local = p_x @ A
    dphi_dxi_local = dp_x @ A

    n = num_basis(knots, degree)

    phi = np.zeros(n)
    dphi_dxi = np.zeros(n)

    phi[active] = phi_local
    dphi_dxi[active] = dphi_dxi_local

    return phi, dphi_dxi, active


def rk_iga_shape_1d_second(xi: float, degree: int, knots: np.ndarray):
    """
    计算一维 RK-IGA 形函数及其一阶、二阶参数导数。

    强形式配点需要直接使用 -d^2 Phi_I / dx^2，因此这里在原
    rk_iga_shape_1d 的基础上额外返回 d2Phi_I/dxi2。
    """

    active = active_basis_indices(xi, degree, knots)

    if len(active) != degree + 1:
        raise RuntimeError(
            f"活动基函数数量错误: {len(active)} != degree+1, xi={xi}, active={active}"
        )

    Q = np.column_stack(
        [reproducing_powers_for_basis(i, degree, knots) for i in active]
    )
    W = np.eye(degree + 1)
    M = Q @ W @ Q.T
    A = np.linalg.solve(M, Q @ W)

    p_x = monomial_vector(xi, degree)
    dp_x = monomial_derivative_vector(xi, degree)
    d2p_x = monomial_second_derivative_vector(xi, degree)

    phi_local = p_x @ A
    dphi_dxi_local = dp_x @ A
    d2phi_dxi2_local = d2p_x @ A

    n = num_basis(knots, degree)

    phi = np.zeros(n)
    dphi_dxi = np.zeros(n)
    d2phi_dxi2 = np.zeros(n)

    phi[active] = phi_local
    dphi_dxi[active] = dphi_dxi_local
    d2phi_dxi2[active] = d2phi_dxi2_local

    return phi, dphi_dxi, d2phi_dxi2, active


# ============================================================
# 5. 积分区间
# ============================================================

def unique_nonzero_knot_spans(knots: np.ndarray):
    """
    返回所有非零长度 knot span。
    这些 span 就是等几何分析中的参数单元。
    """
    spans = []

    for a, b in zip(knots[:-1], knots[1:]):
        if b - a > 1e-14:
            spans.append((float(a), float(b)))

    return spans

