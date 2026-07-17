import numpy as np
from math import comb
from itertools import combinations

# ============================================================
# 1. 构造开放型节点矢量
# ============================================================

def open_knot_vector(num_elems: int, degree: int, extra_knots=None):
    """
    构造一维开放型节点矢量。

    例如：
    degree = 2, num_elems = 4

    基本节点矢量为：
    [0,0,0, 0.25,0.5,0.75, 1,1,1]

    如果 extra_knots = [0.6]
    则会在局部插入一个额外节点：
    [0,0,0, 0.25,0.5,0.6,0.75, 1,1,1]

    参数
    ----
    num_elems : 参数域中原始单元数
    degree    : B 样条阶次 p
    extra_knots : 局部加密插入的额外节点

    返回
    ----
    knots : numpy array
    """
    if num_elems < 1:
        raise ValueError("num_elems must be >= 1")
    if degree < 1:
        raise ValueError("degree must be >= 1")

    # 原始内部节点，不含 0 和 1
    internal = list(np.linspace(0.0, 1.0,  num_elems + 1)[1:-1])

    # 局部加密节点
    if extra_knots is not None:
        internal += [float(k) for k in extra_knots if 0.0 < float(k) < 1.0]
    internal = sorted(internal)

    # 开放型节点矢量：首尾各重复 p+1 次
    knots = np.array(
        [0.0] * (degree + 1) + internal + [1.0] * (degree + 1), dtype=float)
    return knots

def num_basis(knots: np.ndarray, degree: int) -> int:
    """
    根据节点矢量长度计算 B 样条基函数个数。
    n_basis = len(knots) - degree - 1
    """
    return len(knots) - degree - 1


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


# ============================================================
# 3. 计算 B 样条再生点
# ============================================================

def elementary_symmetric_average(values, order: int) -> float:
    """
    计算 elementary symmetric average。
    对于 values = [a,b,c]

    order = 1:
        (a+b+c)/3

    order = 2:
        (ab+ac+bc)/3

    order = 3:
        abc

    这对应论文中 B 样条再生点的构造。
    """

    if order == 0:
        return 1.0

    values = list(values)

    s = 0.0
    for c in combinations(values, order):
        s += float(np.prod(c))

    return s / comb(len(values), order)


def reproducing_powers_for_basis(i: int, degree: int, knots: np.ndarray) -> np.ndarray:
    """
    计算第 i 个 B 样条基函数的混合再生点基向量 q_i。
    对 p 次 B 样条，相关节点为：
        knots[i+1], knots[i+2], ..., knots[i+p]

    注意 Python 是 0-based 索引，所以写作：
        knots[i+1 : i+degree+1]

    返回：
        q_i = [1,
               xi_i^[1],
               (xi_i^[2])^2,
               ...,
               (xi_i^[p])^p]

    这里直接存储的是：
        [(xi_i^[0])^0,
         (xi_i^[1])^1,
         (xi_i^[2])^2,
         ...
         (xi_i^[p])^p]

    也就是论文中的混合再生点向量。
    """

    relevant_knots = knots[i + 1: i + degree + 1]
    powers = [1.0]
    for l in range(1, degree + 1):
        powers.append(elementary_symmetric_average(relevant_knots, l))

    return np.array(powers, dtype=float)


