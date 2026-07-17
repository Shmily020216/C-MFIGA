
from math import comb
from itertools import combinations
import numpy as np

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
