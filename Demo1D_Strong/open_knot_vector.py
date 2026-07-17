
import numpy as np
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
    internal = list(np.linspace(0.0, 1.0, num_elems + 1)[1:-1])

    # 局部加密节点
    if extra_knots is not None:
        internal += [float(k) for k in extra_knots if 0.0 < float(k) < 1.0]

    internal = sorted(internal)

    # 开放型节点矢量：首尾各重复 p+1 次
    knots = np.array(
        [0.0] * (degree + 1) + internal + [1.0] * (degree + 1),
        dtype=float
    )

    return knots


def num_basis(knots: np.ndarray, degree: int) -> int:
    """
    根据节点矢量长度计算 B 样条基函数个数。

    n_basis = len(knots) - degree - 1
    """
    return len(knots) - degree - 1


