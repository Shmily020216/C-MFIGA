
import numpy as np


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
