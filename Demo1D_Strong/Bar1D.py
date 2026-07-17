import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from bspline_basis import bspline_basis_all, bspline_derivative_all
from monomial_vector import rk_iga_shape_1d, rk_iga_shape_1d_second
from open_knot_vector import num_basis, open_knot_vector
from unique_nonzero_knot_spans import unique_nonzero_knot_spans

# ============================================================
# 6. 一维 Poisson / 杆问题
# ============================================================

def exact_u(x, L=1.0):
    """
    精确解 u(x) = sin(pi*x/L)
    """
    return np.sin(np.pi * x / L)


def exact_du(x, L=1.0):
    """
    精确解导数 du/dx
    """
    return (np.pi / L) * np.cos(np.pi * x / L)


def source_f(x, L=1.0):
    """
    对 -u'' = f

    若 u = sin(pi*x/L)，则：

        f = (pi/L)^2 sin(pi*x/L)
    """
    return (np.pi / L) ** 2 * np.sin(np.pi * x / L)


def assemble_poisson_1d(degree: int, knots: np.ndarray, L: float = 1.0, quad_order: int = None):
    """
    组装一维 Poisson 方程刚度矩阵和荷载向量：

        K_ij = integral dPhi_i/dx * dPhi_j/dx dx

        F_i  = integral Phi_i * f dx

    几何映射取最简单情况：

        x = L * xi

    因此：

        dx/dxi = L

        dPhi/dx = dPhi/dxi / L
    """

    n  = num_basis(knots, degree)
    K = lil_matrix((n, n), dtype=float)
    F  = np.zeros(n, dtype=float)

    if quad_order is None:
        quad_order = degree + 2

    gp, gw = np.polynomial.legendre.leggauss(quad_order)

    for a, b in unique_nonzero_knot_spans(knots):

        for r, wr in zip(gp, gw):

            # 从 [-1,1] 映射到 [a,b]
            xi = 0.5 * ((b - a) * r + (a + b))
            w_xi = 0.5 * (b - a) * wr

            x = L * xi
            J = L

            phi, dphi_dxi, active = rk_iga_shape_1d(xi, degree, knots)

            dphi_dx = dphi_dxi / J

            # dx = J dxi
            w_phys = w_xi * J

            for i in active:
                F[i] += phi[i] * source_f(x, L) * w_phys

                for j in active:
                    K[i, j] += dphi_dx[i] * dphi_dx[j] * w_phys

    return K.tocsr(), F


def greville_points(knots: np.ndarray, degree: int) -> np.ndarray:
    """
    计算 B 样条/RK-IGA 配点常用的 Greville 点。

    对第 i 个基函数：

        xi_i = average(knots[i+1], ..., knots[i+p])

    开放型节点矢量下，首尾 Greville 点分别是 0 和 1，
    可以自然用于强制施加 Dirichlet 边界条件。
    """

    if degree < 1:
        raise ValueError("degree must be >= 1")

    n = num_basis(knots, degree)
    return np.array(
        [np.mean(knots[i + 1: i + degree + 1]) for i in range(n)],
        dtype=float,
    )


def assemble_poisson_1d_strong(degree: int, knots: np.ndarray, L: float = 1.0):
    """
    用强形式配点法组装一维 Poisson 方程：

        -u''(x) = f(x)

    离散后每个内部配点满足：

        -sum_j d_j * d2Phi_j/dx2 = f(x_i)

    首尾两行直接施加：

        u(0) = 0, u(L) = 0
    """

    if degree < 2:
        raise ValueError("strong-form Poisson solve requires degree >= 2")

    n = num_basis(knots, degree)
    K = lil_matrix((n, n), dtype=float)
    F = np.zeros(n, dtype=float)

    collocation_points = greville_points(knots, degree)
    J = L

    for row, xi in enumerate(collocation_points):
        x = L * xi

        if row == 0 or row == n - 1:
            K[row, row] = 1.0
            F[row] = exact_u(x, L)
            continue

        _, _, d2phi_dxi2, active = rk_iga_shape_1d_second(xi, degree, knots)
        d2phi_dx2 = d2phi_dxi2 / (J ** 2)

        for j in active:
            K[row, j] = -d2phi_dx2[j]

        F[row] = source_f(x, L)

    return K.tocsr(), F, collocation_points


def apply_dirichlet(K, F, bc):
    """
    施加强制边界条件。

    对于开放型 B 样条，端点具有插值性，
    因此可以直接对首尾控制系数施加 Dirichlet 条件。

    bc 是字典，例如：
        {0: 0.0, n-1: 0.0}
    """

    K = K.tolil(copy=True)
    F = F.copy()

    for dof, value in bc.items():

        col = K[:, dof].toarray().ravel()

        # 右端项修正
        F -= col * value

        # 清零行列
        K[:, dof] = 0.0
        K[dof, :] = 0.0

        K[dof, dof] = 1.0
        F[dof] = value

    return K.tocsr(), F


def solve_poisson_1d(degree=2, num_elems=8, extra_knots=None, L=1.0, form="strong"):
    """
    求解一维 Poisson 问题。
    """

    knots = open_knot_vector(num_elems, degree, extra_knots=extra_knots)

    if form == "strong":
        K_bc, F_bc, _ = assemble_poisson_1d_strong(degree, knots, L=L)
    elif form == "weak":
        K, F = assemble_poisson_1d(degree, knots, L=L)

        n = num_basis(knots, degree)

        # u(0)=0, u(1)=0
        K_bc, F_bc = apply_dirichlet(K, F, {0: 0.0, n - 1: 0.0})
    else:
        raise ValueError("form must be 'strong' or 'weak'")

    d = spsolve(K_bc, F_bc)

    return knots, d


# ============================================================
# 7. 误差计算
# ============================================================

def compute_errors(degree, knots, d, L=1.0, quad_order=None):
    """
    计算相对 L2 误差和 H1 半范数误差。
    """

    if quad_order is None:
        quad_order = degree + 3

    gp, gw = np.polynomial.legendre.leggauss(quad_order)

    e_l2 = 0.0
    e_h1 = 0.0

    norm_l2 = 0.0
    norm_h1 = 0.0

    for a, b in unique_nonzero_knot_spans(knots):

        for r, wr in zip(gp, gw):

            xi = 0.5 * ((b - a) * r + (a + b))
            w_xi = 0.5 * (b - a) * wr

            x = L * xi
            J = L

            phi, dphi_dxi, _ = rk_iga_shape_1d(xi, degree, knots)

            dphi_dx = dphi_dxi / J

            uh = phi @ d
            duh = dphi_dx @ d

            ue = exact_u(x, L)
            due = exact_du(x, L)

            w_phys = w_xi * J

            e_l2 += (uh - ue) ** 2 * w_phys
            e_h1 += (duh - due) ** 2 * w_phys

            norm_l2 += ue ** 2 * w_phys
            norm_h1 += due ** 2 * w_phys

    rel_l2 = np.sqrt(e_l2 / norm_l2)
    rel_h1 = np.sqrt(e_h1 / norm_h1)

    return rel_l2, rel_h1


def compute_strong_collocation_residual(degree, knots, d, L=1.0):
    """
    在 Greville 配点上检查强形式残差：

        residual = -u_h''(x_i) - f(x_i)

    边界点只用于 Dirichlet 条件，因此这里返回内部配点的最大残差。
    """

    points = greville_points(knots, degree)
    residuals = []

    for xi in points[1:-1]:
        x = L * xi
        _, _, d2phi_dxi2, _ = rk_iga_shape_1d_second(xi, degree, knots)
        d2phi_dx2 = d2phi_dxi2 / (L ** 2)
        residuals.append((-d2phi_dx2 @ d) - source_f(x, L))

    if not residuals:
        return 0.0

    return float(np.max(np.abs(residuals)))


# ============================================================
# 8. 验证：RK-IGA 形函数是否等于 Cox-de Boor B 样条
# ============================================================

def check_rk_equals_bspline(degree, knots, sample_count=101):
    """
    验证：

        Phi_I(xi) == N_I^p(xi)

    这里 Phi_I 来自再生核无网格公式，
    N_I^p 来自 Cox-de Boor 递推公式。
    """

    xs = np.linspace(0.0, 1.0, sample_count)

    max_basis_err = 0.0
    max_deriv_err = 0.0

    for xi in xs:

        # 避免最右端导数处的数值特殊性
        if abs(xi - knots[-1]) < 1e-14:
            xi_eval = xi - 1e-12
        else:
            xi_eval = xi

        phi, dphi, _ = rk_iga_shape_1d(xi_eval, degree, knots)

        N = bspline_basis_all(xi_eval, degree, knots)
        dN = bspline_derivative_all(xi_eval, degree, knots)

        max_basis_err = max(max_basis_err, np.max(np.abs(phi - N)))
        max_deriv_err = max(max_deriv_err, np.max(np.abs(dphi - dN)))

    print(f"RK-IGA 与 Cox-de Boor B样条基函数最大误差: {max_basis_err:.3e}")
    print(f"RK-IGA 与 Cox-de Boor B样条导数最大误差: {max_deriv_err:.3e}")


# ============================================================
# 9. 绘图
# ============================================================

def plot_basis_and_solution(degree, knots, d, L=1.0, show=True, save_dir=None):
    """
    绘制：
    1. 无网格等几何形函数；
    2. 数值解与精确解；
    3. 点误差。
    """

    xs = np.linspace(0.0, 1.0, 400)

    n = num_basis(knots, degree)

    Phi = np.zeros((len(xs), n))
    Uh = np.zeros(len(xs))
    Ue = np.zeros(len(xs))

    for k, xi in enumerate(xs):

        xi_eval = xi - 1e-12 if abs(xi - 1.0) < 1e-14 else xi

        phi, _, _ = rk_iga_shape_1d(xi_eval, degree, knots)

        Phi[k, :] = phi
        Uh[k] = phi @ d
        Ue[k] = exact_u(L * xi, L)

    figures = []

    fig = plt.figure()
    for i in range(n):
        plt.plot(xs, Phi[:, i])

    plt.title(f"RK-IGA / B-spline basis, degree p={degree}")
    plt.xlabel(r"parameter $\xi$")
    plt.ylabel(r"$\Phi_I(\xi)$")
    plt.grid(True)
    figures.append((fig, "basis.png"))

    fig = plt.figure()
    plt.plot(L * xs, Ue, label="exact")
    plt.plot(L * xs, Uh, "--", label="RK-IGA numerical")
    plt.title("1D Poisson / bar solution")
    plt.xlabel("x")
    plt.ylabel("u")
    plt.legend()
    plt.grid(True)
    figures.append((fig, "solution.png"))

    fig = plt.figure()
    plt.plot(L * xs, Uh - Ue)
    plt.title("pointwise error")
    plt.xlabel("x")
    plt.ylabel("u_h - u_exact")
    plt.grid(True)
    figures.append((fig, "pointwise_error.png"))

    if save_dir is not None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        for fig, name in figures:
            fig.savefig(save_path / name, dpi=200, bbox_inches="tight")
        print(f"data saved to: {save_path.resolve()}")

    if show:
        plt.show(block=True)
    else:
        plt.close("all")


def run_demo(
    degree=2,
    num_elems=8,
    extra_knots=None,
    L=1.0,
    form="strong",
    plot=True,
    save_plots=None,
):
    """
    运行一个完整的 1D RK-IGA/B-spline Poisson 示例。
    """

    knots, d = solve_poisson_1d(
        degree=degree,
        num_elems=num_elems,
        extra_knots=extra_knots,
        L=L,
        form=form,
    )

    print("=" * 64)
    print("1D RK-IGA / B-spline Poisson demo")
    print(f"solve form      : {form}")
    print(f"degree p        : {degree}")
    print(f"base elements   : {num_elems}")
    print(f"basis functions : {num_basis(knots, degree)}")
    print(f"knot vector     : {np.array2string(knots, precision=4)}")

    check_rk_equals_bspline(degree, knots)

    rel_l2, rel_h1 = compute_errors(degree, knots, d, L=L)
    print(f"relative L2 error : {rel_l2:.6e}")
    print(f"relative H1 error : {rel_h1:.6e}")

    if form == "strong":
        residual_inf = compute_strong_collocation_residual(degree, knots, d, L=L)
        print(f"strong residual inf-norm at collocation points: {residual_inf:.6e}")

    if plot or save_plots is not None:
        plot_basis_and_solution(
            degree,
            knots,
            d,
            L=L,
            show=plot,
            save_dir=save_plots,
        )

    return knots, d, rel_l2, rel_h1


def main():
    parser = argparse.ArgumentParser(
        description="Run a 1D RK-IGA/B-spline Poisson benchmark."
    )
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--num-elems", type=int, default=8)
    parser.add_argument("--length", type=float, default=1.0)
    parser.add_argument(
        "--form",
        choices=("strong", "weak"),
        default="strong",
        help="Use strong-form collocation or weak-form Galerkin assembly.",
    )
    parser.add_argument(
        "--extra-knots",
        type=float,
        nargs="*",
        default=None,
        help="Optional local refinement knots in the open interval (0, 1).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Run the numerical demo without opening Matplotlib figures.",
    )
    parser.add_argument(
        "--save-data",
        default=None,
        help="Save data to this directory without requiring a GUI window.",
    )

    args = parser.parse_args()
    run_demo(
        degree=args.degree,
        num_elems=args.num_elems,
        extra_knots=args.extra_knots,
        L=args.length,
        form=args.form,
        plot=not args.no_plot,
        save_plots=args.save_plots,
    )


if __name__ == "__main__":
    main()
