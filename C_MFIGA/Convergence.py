
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from Main import run_comparison


# ============================================================
# 1. 计算参数
# ============================================================

ELEMENT_COUNTS = [16, 32, 64, 128]

S_PATCH = 2
DEGREE = 2
ALPHA_DIL = 2
C_MFIGA_BASIS_MODE = "raw_bspline"
FILE_TAG = f"s={S_PATCH}_p={DEGREE}_{C_MFIGA_BASIS_MODE}"

DOMAIN_LENGTH = 1.0

DATA_DIRECTORY = Path("data")
CSV_DIRECTORY = DATA_DIRECTORY / "csv"
PLOT_DIRECTORY = DATA_DIRECTORY / "plots"

CSV_FILENAME = (
    f"C_HiDeNN_vs_C_MFIGA_convergence_{FILE_TAG}.csv"
)

METHODS = ("C-HiDeNN", "C-MFIGA")


# ============================================================
# 2. 绘图样式
# ============================================================

METHOD_STYLES = {
    "C-HiDeNN": {
        "color": "blue",
        "marker": "o",
    },
    "C-MFIGA": {
        "color": "red",
        "marker": "s",
    },
}

LINE_WIDTH = 2.5
MARKER_SIZE = 10
FONT_SIZE = 18
LEGEND_FONT_SIZE = 16
FIGURE_SIZE = (7.0, 5.25)
SAVE_DPI = 300


# ============================================================
# 3. 运行两种方法并收集结果
# ============================================================

def run_convergence_study():
    """运行 C-HiDeNN 和 C-MFIGA，并收集误差及计算时间。"""

    records = []

    for element_count in ELEMENT_COUNTS:
        print("\n" + "=" * 80)
        print(f"element_count = {element_count}")
        print(
            f"s_patch = {S_PATCH}, "
            f"degree = {DEGREE}, "
            f"alpha_dil = {ALPHA_DIL}, "
            f"C-MFIGA basis = {C_MFIGA_BASIS_MODE}"
        )

        results = run_comparison(
            element_count=element_count,
            s_patch=S_PATCH,
            degree=DEGREE,
            alpha_dil=ALPHA_DIL,
            run_fem=False,
            run_hidenn=False,
            run_c_hidenn=True,
            run_c_mfiga=True,
            plot=False,
            c_mfiga_basis_mode=C_MFIGA_BASIS_MODE,
        )

        mesh_size = DOMAIN_LENGTH / element_count

        for method in METHODS:
            result = results[method]

            records.append({
                "method": method,
                "element_count": element_count,
                "mesh_size": mesh_size,
                "L2": float(result["L2"]),
                "H1": float(result["H1"]),
                "basis_mode": result.get("basis_mode", "not_applicable"),
                "recorded_seconds": float(
                    result.get("assembly_seconds", np.nan)
                ),
            })

    return pd.DataFrame(records)


# ============================================================
# 4. 计算相邻网格之间的局部收敛率
# ============================================================

def calculate_local_convergence_rates(data):
    """
    计算相邻两组网格之间的收敛率。

    收敛率定义为：

        rate = log(e_previous / e_current)
               --------------------------------
               log(h_previous / h_current)
    """

    result = data.copy()

    result["L2_rate"] = np.nan
    result["H1_rate"] = np.nan

    for method in METHODS:
        method_indices = (
            result[result["method"] == method]
            .sort_values("element_count")
            .index
            .tolist()
        )

        for previous_index, current_index in zip(
            method_indices[:-1],
            method_indices[1:],
        ):
            previous_h = result.loc[previous_index, "mesh_size"]
            current_h = result.loc[current_index, "mesh_size"]

            previous_l2 = result.loc[previous_index, "L2"]
            current_l2 = result.loc[current_index, "L2"]

            previous_h1 = result.loc[previous_index, "H1"]
            current_h1 = result.loc[current_index, "H1"]

            mesh_ratio_log = np.log(previous_h / current_h)

            result.loc[current_index, "L2_rate"] = (
                np.log(previous_l2 / current_l2)
                / mesh_ratio_log
            )

            result.loc[current_index, "H1_rate"] = (
                np.log(previous_h1 / current_h1)
                / mesh_ratio_log
            )

    return result


# ============================================================
# 5. 计算整条对数误差曲线的拟合斜率
# ============================================================

def calculate_fitted_slope(method_data, error_column):
    """
    对 log10(error) 和 log10(h) 进行一阶线性拟合。

    拟合关系为：

        log10(error) = slope * log10(h) + intercept

    其中 slope 即整体收敛阶。
    """

    minimum_error = np.finfo(float).tiny

    log_h = np.log10(
        method_data["mesh_size"].to_numpy(dtype=float)
    )

    log_error = np.log10(
        np.maximum(
            method_data[error_column].to_numpy(dtype=float),
            minimum_error,
        )
    )

    slope, intercept = np.polyfit(
        log_h,
        log_error,
        deg=1,
    )

    return slope, intercept


# ============================================================
# 6. 设置接近 MATLAB 程序的坐标轴风格
# ============================================================

def apply_matlab_style(ax):
    """设置白色背景、黑色四边框和 Times New Roman 字体。"""

    ax.set_facecolor("white")

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=FONT_SIZE,
        width=2.0,
        direction="in",
    )

    for tick_label in ax.get_xticklabels():
        tick_label.set_fontname("Times New Roman")

    for tick_label in ax.get_yticklabels():
        tick_label.set_fontname("Times New Roman")

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(2.0)

    ax.grid(False)


# ============================================================
# 7. 绘制一张误差收敛图
# ============================================================

def plot_convergence(
    data,
    error_column,
    y_label,
    title,
    filename,
):
    """
    绘制 log10(h)-log10(error) 收敛图。

    图例中给出每种方法的整体拟合斜率。
    """

    figure, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        facecolor="white",
    )

    all_log_h = []
    all_log_error = []

    slope_results = {}

    for method in METHODS:
        method_data = (
            data[data["method"] == method]
            .sort_values("mesh_size")
            .copy()
        )

        minimum_error = np.finfo(float).tiny

        log_h = np.log10(
            method_data["mesh_size"].to_numpy(dtype=float)
        )

        log_error = np.log10(
            np.maximum(
                method_data[error_column].to_numpy(dtype=float),
                minimum_error,
            )
        )

        slope, intercept = calculate_fitted_slope(
            method_data,
            error_column,
        )

        slope_results[method] = slope

        style = METHOD_STYLES[method]

        # 原始误差曲线
        ax.plot(
            log_h,
            log_error,
            color=style["color"],
            marker=style["marker"],
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            markerfacecolor=style["color"],
            markeredgecolor=style["color"],
            label=(
                f"{method}, slope = {slope:.3f}"
            ),
        )

        # 拟合直线
        fitted_log_error = slope * log_h + intercept

        ax.plot(
            log_h,
            fitted_log_error,
            color=style["color"],
            linestyle="--",
            linewidth=1.5,
            alpha=0.75,
        )

        all_log_h.extend(log_h)
        all_log_error.extend(log_error)

    # --------------------------------------------------------
    # 坐标轴范围
    # --------------------------------------------------------

    x_min = min(all_log_h)
    x_max = max(all_log_h)

    y_min = min(all_log_error)
    y_max = max(all_log_error)

    x_padding = 0.08 * max(x_max - x_min, 1.0)
    y_padding = 0.10 * max(y_max - y_min, 1.0)

    ax.set_xlim(
        x_min - x_padding,
        x_max + x_padding,
    )

    ax.set_ylim(
        y_min - y_padding,
        y_max + y_padding,
    )

    # --------------------------------------------------------
    # 坐标名称与标题
    # --------------------------------------------------------

    ax.set_xlabel(
        r"$\log_{10}(h)$",
        fontsize=FONT_SIZE,
        fontname="Times New Roman",
    )

    ax.set_ylabel(
        y_label,
        fontsize=FONT_SIZE,
        fontname="Times New Roman",
    )

    ax.set_title(
        title,
        fontsize=FONT_SIZE,
        fontname="Times New Roman",
        pad=12,
    )

    # --------------------------------------------------------
    # 图例
    # --------------------------------------------------------

    legend = ax.legend(
        fontsize=LEGEND_FONT_SIZE,
        prop={
            "family": "Times New Roman",
            "size": LEGEND_FONT_SIZE,
        },
        loc="lower right",
        frameon=True,
        edgecolor="black",
        facecolor="white",
        framealpha=1.0,
    )

    legend.get_frame().set_linewidth(1.0)

    apply_matlab_style(ax)

    figure.tight_layout()

    output_path = PLOT_DIRECTORY / filename

    figure.savefig(
        output_path,
        dpi=SAVE_DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    print(f"\nSaved figure: {output_path}")
    print(f"{error_column} fitted slopes:")

    for method, slope in slope_results.items():
        print(f"  {method:<12}: {slope:.6f}")

    return figure, ax, slope_results


# ============================================================
# 8. 主程序
# ============================================================

def main():
    CSV_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 运行计算
    data = run_convergence_study()

    # 计算相邻网格局部收敛率
    data = calculate_local_convergence_rates(data)

    # 按方法和单元数排序，方便查看
    data = data.sort_values(
        by=["method", "element_count"],
    ).reset_index(drop=True)

    # 输出结果
    print("\n" + "=" * 100)
    print("Convergence results")
    print("=" * 100)

    print(
        data.to_string(
            index=False,
            float_format=lambda value: f"{value:.6e}",
        )
    )

    # 保存 CSV 文件
    csv_path = CSV_DIRECTORY / CSV_FILENAME

    data.to_csv(
        csv_path,
        index=False,
    )

    print(f"\nSaved data: {csv_path}")

    # 绘制 L2 误差收敛图
    plot_convergence(
        data=data,
        error_column="L2",
        y_label=r"$\log_{10}(e_{L^2})$",
        title=rf"$s={S_PATCH},\ p={DEGREE},\ L^2$ Error",
        filename=(
            f"C_HiDeNN_vs_C_MFIGA_L2_convergence_{FILE_TAG}.png"),
    )

    # 绘制 H1 误差收敛图
    plot_convergence(
        data=data,
        error_column="H1",
        y_label=r"$\log_{10}(e_{H^1})$",
        title=rf"$s={S_PATCH},\ p={DEGREE},\ H^2$ Error",
        filename=(
            f"C_HiDeNN_vs_C_MFIGA_H1_convergence_{FILE_TAG}.png"),
    )

    plt.show()


if __name__ == "__main__":
    main()
