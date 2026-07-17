# C-HiDeNN 与 C-MFIGA 统一代码说明

## 运行入口与参数

统一入口为 `Main.py`。公共参数在命令行中设置：

```powershell
D:\Tools\Python\python.exe Main.py --num-elems 16 --s-patch 4 --degree 2 --alpha-dil 5 --c-mfiga-basis-mode raw_bspline --no-plot
```

- `--num-elems`：一维有限元单元数。
- `--s-patch`：两种增强方法共用的图邻接 patch 层数。
- `--degree`：C-MFIGA 局部 B 样条次数。
- `--alpha-dil`：只供 C-HiDeNN 使用的径向核支撑域尺度参数。
- `--c-mfiga-basis-mode`：C-MFIGA 局部基模式，可取 `nodal_corrected` 或 `raw_bspline`。

`Convergence.py` 顶部集中设置收敛计算参数。变量 `C_MFIGA_BASIS_MODE` 决定收敛计算使用哪一种 C-MFIGA 基；当前设为 `raw_bspline`，用于观察不做节点修正时的结果。

## 两种 C-MFIGA 模式

局部开区间 B 样条向量记为

\[
B(x)=[B_1(x),\ldots,B_m(x)],
\]

物理 patch 节点为 \(x_J\)，采样矩阵为

\[
G_{Jk}=B_k(x_J).
\]

### 节点修正模式

`nodal_corrected` 使用

\[
\Phi(x)=B(x)G^{-1}.
\]

因此 \(\Phi_I(x_J)=\delta_{IJ}\)，全局自由度保持物理节点插值含义。这是 `Main.py` 的默认模式，也与修改前的 C-MFIGA 数值定义一致。

### 原始 B 样条模式

`raw_bspline` 直接使用

\[
\Phi(x)=B(x),
\]

即修正矩阵取单位阵。内部节点通常不满足 Kronecker 插值，因此系数不应直接解释成节点位移；但是局部基仍保持单位分解，开区间基也保持左右端点插值性质。外层线性 FEM 融合、弱形式装配、knot-aware 分段积分均保持不变，从而可以只比较“是否进行节点修正”这一项差别。

程序会在求解前打印：采样矩阵对单位阵的最大偏差、左右端点偏差及采样矩阵条件数，用于确认实际运行的模式。

## 两种方法共用的外层结构

C-HiDeNN 和 C-MFIGA 均使用图邻接 patch 与外层线性 FEM 融合：

\[
\widetilde N_I(x)=\sum_a N_a^{\mathrm{FEM}}(x)\Phi_{aI}(x),
\]

\[
\widetilde N_{I,x}(x)=\sum_a\left(
N_{a,x}^{\mathrm{FEM}}\Phi_{aI}
+N_a^{\mathrm{FEM}}\Phi_{aI,x}\right).
\]

两种方法共用网格、材料、载荷、边界条件、自由度、patch 拓扑和误差积分。C-HiDeNN 内层使用径向核及多项式增强；C-MFIGA 内层使用局部 B 样条。

## 主要文件职责

- `Functions/C_HiDeNN.py`：C-HiDeNN 径向核、多项式增强和局部形函数。
- `Functions/C_MFIGA.py`：C-MFIGA 局部 B 样条、可选节点修正、两层形函数和分段积分。
- `Functions/Error.py`：各方法的场重构及 L2/H1 误差计算。
- `Main.py`：统一单次算例、结果表和绘图入口。
- `Convergence.py`：统一收敛计算入口。
- `test_C_MFIGA.py`：节点修正、原始 B 样条性质及弱形式回归测试。
- `test_method_comparison.py`：同一问题中两种增强方法的联合运行测试。

旧接口 `get_RKIGA_shape_fun`、`get_A_b_RKIGA` 和 `get_RKIGA_norm` 仍作为兼容别名保留；新代码应优先使用 C-MFIGA 命名接口。
