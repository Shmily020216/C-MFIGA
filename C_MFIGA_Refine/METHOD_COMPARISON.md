# C-HiDeNN 与 C-MFIGA 统一代码结构

## 运行入口

```powershell
python Main.py
python Main.py --no-plot
python Main.py --num-elems 32 --s-patch 3 --degree 2 --alpha-dil 2
```

默认在同一个网格、同一个物理问题和同一组图邻接 patch 上运行 FEM、
HiDeNN-FEM、C-HiDeNN 与 C-MFIGA，并输出统一的 L2/H1 误差表和位移、
应力对比图。可用 `--skip-fem`、`--skip-hidenn`、`--skip-c-hidenn`、
`--skip-c-mfiga` 单独关闭分支。

## 文件职责

- `Functions/C_HiDeNN.py`：原始径向核、多项式增广、图邻接和 patch 拓扑。
- `Functions/C_MFIGA.py`：局部 B 样条、物理节点插值修正、两层形函数和
  knot-aware 分段积分；复用 C-HiDeNN 的图邻接与 patch 拓扑。
- `Functions/Error.py`：共享 FEM 误差、共享增强场重构、两种方法的独立
  误差包装器和线性求解器。
- `Functions/__init__.py`：显式导出两个方法模块，避免同名函数被覆盖。
- `Main.py`：唯一比较入口，负责公共问题、网格、求解、结果表和绘图。
- `test_C_MFIGA.py`：锁定局部插值、二次再生和 C-MFIGA 弱形式。
- `test_method_comparison.py`：锁定两种增强方法可在同一问题中同时运行。

## 两种方法共享的外层结构

两种方法都使用图邻接 patch 和外层线性 FEM 融合：

\[
\widetilde N_I(x)=\sum_a N_a^{FEM}(x)\Phi_{aI}(x),
\]

\[
\widetilde N_{I,x}(x)=\sum_a\left(
N_{a,x}^{FEM}\Phi_{aI}+N_a^{FEM}\Phi_{aI,x}\right).
\]

`s_patch` 对两种方法都表示图邻接层数，网格、材料、载荷、边界条件、
自由度和误差积分也完全相同。

## C-HiDeNN 内层

C-HiDeNN 使用距离型三次样条径向核和多项式增广。其局部基通过增广矩阵
`G` 与径向向量 `RP` 求解：

\[
\Phi_a(x)=\operatorname{solve}(G_a^T,RP_a(x)).
\]

`alpha_dil` 仅属于 C-HiDeNN，并通过

\[
a_{dil}=\alpha_{dil}\frac{L}{n_e}
\]

控制径向核的物理支撑尺度。

## C-MFIGA 内层

C-MFIGA 在每个图 patch 上构造固定局部 B 样条基 `B_a`，在物理节点上
形成采样矩阵

\[
(G_a)_{Jk}=B_{a,k}(x_{a,J}),
\]

并使用

\[
\Phi_a(x)=B_a(x)G_a^{-1}
\]

获得物理节点插值基。`degree` 控制 B 样条次数，C-MFIGA 不使用
`alpha_dil`。刚度和载荷积分会在两个活动 patch 的所有内部 knot break
处分段，避免把欠积分误差误认为方法误差。

## 兼容接口

原始 `get_CFEM_shape_fun`、`get_A_b_CFEM`、`get_CFEM_norm` 仍指向
C-HiDeNN。旧的 `get_RKIGA_shape_fun`、`get_A_b_RKIGA`、
`get_RKIGA_norm` 保留为 C-MFIGA 兼容接口。新代码应优先使用：

- `get_C_HiDeNN_shape_fun` / `get_A_b_C_HiDeNN` / `get_C_HiDeNN_norm`
- `get_C_MFIGA_shape_fun` / `get_A_b_C_MFIGA` / `get_C_MFIGA_norm`
