# Stage 3: outer FEM and second-layer MFIGA blending

Stage 3 constructs, but does not solve with, the enhanced shape

`N_til_I = sum_a N_a^FEM Phi_aI`

and its complete product-rule derivative

`Grad_N_til_I = sum_a (Grad_N_a^FEM Phi_aI + N_a^FEM Grad_Phi_aI)`.

Before sharing original mesh-node degrees of freedom across patches, each raw
local B-spline basis is transformed by its patch interpolation matrix:

`Phi_nodal(x) = Phi_bspline(x) G_patch^(-1)`.

This local correction makes the patch basis cardinal at that patch's physical
nodes and gives every patch the same original-node coefficient meaning.  The
raw Stage-2 B-spline mode remains available and unchanged for comparison.

The tests cover final partition of unity, zero gradient sum, physical-node
linear reproduction and its gradient, global nodal interpolation, the complete
product rule, compact patch-union support, and nonuniform meshes.

No stiffness/load assembly, PDE solve, or boundary-condition application is
performed in this stage.
