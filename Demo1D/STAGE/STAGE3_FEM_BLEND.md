# Stage 3: physical-node interpolatory local patch bases

Stage 3 converts each raw Stage-2 local B-spline basis into a basis whose
coefficients are values at the patch's original physical mesh nodes.  It first
samples the raw basis at those nodes:

`G_patch[J,I] = B_I(x_J)`.

The correction matrix is computed by a linear solve:

`C_patch = G_patch^(-1)`.

The corrected value and physical derivative are

`Phi_nodal(x) = B(x) C_patch`

`dPhi_nodal/dx = dB/dx C_patch`.

Consequently `Phi_I(x_J) = delta_JI`.  Stage-3 diagnostics check the complete
local sampling matrix, its condition number, partition of unity, zero gradient
sum, physical-coordinate linear reproduction, and its gradient.  Uniform,
boundary, interior, and nonuniform patches are covered.

`build_nodal_mfiga_patches_1d()` is the explicit Stage-1-to-Stage-3 transform;
`eval_nodal_mfiga_patch_shape_1d()` is the dedicated evaluator.  The raw
Stage-2 topology and basis remain unchanged for direct comparison.

This stage does not blend with the outer FEM shape, assemble a governing
equation, solve, or impose a boundary condition.

Display raw and corrected representative patch values with:

```powershell
python run_stage3_nodal_patches.py
```

Run Stages 0-3 with:

```powershell
python -m unittest -v test_demo1d test_mfiga_patch test_mfiga_patch_shape test_mfiga_nodal_patch
```
