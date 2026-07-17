# Frozen two-layer RKIGA reference

This baseline freezes the current end-to-end two-layer weak-form calculation
before the existing modules are renamed, merged, or deleted.

The reference problem is the uniformly loaded bar

`-(EA*u')' = A*b`

with `L=E=A=b=1`, `u(0)=0`, and `EA*u'(L)=0`.  The method configuration is
eight outer linear FEM elements, inner degree two, five physical nodes per
local patch, and eight-point Gauss quadrature on every knot-split integration
subinterval.

The frozen artifacts are the nine physical nodes, nine nodal coefficients,
assembled load vector, relative L2 and H1-seminorm errors, global sampling
matrix identity behavior, endpoint field values, stiffness symmetry, constant
null-mode residual before essential constraints, and total discrete load.

Run the standalone verification with:

```powershell
python two_layer_baseline.py
```

Run the automated regression tests with:

```powershell
python -m unittest -v test_two_layer_baseline
```

Do not update the stored arrays merely because a later refactor changes them.
First determine whether the mathematical method changed intentionally.  Only
an explicitly approved re-baselining should replace these values.
