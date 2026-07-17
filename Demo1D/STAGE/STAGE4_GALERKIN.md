# Stage 4: final two-layer FEM/MFIGA shape functions

Stage 4 combines the two active outer linear FEM functions on the containing
physical element with the Stage-3 physical-node interpolatory patch bases:

`N_til_I = sum_a N_a^FEM Phi_aI`.

The complete physical derivative uses the product rule:

`dN_til_I/dx = sum_a (dN_a^FEM/dx Phi_aI + N_a^FEM dPhi_aI/dx)`.

`build_stage4_two_layer_basis_1d()` constructs the outer mesh and corrected
patches.  `eval_two_layer_mfiga_shape_1d()` returns the containing element,
the two outer FEM values and gradients, and full global arrays for `N_til` and
`dN_til/dx`.

Diagnostics check partition of unity, zero gradient sum, physical linear
reproduction, global nodal interpolation, sampling-matrix conditioning,
finite-difference agreement of the complete derivative, and compact support
inside the union of the two active outer patches.  Uniform and nonuniform
checks remain covered by the compatibility tests.

This stage does not choose quadrature subintervals, assemble stiffness/load,
solve a PDE, or impose a boundary condition.

Display representative two-layer evaluations with:

```powershell
python run_stage4_two_layer_shapes.py
```

Run Stages 0-4 with:

```powershell
python -m unittest -v test_demo1d test_mfiga_patch test_mfiga_patch_shape test_mfiga_nodal_patch test_two_layer_shape_stage4
```
