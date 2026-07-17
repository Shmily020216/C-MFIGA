# Stage 2: independent second-layer patch shapes

Stage 2 takes the pure `MFIGAPatchTopology1D` records from Stage 1 and evaluates
the uncorrected local basis `B_aJ` and `dB_aJ/dx` independently on each patch.
`eval_raw_mfiga_patch_shape_1d()` is the dedicated Stage-2 entry point.  It
uses the unit-weight, `degree + 1` active basis mode, which recovers the local
open-knot B-spline basis exactly.

The diagnostics check:

- partition of unity: `sum(Phi_aI) = 1`;
- derivative partition: `sum(dPhi_aI/dx) = 0`;
- linear and quadratic Marsden reproduction;
- the corresponding physical-x derivatives;
- equality with an independent Cox-de Boor implementation;
- active support size and moment-matrix condition number;
- uniform, boundary, and nonuniform physical patches.

The Marsden coordinates describe local B-spline control bases.  They are not
the original physical mesh-node coordinates.  Consequently Stage 2 does not
claim nodal Kronecker interpolation or physical-node polynomial reproduction.
That distinction must be resolved before interpreting the final coefficients
as original C-HiDeNN nodal degrees of freedom.

No FEM blending, PDE assembly, solve, or boundary-condition operation is
performed in this stage.

Display representative left/interior/right shapes and global diagnostics with:

```powershell
python run_stage2_patch_shapes.py
```

Run Stages 0-2 with:

```powershell
python -m unittest -v test_demo1d test_mfiga_patch test_mfiga_patch_shape
```
