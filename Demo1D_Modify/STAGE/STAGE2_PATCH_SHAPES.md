# Stage 2: independent second-layer patch shapes

Stage 2 evaluates `Phi_aI` and `dPhi_aI/dx` independently on each Stage-1
patch.  It uses the initial unit-weight, `degree + 1` active basis mode, which
recovers the local open-knot B-spline basis exactly.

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
