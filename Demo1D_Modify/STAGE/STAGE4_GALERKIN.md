# Stage 4: weak-form Galerkin solve

The Stage-3 enhanced basis is now used in the one-dimensional Poisson weak
form:

`K_IJ = integral Grad_N_til_I Grad_N_til_J dx`

`F_I = integral N_til_I f dx`.

Because the nodal-corrected basis is cardinal at the original physical mesh
nodes, endpoint Dirichlet values are imposed by the existing row/column
elimination routine.

Each physical FEM element is additionally split at every local knot break from
its two active outer-node patches.  Gaussian quadrature is applied on these
subintervals so hidden piecewise-polynomial changes are not integrated as if
the whole FEM element were one smooth polynomial interval.

Stage-4 tests cover uniform and nonuniform linear patch tests, a sine Poisson
problem, refinement error reduction, and quadrature subdivision.  The frozen
direct RK-IGA baseline remains a separate solver and comparison path.
