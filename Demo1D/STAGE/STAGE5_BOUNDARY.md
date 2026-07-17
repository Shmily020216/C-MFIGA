# Stage 5: boundary-condition qualification and enforcement

Strong endpoint Dirichlet enforcement is now guarded by an explicit basis
check.  Before row/column elimination, the code constructs

`G_JI = N_til_I(x_J)`

at every original physical mesh node and records its identity error and
condition number.  The requested left/right endpoint rows must satisfy the
Kronecker-delta property within tolerance.  Otherwise the solver stops and
requires a weak or general constraint boundary method.

For the current nodal-corrected Stage-3 basis, `G` is the identity to numerical
precision, so direct strong endpoint enforcement is mathematically consistent.
The actual represented field is evaluated after solving to verify nonzero
boundary values; checking coefficients alone is not accepted as sufficient.

The guard also rejects interior DOFs mislabeled as boundary DOFs, empty
boundary data, and nonfinite prescribed values.  This protects later kernel
variants that may lose endpoint interpolation.
