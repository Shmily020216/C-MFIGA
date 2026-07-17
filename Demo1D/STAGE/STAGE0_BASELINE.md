# Stage 0: frozen direct RK-IGA weak-form baseline

The original direct RK-IGA/B-spline implementation remains in `Bar1D.py` and
`monomial_vector.py`.  Stage 0 does not introduce a C-HiDeNN outer layer and
does not change the meaning of the direct solver coefficients.

The frozen regression case is:

- degree: `p = 2`
- number of knot spans/elements: `8`
- physical length: `L = 1`
- material and section: `E = 1`, `A = 1`
- uniform body force: `b = 1`
- boundary conditions: `u(0) = 0`, `EA*u'(L) = 0`
- exact displacement: `u(x) = x - x^2/2`
- primary frozen formulation: weak-form Galerkin

The weak form is

`K_IJ = integral EA * Phi_I,x * Phi_J,x dx`

`F_I = integral Phi_I * A*b dx + Phi_I(L) * traction(L)`.

Only the left displacement is imposed by row/column elimination.  The right
traction is natural Neumann data and must not be replaced by a right-end
displacement constraint.

`direct_rkiga_baseline.py` explicitly freezes the problem parameters, knot
vector, ten B-spline control coefficients, relative L2 error, and relative H1
seminorm error.  `run_direct_rkiga_weak_baseline()` is the dedicated execution
entry point, while `verify_direct_rkiga_weak_baseline()` raises immediately if
the current solver drifts from those values.  The older strong-form reference
remains available for comparison but is not the primary Stage-0 target.

Run the standalone weak baseline verification with:

```powershell
python direct_rkiga_baseline.py
```

Run the focused automated regression tests with:

```powershell
python -m unittest -v test_demo1d
```

Future local MFIGA patch and C-HiDeNN work should be added as separate modules
and entry points.  It must not replace `run_direct_rkiga_baseline` or modify its
reference case unless Stage 0 is intentionally re-baselined.
