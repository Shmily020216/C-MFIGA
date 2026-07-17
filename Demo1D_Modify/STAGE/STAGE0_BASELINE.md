# Stage 0: frozen direct RK-IGA baseline

The original direct RK-IGA/B-spline implementation remains in `Bar1D.py` and
`monomial_vector.py`.  Stage 0 does not introduce a C-HiDeNN outer layer and
does not change the meaning of the direct solver coefficients.

The frozen regression case is:

- degree: `p = 2`
- number of knot spans/elements: `8`
- physical length: `L = 1`
- exact solution: `sin(pi*x/L)`
- formulations: strong collocation and weak Galerkin

`direct_rkiga_baseline.py` contains the named baseline entry point and the
reference knot vector, solution coefficients, errors, and strong residual.
`test_demo1d.py` checks these values with tight numerical tolerances.

Run the complete baseline verification with:

```powershell
python -m unittest -v
```

Future local MFIGA patch and C-HiDeNN work should be added as separate modules
and entry points.  It must not replace `run_direct_rkiga_baseline` or modify its
reference case unless Stage 0 is intentionally re-baselined.
