# Stage 1: local patch construction only

`mfiga_patch.py` builds a fixed-size local patch around every node of a
strictly increasing one-dimensional physical mesh.

For the initial configuration `degree=2, patch_size=5`:

- interior patches use two index-neighbours on either side;
- boundary patches are shifted inward and remain five nodes wide;
- patch membership is selected by mesh topology, not a distance cutoff;
- physical coordinates are mapped to the local interval `[0, 1]`;
- every patch stores a local open knot vector with five basis indices;
- every patch stores its degree-2 mixed reproduction matrix.

This stage intentionally does not evaluate MFIGA shape functions, blend with
FEM shape functions, assemble a matrix, solve a PDE, or impose a boundary
condition.  Those operations belong to later stages.

Run both the frozen Stage-0 baseline and Stage-1 tests with:

```powershell
python -m unittest -v
```
