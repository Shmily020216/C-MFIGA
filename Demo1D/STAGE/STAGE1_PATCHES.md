# Stage 1: local patch construction only

`build_uniform_outer_fem_mesh_1d()` first creates the two-node linear outer FEM
mesh on `[0,L]`.  It stores the physical node coordinates, element
connectivity `[e,e+1]`, and element lengths.  `build_mfiga_patch_topology_1d()`
then builds a fixed-size local patch around every physical node.

For the initial configuration `degree=2, patch_size=5`:

- interior patches use two index-neighbours on either side;
- boundary patches are shifted inward and remain five nodes wide;
- patch membership is selected by mesh topology, not a distance cutoff;
- physical coordinates are mapped to the local interval `[0, 1]`;
- every patch stores a local open knot vector with five basis indices;
- every patch stores its degree-2 mixed reproduction matrix.

The pure Stage-1 record is `MFIGAPatchTopology1D`.  It deliberately has no
nodal interpolation matrix or nodal correction.  The existing
`MFIGAPatch1D` extends the same topology for later stages, so Stage 2-5 code can
remain compatible without moving later-stage operations into Stage 1.

This stage intentionally does not evaluate MFIGA shape functions, blend with
FEM shape functions, assemble a matrix, solve a PDE, or impose a boundary
condition.  Those operations belong to later stages.

Display the frozen eight-element Stage-1 mesh and all nine patches with:

```powershell
python run_stage1_patches.py
```

Run the Stage-0 and Stage-1 regressions with:

```powershell
python -m unittest -v test_demo1d test_mfiga_patch
```
