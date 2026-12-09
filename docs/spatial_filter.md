# Spatial classification and selective filtering

`spatial_classifier` and `spatial_filter` add deterministic, size-based analysis
of regular scalar grids. Existing `despike_spatial` is independent and unchanged.
Only NumPy and SciPy are needed by `relgravpy._spatial_filter`; the functions are
also exported by `relgravpy.grav_processing`.

```python
from relgravpy._spatial_filter import spatial_classifier, spatial_filter

result = spatial_filter(
    x, y, bouguer,
    max_radius=5000.0,       # projected metres, not smoothing-kernel radius
    valid_mask=sea,
    detrend="plane",
    polarity="both",
)
filtered = result["anomaly"]
features = result["classification"]["features"]
```

Calling `spatial_classifier(x, y, bouguer, valid_mask=sea, detrend="plane")`
performs the same classification without modifying data. `spatial_filter`
always calls that classifier internally and includes its complete result.

## Accepted coordinates and data

- A two-dimensional raster with regularly spaced x/y coordinate vectors, or
  matching coordinate grids.
- A flattened **complete** regular rectilinear grid, in any point order.
- At least three nodes per axis. Scattered, incomplete, duplicate, or irregular
  coordinate grids are rejected; there is no hidden interpolation stage.
- Coordinates and radius must use the same projected length unit. Use metres
  for the fields named `radius_m`, `area_m2`, etc. No CRS is inferred or converted.
- `valid_mask` matches the input layout. Existing NaNs and finite values outside
  that mask are retained. Output arrays use the original input layout; region
  masks in the classification use canonical increasing x/y axes.

## Classification and radius convention

For each polarity, a union-find sweep constructs the connected upper-component
tree; minima use the sign-reversed field. Equal-valued connected plateaus are
processed together. When components meet at a saddle, the larger extremum
survives (the elder rule); equal peak heights are resolved by canonical spatial
index. The algorithm retains each losing branch's pre-merge membership and its
parent. It is not a grayscale area opening that truncates every small level set.

For a maximum with value p and merge-saddle s, prominence is p-s. Its footprint
at half prominence is the connected component containing the peak at level
s+0.5(p-s). The reported radius is `sqrt(area/pi)`. Minima use the dual rule.
This is a declared operational size convention, not a physical source radius.

Fields include centre, polarity, original/analysis peak values, saddle,
prominence, parent ID, half-prominence area/radius, equivalent ellipse axes,
orientation, elongation, maximum extent, and boundary/underresolution flags.
The maximum extent is the maximum distance between cell centres plus one cell
diagonal, a conservative pixel-footprint extent. Ellipse moments include the
within-cell area variance. Fewer than four half-prominence cells are flagged
`underresolved`, but are not automatically excluded from filtering: these can
be exactly the small artifacts being investigated.

Root components have no observed saddle and receive no finite radius.
Branches whose pre-merge component touches the valid-domain boundary are
marked censored. Optional least-squares planar detrending affects only the
analysis copy; the original field is the output's base.

This initial implementation uses component trees only. It does not claim to
implement the independent LoG scale check discussed during method design.

## Selection and intervention mask

Default eligibility requires both polarities (or the requested polarity),
radius at most `max_radius`, prominence at least `min_prominence`, elongation
at most 3, and maximum half-prominence extent at most `3 * max_radius`.
Roots and boundary-censored branches remain unchanged. Set
`reject_underresolved=True` to retain the underresolved objects as well.

The reconstruction footprint differs from the radius-measurement footprint:
it reaches 10% of the peak-to-saddle prominence (`footprint_fraction=0.1`) and
is dilated by one cell (`margin_cells=1`). Two intact valid cells around this
mask are required for the finite-difference reconstruction. These margins are
explicit, reproducible assumptions, not an estimate of all physical anomaly
tails.

Masks covering a retained extremum's plateau core are rejected. Rejections
are propagated until stable. A root plateau touching the domain boundary is
unbounded background and does not protect all its plateau pixels; bounded
plateaus remain protected. Entire parent footprints are not protected, since
they may contain a legitimate small nested target. All accepted masks of both
signs are united before reconstruction, so one selected anomaly is not used as
a constraint for another.

Every feature receives `selected` and `selection_reason`; rejection reasons
are also exposed in `result['rejected']`. Selection is morphological, not a
declaration that an object is noise.

## Filling the selected regions

The solver minimizes a discrete thin-plate bending energy plus a small
first-gradient penalty (`tension=0.1`). A plane fitted to the known exterior
is subtracted during the solve and restored, so an affine background is
reproduced. Finite-difference operators respect unequal x/y spacing, and
rows crossing invalid domain nodes are excluded.

Known exterior values are eliminated from the linear system as **hard
constraints**, not approximated with a large data weight. Curvature terms
crossing the hole boundary encourage a smooth join. This is not a claim of
exact continuous C1 continuity, and no global smoothing follows the solve.
Sparse solution residuals and finite outputs are checked. If reconstruction
fails, the original field is retained and the failure is reported.

The filter returns `anomaly`, `classification`, `selected_ids`, `candidate_ids`,
`modified_mask`, `intervention_mask`, `selected_regions`, `correction`, and
`report`. It enforces exact equality outside the intervention mask and never
creates NaNs at originally finite nodes. The report lists any strict local
extrema remaining at the original selected centres. Their absence alone is
not proof that a physical source contribution has been completely removed.
Reclassify the complete output to audit new or shifted extrema: curvature
reconstruction can introduce them inside the mask or at its seam. Even an
unchanged exterior node can become a local extremum when its modified neighbor
changes value. The original-centre diagnostic is intentionally not presented
as a global no-artifact test.

## Practical limits

- A finite mask can retain anomaly tails and may underestimate the required
  removal footprint. Inspect the correction and derivative maps.
- Closely overlapping or concentric sources are not uniquely decomposed.
- A wide anomaly hidden under a selected feature is reconstructed from an
  assumed smooth continuation, not recovered with a physical guarantee.
- Source dimensions/depth and a noise-versus-geology interpretation require
  additional information.
- Derivatives calculated with nonlocal operators can change outside the scalar
  intervention mask even though the scalar field is exactly unchanged there.
- Classifier IDs are deterministic for the same input and parameters; they are
  not persistent geological identifiers after data edits.

Conceptual background: Breen & Jones (1996), DOI
[10.1006/cviu.1996.0066](https://doi.org/10.1006/cviu.1996.0066), and Silva &
Lotufo (2011), DOI
[10.1016/j.patrec.2010.07.019](https://doi.org/10.1016/j.patrec.2010.07.019).
The explicit conventions, numerical implementation, selection rules and tests
above are specific to this implementation.
