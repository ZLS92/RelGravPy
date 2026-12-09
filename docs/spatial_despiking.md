# Selective screening of isolated spatial anomalies

`grav_processing.despike_spatial()` screens observations `(x, y, anomaly)`
before gridding. It can flag candidates, replace accepted isolated values,
or remove their rows. **Flagging is the default:** the function never changes
inputs in place and retains an audit trail in original input order.

This is an implemented combination of local robust regression, two spatial
scales, support checks and isolation checks. It is not attributed to a
particular potential-field enhancement operator. An isolated statistical
anomaly is not necessarily a bad observation, and a bull's-eye on an
interpolated map can also originate in gridding or undersampling.

## Use

In the complete RelGravPy environment:

```python
from relgravpy import grav_processing as gp

qc = gp.despike_spatial(
    x_m, y_m, gravity_mgal,
    radius=8000.0,                 # metres because x_m and y_m are in metres
    neighbors=(24, 48),
    threshold=6.0,
    noise_floor=0.05,              # example scale floor, in mGal
    min_deviation=0.5,             # example minimum residual, in mGal
    action="flag",
)

suspect_rows = qc["candidate_indices"]
accepted_isolated_rows = qc["indices"]
```

The numerical implementation is also directly importable without the legacy
GIS dependencies. This entry point has the same supported function signature:

```python
from relgravpy._spatial_despike import despike_spatial
```

The displayed radius and amplitude thresholds above are illustrative, not
universal survey settings. Coordinates **must be projected x/y in the same
linear units**; the function does not infer a CRS or convert longitude and
latitude. For magnetic or vertical-gradient data, set amplitude parameters
in the corresponding anomaly units, such as nT or Eötvös.

After reviewing candidates, protect any observation that should be kept and
request the chosen operation explicitly:

```python
import numpy as np

protected = np.zeros(len(gravity_mgal), dtype=bool)
protected[known_geological_peak_rows] = True

clean = gp.despike_spatial(
    x_m, y_m, gravity_mgal,
    radius=8000.0, noise_floor=0.05, min_deviation=0.5,
    protected_mask=protected,
    action="replace",             # or "remove"
)

xyz_clean = np.column_stack((clean["x"], clean["y"], clean["anomaly"]))
```

`action="replace"` preserves every x/y location and changes only the accepted
anomaly values. `action="remove"` drops accepted rows and provides
`input_indices` to select matching metadata columns. `action="flag"` returns
the observations unchanged. All unedited values remain exactly equal to the
input values, rather than receiving a background smoother.

## Detection and replacement

1. **Prepare the reference set.** Nonfinite rows and every row at an exact
   duplicate XY location are excluded from screening and from neighbor fits.
   Duplicate observations are not silently averaged or arbitrarily selected.
   Original rows remain in the returned data unless explicitly accepted for
   removal. Input arrays are copied.

2. **Limit the spatial support.** Neighbors must be inside `radius`. If
   omitted, this fixed limit is eight times the median first-neighbor distance
   among finite, nonduplicate observations. The automatic rule is only a
   dataset-scale starting point. It does not keep expanding the radius until
   an isolated observation has enough neighbors.

3. **Predict each target without using its value.** The two default
   neighborhoods contain the nearest 24 and 48 other valid observations.
   All distance ties at the final neighbor are included, so actual counts may
   be larger. Internal coordinate ordering and distance tie handling are
   deterministic, including on regular grids.

4. **Fit a robust local quadratic.** Each fit uses the six terms
   `1, u, v, u², uv, v²`, with coordinates centered on the target and scaled
   by the support radius. An initial least-squares fit is followed by at most
   30 Huber IRLS updates with tuning constant 1.345. The target's own anomaly
   value is never included in the regression.

5. **Score detrended residuals.** The robust scale is the neighbor-residual
   MAD multiplied by 1.4826 and by `sqrt(n / (n - 6))` for the six fitted
   coefficients. `noise_floor` and a floating-point guard provide lower
   bounds. A target must exceed `threshold` times this scale and exceed
   `min_deviation` at **both** neighborhoods, with the same residual sign.
   The score is a screening ratio, not a calibrated probability or a formal
   measurement-error estimate.

6. **Require spatial support.** Each quadratic design must have rank six and
   condition number at most 10,000. The angular gap between consecutive
   neighbors cannot exceed 150°. The target must be inside the neighbor
   convex hull with a margin of at least 5% of the support radius. Lines,
   survey edges and poorly surrounded locations are deliberately skipped.

7. **Protect candidate groups.** Two statistical candidates are considered
   neighbors if their separation is at most `isolation_factor` (default 1.75)
   times either point's local spacing. Local spacing is the median distance
   to the four nearest distinct valid neighbors. Such groups remain flagged
   but are not automatically edited. A protected candidate is also retained.

8. **Refit from clean original observations.** Every statistical candidate,
   including protected and grouped candidates, is excluded from the
   replacement reference set. Both neighborhoods are reconstructed and must
   pass the geometry and residual checks again. Replacement uses the
   smaller-neighborhood quadratic prediction. If clean support is inadequate,
   the point stays unchanged. There is no spatial extrapolation, sequential
   correction cascade or iterative deletion of newly discovered candidates.

`noise_floor` affects the robust regression weights as well as the final
scale; `min_deviation` is an additional physical-amplitude condition. Use
survey knowledge to choose them. Setting either to zero does not estimate
the observational noise automatically.

## Diagnostics and row identity

| Entry | Shape | Meaning |
|---|---|---|
| `x`, `y`, `anomaly` | output length | Returned observations in original row order |
| `input_indices` | output length | Input row associated with each output row |
| `candidate_mask` | input length | Statistical candidates at both scales |
| `outlier_mask`, `indices` | input length / selected indices | Isolated, unprotected candidates confirmed using clean neighbors |
| `supported_mask` | input length | Both initial fits passed count and geometry checks |
| `changed_mask`, `changed_indices` | input length / selected indices | Rows changed or removed by the selected action; empty for `flag` |
| `keep_mask` | input length | Rows retained in the output |
| `cluster_mask`, `protected_mask`, `duplicate_mask`, `finite_mask` | input length | Independent diagnostic classifications |
| `predicted`, `residual`, `score`, `scale`, `radius`, `condition` | `(input length, 2)` | Initial leave-one-out fit diagnostics, one column per scale |
| `neighbor_count`, `scale_reason` | `(input length, 2)` | Actual support size and support outcome |
| `replacement_predicted`, `replacement_score` | `(input length, 2)` | Fits after excluding all statistical candidates |
| `replacement` | input length | Accepted replacement value; NaN elsewhere |
| `reason` | input length | Final reason for retention or acceptance |
| `parameters` | dictionary | Effective radius, coordinate-unit requirements and fixed algorithm settings |

Typical reasons include `isolated_outlier`, `not_candidate`,
`candidate_cluster`, `protected`, `duplicate_xy`, `nonfinite_anomaly`,
`nonfinite_coordinates`, `insufficient_neighbors`, `poor_angular_coverage`,
`rank_deficient`, `outside_safe_hull` and `insufficient_clean_neighbors`.
Missing fit diagnostics are NaN, not fabricated estimates. Numeric arrays
and per-row reason strings can be written directly to an audit table.

## Interpretation limits

**A genuine geological anomaly sampled at only one point may be flagged.**
A sharp isolated source can be statistically indistinguishable from a bad
reading using these observations alone. The tests protect resolved, broad
Gaussian anomalies; they do not establish that every physical maximum is
preserved. Review acquisition records and neighboring coverage and use
`protected_mask` when appropriate.

The method deliberately leaves grouped anomalies, duplicate locations,
poorly supported border values and sparse isolated measurements unchanged.
That conservatism can leave real errors in place. A complete map after
interpolation does not provide missing observational support.

Run the function on station or survey samples when those are available.
Running it on an already interpolated raster diagnoses unusual **grid
nodes**, not original instrument readings; interpolation can spread an error
over several cells. Changes to a gravity input can also affect derivatives
and normalized attributes over a wider area, so compare those downstream
maps using the same processing and color scales.

This repository contains synthetic validation only, with no private survey
observations or maps.

## Numerical checks

```bash
python -m pip install numpy scipy pytest
python -m pytest -q tests/test_spatial_despike.py
```

Tests cover positive/negative spike recovery on a known affine field,
unchanged unflagged values, resolved Gaussian anomalies, candidate groups,
boundaries, duplicates, nonfinite rows, collinear and sparse support,
explicit radii and amplitude limits, protected observations, action modes,
original-row mappings and invariance to sign, offsets and input permutation.
