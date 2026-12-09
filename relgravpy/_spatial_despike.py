"""Conservative, auditable spatial screening of isolated scalar observations.

This module depends only on NumPy and SciPy. It does not import the optional
GIS dependencies of :mod:`relgravpy.grav_processing`.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree


def _positive_number(value, name, *, allow_zero=False):
    value = float(value)
    if not np.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {qualifier} number")
    return value


def _neighbors(tree, points, target, count, radius, exclude=None):
    """Deterministic distance order, including all ties at the kth distance."""
    ids = np.asarray(tree.query_ball_point(target, radius), dtype=int)
    if exclude is not None:
        ids = ids[ids != exclude]
    if ids.size < count:
        return None
    distances = np.linalg.norm(points[ids]-target, axis=1)
    # The tree rows are in canonical (x,y) order. Group roundoff-scale distance
    # ties before sorting; include the entire final tie to avoid directional
    # selection on a regular grid. This does not enlarge the physical radius.
    tie_tol = 1e-12*max(radius, 1.0)
    distance_keys = np.rint(distances/tie_tol).astype(np.int64)
    order = np.lexsort((ids, distance_keys))
    ids, distances, distance_keys = ids[order], distances[order], distance_keys[order]
    take = distance_keys <= distance_keys[count-1]
    return ids[take], distances[take]


def _local_fit(points, values, target, *, noise_floor, numeric_floor):
    """Robust quadratic prediction at the target, which is not an observation."""
    delta = points-target
    radius = float(np.max(np.linalg.norm(delta, axis=1)))
    if radius <= 0:
        return None, "duplicate_support"
    uv = delta/radius
    u, v = uv.T
    design = np.column_stack((np.ones(u.size), u, v, u*u, u*v, v*v))
    if np.linalg.matrix_rank(design) < 6:
        return None, "rank_deficient"
    condition = float(np.linalg.cond(design))
    if condition > 1e4:
        return None, "ill_conditioned"
    angles = np.sort(np.arctan2(v, u))
    max_gap = float(np.max(np.diff(np.r_[angles, angles[0]+2*np.pi])))
    if max_gap > np.deg2rad(150.0):
        return None, "poor_angular_coverage"
    try:
        hull = ConvexHull(uv)
    except QhullError:
        return None, "rank_deficient"
    # Equation normals returned by Qhull have unit length. The target must
    # be at least 5% of the support radius inside every convex-hull edge.
    if np.max(hull.equations[:, -1]) >= -0.05:
        return None, "outside_safe_hull"

    reference = float(np.median(values))
    response = values-reference
    coefficients = np.linalg.lstsq(design, response, rcond=None)[0]
    weights = np.ones(values.size)
    for iteration in range(30):
        residual = response-design@coefficients
        mad = 1.4826*float(np.median(np.abs(residual-np.median(residual))))
        scale = max(mad, noise_floor, numeric_floor)
        absolute = np.abs(residual)
        new_weights = np.ones(values.size)
        large = absolute > 1.345*scale
        new_weights[large] = (1.345*scale)/absolute[large]
        weighted_design = np.sqrt(new_weights)[:, None]*design
        if np.linalg.cond(weighted_design) > 1e4:
            return None, "ill_conditioned_robust_fit"
        updated = np.linalg.lstsq(
            weighted_design, np.sqrt(new_weights)*response, rcond=None)[0]
        weights = new_weights
        converged = np.max(np.abs(updated-coefficients)) <= 1e-8*max(
            scale, float(np.max(np.abs(coefficients))), numeric_floor)
        coefficients = updated
        if converged:
            break
    residual = response-design@coefficients
    mad = 1.4826*float(np.median(np.abs(residual-np.median(residual))))
    # The modest finite-degree-of-freedom correction avoids optimistic scales
    # after fitting six parameters. The floor is in anomaly units.
    scale = max(mad*np.sqrt(values.size/(values.size-6)),
                noise_floor, numeric_floor)
    return {
        "predicted": reference+float(coefficients[0]),
        "scale": scale,
        "mad": mad,
        "radius": radius,
        "count": values.size,
        "condition": condition,
        "iterations": iteration+1,
        "min_weight": float(weights.min()),
    }, "ok"


def despike_spatial(
    x, y, anomaly, *, neighbors=(24, 48), radius=None, threshold=6.0,
    noise_floor=0.0, min_deviation=0.0, isolation_factor=1.75,
    protected_mask=None, action="flag",
):
    """Flag, replace or remove isolated spatial anomaly candidates.

    Parameters
    ----------
    x, y, anomaly : one-dimensional array-like
        Equal-length observations. Use projected x/y in the same linear
        units. Values may be gravity, magnetic or another scalar anomaly.
        Inputs are never modified. Nonfinite rows and exact duplicate XY
        locations are retained, excluded from screening and diagnosed.
    neighbors : pair of int, default (24, 48)
        Two distinct neighborhood sizes, each at least 8. The target is
        excluded. All distance ties at the kth neighbor are included.
    radius : positive float, optional
        Maximum physical neighbor distance in x/y units. The automatic
        default is eight times the median first-neighbor distance among
        finite, nonduplicate observations. It is a fixed scale limit for
        this dataset, not an unrestricted expansion in sparse regions.
    threshold : positive float, default 6
        Required absolute residual/MAD score at BOTH neighborhood scales.
        Residuals must have the same sign at both scales.
    noise_floor, min_deviation : nonnegative float, default 0
        Minimum robust residual scale and minimum absolute target residual,
        respectively, in anomaly units. Supply survey-appropriate values;
        neither is inferred as a measurement uncertainty.
    isolation_factor : positive float, default 1.75
        A candidate is isolated only if no other statistical candidate is
        within this factor times either point's local spacing. Spacing is
        the median distance to the four nearest distinct valid neighbors.
    protected_mask : one-dimensional bool array, optional
        Protected observations can be diagnosed but are never changed.
    action : {"flag", "replace", "remove"}, default "flag"
        Flag leaves all rows unchanged. Replace modifies only accepted
        isolated observations. Remove drops those rows from x/y/anomaly.

    Returns
    -------
    result : dict
        ``x``, ``y``, ``anomaly`` contain output observations in original
        order. ``input_indices`` maps each output row to its input row.
        All other per-observation arrays retain INPUT length, including
        ``candidate_mask`` (two-scale statistical flags), ``outlier_mask``
        (isolated, unprotected and independently refit candidates),
        ``supported_mask``, ``changed_mask``, ``keep_mask``, ``reason``,
        ``local_spacing`` and ``replacement``. ``indices`` contains input
        indices selected by outlier_mask. ``predicted``, ``residual``,
        ``score``, ``scale``, ``radius``, ``neighbor_count`` and
        ``scale_reason`` have shape (n, 2), one column per scale.
        ``replacement_predicted`` and ``replacement_score`` describe the
        refit after excluding ALL statistical candidates.

    Notes
    -----
    Each leave-one-out prediction is a Huber-IRLS local quadratic. Scores
    use the MAD of detrended neighbor residuals, not raw neighbor spread.
    Fits require rank 6, condition number <=1e4, angular gaps <=150 degrees
    and the target at least 5% of the support radius inside its convex hull.
    These conservative support rules intentionally skip borders, lines,
    duplicates and sparse observations. Candidate clusters are flagged but
    not automatically edited. Accepted points are refit from clean original
    observations at both scales; replacement uses the smaller-scale fit.
    There is no iterative deletion or spatial extrapolation.

    A statistically isolated anomaly may be geological. A bull's-eye may
    also originate in gridding or undersampling. Flags are screening
    evidence, not proof of an erroneous observation. Review them before
    using ``action='replace'`` or ``action='remove'``.
    """
    arrays = [np.asarray(a, dtype=float) for a in (x, y, anomaly)]
    if any(a.ndim != 1 for a in arrays) or len({a.size for a in arrays}) != 1:
        raise ValueError("x, y and anomaly must be equal-length one-dimensional arrays")
    x, y, anomaly = (a.copy() for a in arrays)
    n = x.size
    if action not in {"flag", "replace", "remove"}:
        raise ValueError("action must be 'flag', 'replace' or 'remove'")
    try:
        sizes = tuple(neighbors)
    except TypeError as exc:
        raise ValueError("neighbors must contain two distinct integers >=8") from exc
    if (len(sizes) != 2 or any(isinstance(k, (bool, np.bool_)) or
            not isinstance(k, (int, np.integer)) or k < 8 for k in sizes)
            or sizes[0] == sizes[1]):
        raise ValueError("neighbors must contain two distinct integers >=8")
    sizes = tuple(sorted(map(int, sizes)))
    threshold = _positive_number(threshold, "threshold")
    noise_floor = _positive_number(noise_floor, "noise_floor", allow_zero=True)
    min_deviation = _positive_number(min_deviation, "min_deviation", allow_zero=True)
    isolation_factor = _positive_number(isolation_factor, "isolation_factor")
    if radius is not None:
        radius = _positive_number(radius, "radius")
    if protected_mask is None:
        protected = np.zeros(n, bool)
    else:
        protected = np.asarray(protected_mask)
        if protected.shape != (n,) or protected.dtype.kind != "b":
            raise ValueError("protected_mask must be a boolean array with input length")
        protected = protected.copy()

    coordinates = np.column_stack((x, y))
    finite_xy = np.isfinite(coordinates).all(axis=1)
    finite = finite_xy & np.isfinite(anomaly)
    duplicate = np.zeros(n, bool)
    if finite_xy.any():
        _, inverse, counts = np.unique(coordinates[finite_xy], axis=0,
                                       return_inverse=True, return_counts=True)
        duplicate[finite_xy] = counts[inverse] > 1
    usable = finite & ~duplicate
    reason = np.full(n, "insufficient_neighbors", dtype="U40")
    reason[~np.isfinite(anomaly)] = "nonfinite_anomaly"
    reason[~finite_xy] = "nonfinite_coordinates"
    reason[duplicate] = "duplicate_xy"
    supported = np.zeros(n, bool)
    candidate = np.zeros(n, bool)
    accepted = np.zeros(n, bool)
    cluster = np.zeros(n, bool)
    local_spacing = np.full(n, np.nan)
    replacement = np.full(n, np.nan)
    diagnostic = {key: np.full((n, 2), np.nan) for key in
                  ("predicted", "residual", "score", "scale", "radius",
                   "condition", "replacement_predicted", "replacement_score")}
    neighbor_count = np.zeros((n, 2), dtype=int)
    scale_reason = np.full((n, 2), "not_tested", dtype="U40")
    global_spacing = None
    effective_radius = radius

    if np.count_nonzero(usable) >= 2:
        original_ids = np.flatnonzero(usable)
        order = np.lexsort((y[original_ids], x[original_ids]))
        original_ids = original_ids[order]
        points = coordinates[original_ids]
        origin = np.median(points, axis=0)
        points = points-origin
        values = anomaly[original_ids]
        tree = cKDTree(points)
        distances, _ = tree.query(points, k=min(5, points.shape[0]))
        local_spacing[original_ids] = np.median(distances[:, 1:], axis=1)
        global_spacing = float(np.median(distances[:, 1]))
        if effective_radius is None:
            effective_radius = 8.0*global_spacing
        # A roundoff guard, separate from a physically meaningful noise floor.
        numeric_floor = max(64*np.finfo(float).eps*max(1.0, float(np.max(np.abs(values)))),
                            1e-12*max(1.0, float(np.ptp(values))))

        for position, original in enumerate(original_ids):
            for column, count in enumerate(sizes):
                selected = _neighbors(tree, points, points[position], count,
                                      effective_radius, exclude=position)
                if selected is None:
                    scale_reason[original, column] = "insufficient_neighbors"
                    continue
                ids, _ = selected
                fit, why = _local_fit(points[ids], values[ids], points[position],
                                     noise_floor=noise_floor, numeric_floor=numeric_floor)
                scale_reason[original, column] = why
                neighbor_count[original, column] = ids.size
                if fit is None:
                    continue
                residual = anomaly[original]-fit["predicted"]
                for key in ("predicted", "scale", "radius", "condition"):
                    diagnostic[key][original, column] = fit[key]
                diagnostic["residual"][original, column] = residual
                diagnostic["score"][original, column] = abs(residual)/fit["scale"]
            supported[original] = np.all(scale_reason[original] == "ok")
            if not supported[original]:
                reason[original] = next(s for s in scale_reason[original] if s != "ok")
                continue
            reason[original] = "not_candidate"
            residuals = diagnostic["residual"][original]
            candidate[original] = (
                np.all(diagnostic["score"][original] > threshold)
                and np.all(np.abs(residuals) > min_deviation)
                and np.sign(residuals[0]) == np.sign(residuals[1]))
            if candidate[original]:
                reason[original] = "candidate"

        candidate_positions = np.flatnonzero(candidate[original_ids])
        if candidate_positions.size > 1:
            candidate_ids = original_ids[candidate_positions]
            candidate_tree = cKDTree(points[candidate_positions])
            isolation_radii = isolation_factor*local_spacing[candidate_ids]
            for left, right in candidate_tree.query_pairs(float(isolation_radii.max())):
                distance = np.linalg.norm(points[candidate_positions[left]]-
                                          points[candidate_positions[right]])
                if distance <= max(isolation_radii[left], isolation_radii[right]):
                    cluster[candidate_ids[[left, right]]] = True
        reason[cluster] = "candidate_cluster"
        reason[protected & usable] = "protected"

        clean_positions = np.flatnonzero(~candidate[original_ids])
        clean_points = points[clean_positions]
        clean_values = values[clean_positions]
        clean_tree = cKDTree(clean_points) if clean_positions.size else None
        for position in candidate_positions:
            original = original_ids[position]
            if cluster[original] or protected[original]:
                continue
            refit_results = []
            for column, count in enumerate(sizes):
                selected = None if clean_tree is None else _neighbors(
                    clean_tree, clean_points, points[position], count, effective_radius)
                if selected is None:
                    reason[original] = "insufficient_clean_neighbors"
                    break
                ids, _ = selected
                fit, why = _local_fit(clean_points[ids], clean_values[ids], points[position],
                                     noise_floor=noise_floor, numeric_floor=numeric_floor)
                if fit is None:
                    reason[original] = "clean_"+why
                    break
                residual = anomaly[original]-fit["predicted"]
                score = abs(residual)/fit["scale"]
                diagnostic["replacement_predicted"][original, column] = fit["predicted"]
                diagnostic["replacement_score"][original, column] = score
                refit_results.append((fit["predicted"], residual, score))
            if len(refit_results) != 2:
                continue
            residuals = np.asarray([fit[1] for fit in refit_results])
            scores = np.asarray([fit[2] for fit in refit_results])
            if not (np.all(scores > threshold) and np.all(np.abs(residuals) > min_deviation)
                    and np.sign(residuals[0]) == np.sign(residuals[1])):
                reason[original] = "not_confirmed_clean_neighbors"
                continue
            accepted[original] = True
            replacement[original] = refit_results[0][0]
            reason[original] = "isolated_outlier"

    keep = ~accepted if action == "remove" else np.ones(n, bool)
    changed = accepted.copy() if action in {"replace", "remove"} else np.zeros(n, bool)
    output_values = anomaly.copy()
    if action == "replace":
        output_values[accepted] = replacement[accepted]
    return {
        "x": x[keep].copy(), "y": y[keep].copy(), "anomaly": output_values[keep].copy(),
        "action": action, "input_indices": np.flatnonzero(keep),
        "indices": np.flatnonzero(accepted), "candidate_indices": np.flatnonzero(candidate),
        "changed_indices": np.flatnonzero(changed),
        "candidate_mask": candidate, "outlier_mask": accepted,
        "supported_mask": supported, "changed_mask": changed, "keep_mask": keep,
        "cluster_mask": cluster, "duplicate_mask": duplicate,
        "finite_mask": finite, "protected_mask": protected,
        "reason": reason, "scale_reason": scale_reason,
        "local_spacing": local_spacing, "replacement": replacement,
        "neighbor_count": neighbor_count, **diagnostic,
        "parameters": {
            "neighbors": list(sizes), "requested_radius": radius,
            "effective_radius": effective_radius, "global_spacing": global_spacing,
            "threshold": threshold, "noise_floor": noise_floor,
            "min_deviation": min_deviation, "isolation_factor": isolation_factor,
            "radius_rule": "explicit" if radius is not None else "8 * median nearest-neighbor distance",
            "coordinate_requirement": "projected x/y in the same linear units",
            "model": "leave-one-out quadratic, Huber IRLS",
            "huber_delta": 1.345, "maximum_irls_iterations": 30,
            "max_condition": 1e4, "max_angular_gap_degrees": 150.0,
            "minimum_hull_margin_fraction": 0.05,
            "replacement_source": "original finite nonduplicate observations excluding all statistical candidates",
            "replacement_model": "smaller-neighborhood clean robust quadratic prediction",
        },
    }
