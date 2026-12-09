"""Deterministic extrema classification and selective spatial reconstruction.

Only NumPy and SciPy are required. Radius describes the observed field's
connected half-prominence footprint, not a physical source radius. This is
an extrema-tree method, not a grayscale area opening or a noise classifier.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import linalg as spla
from scipy.spatial import ConvexHull, QhullError, distance


def _number(value, name, minimum=0.0, strict=False):
    value = float(value)
    if not np.isfinite(value) or value < minimum or (strict and value == minimum):
        raise ValueError(f"{name} must be finite and {'>' if strict else '>='} {minimum}")
    return value


def _grid(x, y, anomaly, valid_mask):
    """Canonical increasing axes plus reversible mapping to the input layout."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    a = np.asarray(anomaly, dtype=float)
    original_shape = a.shape
    if a.ndim == 2:
        if x.ndim == y.ndim == 1 and a.shape == (len(y), len(x)):
            xx, yy = np.meshgrid(x, y)
        elif x.shape == y.shape == a.shape:
            xx, yy = x, y
        else:
            raise ValueError("A raster requires x/y axes or matching coordinate grids")
    elif a.ndim == 1 and x.shape == y.shape == a.shape:
        xx, yy = x, y
    else:
        raise ValueError("Supply a regular raster or flattened complete rectilinear grid")
    if not np.isfinite(xx).all() or not np.isfinite(yy).all():
        raise ValueError("Coordinates must be finite projected coordinates")
    xv, yv = np.unique(xx), np.unique(yy)
    if len(xv) < 3 or len(yv) < 3 or len(xv)*len(yv) != a.size:
        raise ValueError("A complete rectilinear grid with at least 3 nodes per axis is required")
    for axis in (xv, yv):
        steps = np.diff(axis)
        if not np.allclose(steps, steps[0], rtol=1e-7, atol=1e-8):
            raise ValueError("Coordinates must form a regularly spaced grid")
    ix, iy = np.searchsorted(xv, xx.ravel()), np.searchsorted(yv, yy.ravel())
    loc = iy*len(xv)+ix
    if len(np.unique(loc)) != a.size:
        raise ValueError("Duplicate grid coordinates")
    z = np.empty(a.size, dtype=float)
    z[loc] = a.ravel()
    z = z.reshape(len(yv), len(xv))
    valid = np.isfinite(z)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != original_shape:
            raise ValueError("valid_mask must match anomaly shape")
        mapped = np.empty(a.size, dtype=bool)
        mapped[loc] = vm.ravel()
        valid &= mapped.reshape(z.shape)
    if valid.sum() < 3:
        raise ValueError("At least three valid nodes are required")
    return xv, yv, z, valid, loc, original_shape


def _plane(x, y, z, valid):
    xx, yy = np.meshgrid(x, y)
    xc, yc = float(xx[valid].mean()), float(yy[valid].mean())
    scale = max(float(np.ptp(x)), float(np.ptp(y)), 1.0)
    design = np.column_stack((np.ones(valid.sum()), (xx[valid]-xc)/scale,
                              (yy[valid]-yc)/scale))
    coef, _, rank, _ = np.linalg.lstsq(design, z[valid], rcond=None)
    if rank != 3:
        raise ValueError("Valid support does not constrain a first-order plane")
    p = coef[0]+coef[1]*(xx-xc)/scale+coef[2]*(yy-yc)/scale
    return p, {"intercept":float(coef[0]), "slope_x":float(coef[1]/scale),
               "slope_y":float(coef[2]/scale), "centre_x":xc, "centre_y":yc}


def _neighbors(index, ny, nx, connectivity):
    row, col = divmod(int(index), nx)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if not (dr or dc) or (connectivity == 4 and abs(dr)+abs(dc) != 1):
                continue
            rr, cc = row+dr, col+dc
            if 0 <= rr < ny and 0 <= cc < nx:
                yield rr*nx+cc


def _extrema_tree(field, valid, sign, connectivity):
    """Upper-component elder-rule tree, batching equal-valued plateaus."""
    ny, nx = field.shape
    values = sign*field.ravel()
    ids = np.flatnonzero(valid.ravel())
    ids = ids[np.lexsort((ids, -values[ids]))]
    parent = np.full(field.size, -1, dtype=int)
    members, owners, features = {}, {}, []

    def find(i):
        j = i
        while parent[j] != j:
            j = parent[j]
        while parent[i] != i:
            k = parent[i]
            parent[i] = j
            i = k
        return j

    def combine(a, b, owner=None):
        a, b = find(a), find(b)
        if a == b:
            if owner is not None:
                owners[a] = owner
            return a
        if len(members[a]) < len(members[b]):
            a, b = b, a
        parent[b] = a
        members[a].extend(members.pop(b))
        olda, oldb = owners.pop(a, None), owners.pop(b, None)
        chosen = owner if owner is not None else (olda if olda is not None else oldb)
        if chosen is not None:
            owners[a] = chosen
        return a

    cursor = 0
    while cursor < len(ids):
        end = cursor+1
        level = values[ids[cursor]]
        while end < len(ids) and values[ids[end]] == level:
            end += 1
        batch = ids[cursor:end]
        for p in batch:
            parent[p] = p
            members[p] = [int(p)]
        # Plateaus are formed before joining older components: no artificial
        # zero-prominence extrema depend on the ordering of equal pixels.
        for p in batch:
            for q in _neighbors(p, ny, nx, connectivity):
                if parent[q] >= 0 and values[q] == level:
                    combine(int(p), q)
        plateaus = {}
        for p in batch:
            plateaus.setdefault(find(int(p)), []).append(int(p))
        for plateau in sorted(plateaus.values(), key=min):
            root = find(plateau[0])
            old = set()
            for p in plateau:
                for q in _neighbors(p, ny, nx, connectivity):
                    if parent[q] >= 0 and values[q] > level:
                        old.add(find(q))
            old = {find(r) for r in old}
            if not old:
                feature = len(features)
                rr, cc = np.divmod(plateau, nx)
                # The closest plateau node to its centroid, then row-major tie.
                dist = (rr-rr.mean())**2+(cc-cc.mean())**2
                representative = int(np.asarray(plateau)[np.lexsort((plateau, dist))[0]])
                features.append({"peak":float(level), "pixel":representative,
                                 "peak_pixels":list(plateau), "parent":None,
                                 "saddle":None, "members":None})
                owners[root] = feature
            else:
                candidates = {owners[r] for r in old}
                elder = min(candidates, key=lambda k:(-features[k]["peak"], features[k]["pixel"]))
                for oldroot in sorted(old):
                    child = owners[oldroot]
                    if child != elder:
                        features[child]["saddle"] = float(level)
                        features[child]["parent"] = elder
                        features[child]["members"] = np.asarray(members[oldroot], dtype=int)
                for oldroot in sorted(old):
                    root = combine(root, oldroot, elder)
                owners[find(root)] = elder
        cursor = end
    for root, owner in owners.items():
        if find(root) == root and features[owner]["members"] is None:
            features[owner]["members"] = np.asarray(members[root], dtype=int)
    return features


def _component_at(field, membership, threshold, peak, sign, connectivity):
    mask = np.zeros(field.shape, dtype=bool)
    mask.ravel()[membership] = True
    mask &= sign*field >= threshold
    structure = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    labels, _ = ndimage.label(mask, structure=structure)
    key = labels.ravel()[peak]
    return labels == key if key else np.zeros_like(mask)


def _geometry(mask, x, y):
    rows, cols = np.nonzero(mask)
    dx, dy = float(np.diff(x).mean()), float(np.diff(y).mean())
    area = float(len(rows)*dx*dy)
    points = np.column_stack((x[cols], y[rows]))
    if len(points) > 1:
        cov = np.cov(points.T, bias=True)
    else:
        cov = np.zeros((2,2))
    cov += np.diag([dx*dx/12, dy*dy/12])
    eig, vec = np.linalg.eigh(cov)
    major, minor = 2*np.sqrt(eig[1]), 2*np.sqrt(eig[0])
    hullpoints = points
    if len(points) >= 3:
        try:
            hullpoints = points[ConvexHull(points).vertices]
        except QhullError:
            pass
    maximum = float(distance.pdist(hullpoints).max()) if len(hullpoints)>1 else 0.0
    maximum += float(np.hypot(dx, dy))
    return {"area_m2":area, "radius_m":float(np.sqrt(area/np.pi)),
            "pixel_count":int(len(rows)), "semimajor_m":float(major),
            "semiminor_m":float(minor), "elongation":float(major/minor),
            "orientation_deg":float(np.degrees(np.arctan2(vec[1,1],vec[0,1]))%180),
            "max_extent_m":maximum}


def spatial_classifier(x, y, anomaly, *, valid_mask=None, detrend=False,
                       connectivity=8, min_prominence=0.0,
                       footprint_fraction=0.1):
    """Classify maxima/minima by connected half-prominence spatial radius.

    x/y must use the same projected length unit (metres for ``radius_m``).
    A feature merges into an older/higher extremum at its saddle. Its size
    is the connected area at half that prominence, expressed as sqrt(A/pi).
    Component roots have no measured saddle and are retained as censored.
    ``detrend=True`` or ``'plane'`` subtracts a least-squares first-order
    plane only from the analysis copy. No input values are changed.

    Returns a dictionary with JSON-safe ``features``, and canonical 2-D
    ``regions`` (low-prominence footprints), ``half_regions``,
    ``merge_regions``, coordinates, hierarchy and analysis diagnostics.
    Finite domain-edge components are flagged; missing data are not filled.
    """
    if connectivity not in (4,8):
        raise ValueError("connectivity must be 4 or 8")
    if detrend not in (False, True, "plane"):
        raise ValueError("detrend must be False, True or 'plane'")
    min_prominence = _number(min_prominence,"min_prominence")
    footprint_fraction = _number(footprint_fraction,"footprint_fraction",strict=True)
    if footprint_fraction > 0.5:
        raise ValueError("footprint_fraction must be at most 0.5")
    xv,yv,z,valid,loc,shape = _grid(x,y,anomaly,valid_mask)
    trend = np.zeros(z.shape)
    trend_info = None
    if detrend:
        trend,trend_info = _plane(xv,yv,z,valid)
    analysis = z-trend
    structure = ndimage.generate_binary_structure(2,1 if connectivity==4 else 2)
    boundary = valid & ~ndimage.binary_erosion(valid, structure=structure, border_value=0)
    records, regions, half_regions, merge_regions, hierarchy = [], {}, {}, {}, []
    for sign,polarity,prefix in ((1,"maxima","max"),(-1,"minima","min")):
        tree = _extrema_tree(analysis,valid,sign,connectivity)
        for index,node in enumerate(tree):
            identifier = f"{prefix}_{index+1:04d}"
            row,col = divmod(node["pixel"],z.shape[1])
            members = node["members"]
            merged = np.zeros(z.shape,dtype=bool)
            merged.ravel()[members] = True
            root = node["saddle"] is None
            prominence = None if root else float(node["peak"]-node["saddle"])
            touches = bool(np.any(boundary & merged))
            parent_id = None if root else f"{prefix}_{node['parent']+1:04d}"
            record = {"id":identifier,"polarity":polarity,"row":int(row),"col":int(col),
                      "x":float(xv[col]),"y":float(yv[row]),
                      "peak_value":float(sign*node["peak"]),"original_value":float(z[row,col]),
                      "saddle_value":None if root else float(sign*node["saddle"]),
                      "prominence":prominence,"parent_id":parent_id,
                      "censored":bool(root or touches),"boundary":touches,"root":root,
                      "peak_boundary":bool(np.any(boundary.ravel()[node["peak_pixels"]])),
                      "peak_pixels":[int(v) for v in node["peak_pixels"]],
                      "merge_pixel_count":int(len(members)),"radius_m":None,
                      "area_m2":None,"pixel_count":None,"elongation":None,
                      "max_extent_m":None,"underresolved":False,
                      "status":"root_without_saddle" if root else "classified"}
            merge_regions[identifier] = merged
            if not root:
                half = _component_at(analysis,members,node["saddle"]+0.5*prominence,
                                     node["pixel"],sign,connectivity)
                footprint = _component_at(analysis,members,
                    node["saddle"]+footprint_fraction*prominence,node["pixel"],sign,connectivity)
                record.update(_geometry(half,xv,yv))
                record["underresolved"] = bool(record["pixel_count"] < 4)
                record["footprint_pixel_count"] = int(footprint.sum())
                record["footprint_radius_m"] = float(np.sqrt(footprint.sum()*np.diff(xv).mean()*np.diff(yv).mean()/np.pi))
                if touches:
                    record["status"] = "boundary_censored"
                elif prominence < min_prominence:
                    record["status"] = "below_min_prominence"
                half_regions[identifier],regions[identifier] = half,footprint
                hierarchy.append({"child":identifier,"parent":parent_id,
                                  "saddle_value":record["saddle_value"]})
            records.append(record)
    return {"features":records,"regions":regions,"half_regions":half_regions,
            "merge_regions":merge_regions,"hierarchy":hierarchy,"x":xv,"y":yv,
            "valid_mask":valid,"analysis_field":analysis,"trend":trend,
            "parameters":{"method":"plateau_aware_max_min_component_trees",
                "radius_definition":"equivalent_connected_half_prominence_area",
                "connectivity":connectivity,"min_prominence":min_prominence,
                "footprint_fraction":footprint_fraction,"detrend":bool(detrend),
                "trend":trend_info,"spacing_m":[float(np.diff(xv).mean()),float(np.diff(yv).mean())],
                "underresolved_definition":"fewer than four half-prominence cells",
                "underresolved_policy":"reported, not automatically rejected"}}


def _hard_curvature_fill(field, mask, valid, dx, dy, tension):
    """Thin-plate energy with exterior fixed by elimination, not soft data fit."""
    ny,nx = field.shape
    ix,iy = sparse.eye(nx,format="csr"),sparse.eye(ny,format="csr")
    def diff(n,order):
        coefficients = [-1.,1.] if order==1 else [1.,-2.,1.]
        return sparse.diags([np.full(n-order,c) for c in coefficients],
                            np.arange(order+1),shape=(n-order,n),format="csr")
    h = min(dx,dy)
    d1x,d1y,d2x,d2y = diff(nx,1),diff(ny,1),diff(nx,2),diff(ny,2)
    operators = [((1-tension)**0.5,sparse.kron(iy,d2x)*(h/dx)**2),
                 ((2*(1-tension))**0.5,sparse.kron(d1y,d1x)*(h*h/(dx*dy))),
                 ((1-tension)**0.5,sparse.kron(d2y,ix)*(h/dy)**2)]
    if tension:
        operators.extend([(tension**0.5,sparse.kron(iy,d1x)*(h/dx)),
                          (tension**0.5,sparse.kron(d1y,ix)*(h/dy))])
    bad = (~valid).ravel().astype(float)
    kept = []
    for weight,operator in operators:
        operator = operator.tocsr()
        goodrows = np.asarray(abs(operator)@bad).ravel()==0
        kept.append(weight*operator[goodrows])
    d = sparse.vstack(kept,format="csr")
    stiffness = (d.T@d).tocsr()
    unknown = np.flatnonzero(mask.ravel())
    known = np.flatnonzero((valid & ~mask).ravel())
    # Removing a known affine background makes the gradient penalty preserve
    # affine input exactly; it does not prescribe a planar hole filling.
    xv,yv = np.arange(nx)*dx,np.arange(ny)*dy
    plane,_ = _plane(xv,yv,field,valid & ~mask)
    residual = field-plane
    system = stiffness[unknown][:,unknown].tocsc()
    rhs = -(stiffness[unknown][:,known]@residual.ravel()[known])
    with warnings.catch_warnings():
        warnings.simplefilter("error",spla.MatrixRankWarning)
        solution = spla.spsolve(system,rhs)
    if not np.isfinite(solution).all():
        raise ValueError("Non-finite minimum-curvature solution")
    error = float(np.linalg.norm(system@solution-rhs)/max(np.linalg.norm(rhs),1.0))
    if error > 1e-7:
        raise ValueError("Minimum-curvature solve residual exceeds tolerance")
    output = field.copy()
    output.ravel()[unknown] = solution+plane.ravel()[unknown]
    return output,{"solver":"hard_exterior_sparse_thin_plate","tension":tension,
        "unknown_nodes":int(len(unknown)),"linear_relative_residual":error,
        "boundary_condition":"known exterior eliminated exactly; cross-boundary curvature penalty",
        "derivative_continuity":"encouraged discretely, not an exact continuous C1 guarantee"}


def spatial_filter(x, y, anomaly, *, max_radius, polarity="both", valid_mask=None,
                   detrend=False, connectivity=8, min_prominence=0.0,
                   footprint_fraction=0.1, max_elongation=3.0,
                   max_extent_factor=3.0, margin_cells=1, tension=0.1,
                   reject_underresolved=False):
    """Classify then selectively reconstruct compact extrema below a radius.

    ``max_radius`` is in coordinate units (metres recommended), not a kernel
    width. Both signs are classified in every call. Extrema roots, boundary
    branches, elongated structures, oversized extents, and masks overlapping
    protected extrema are retained. The footprint reaches 10% prominence by
    default and is enlarged by one cell; this is distinct from the 50% radius.
    All accepted masks are solved together; known values outside are hard
    constraints. Existing NaNs and values outside ``valid_mask`` are retained.
    """
    max_radius = _number(max_radius,"max_radius",strict=True)
    max_elongation = _number(max_elongation,"max_elongation",minimum=1.)
    max_extent_factor = _number(max_extent_factor,"max_extent_factor",strict=True)
    tension = _number(tension,"tension")
    if tension >= 1:
        raise ValueError("tension must be below 1")
    if polarity not in ("both","maxima","minima"):
        raise ValueError("polarity must be both, maxima or minima")
    if isinstance(margin_cells,bool) or int(margin_cells)!=margin_cells or margin_cells<0:
        raise ValueError("margin_cells must be a nonnegative integer")
    margin_cells = int(margin_cells)
    xv,yv,z,valid,loc,shape = _grid(x,y,anomaly,valid_mask)
    classification = spatial_classifier(x,y,anomaly,valid_mask=valid_mask,
        detrend=detrend,connectivity=connectivity,min_prominence=min_prominence,
        footprint_fraction=footprint_fraction)
    structure = ndimage.generate_binary_structure(2,1 if connectivity==4 else 2)
    rejected,candidates,masks = {},[],{}
    for f in classification["features"]:
        reason = None
        if f["root"]: reason = "root_without_observed_saddle"
        elif f["boundary"]: reason = "boundary_censored"
        elif polarity!="both" and f["polarity"]!=polarity: reason = "polarity_not_selected"
        elif f["prominence"] < min_prominence: reason = "below_min_prominence"
        elif f["radius_m"] > max_radius: reason = "radius_above_threshold"
        elif f["elongation"] > max_elongation: reason = "elongated_structure"
        elif f["max_extent_m"] > max_extent_factor*max_radius: reason = "extent_above_threshold"
        elif reject_underresolved and f["underresolved"]: reason = "underresolved"
        if reason is None:
            footprint = classification["regions"][f["id"]]
            mask = ndimage.binary_dilation(footprint,structure=structure,
                iterations=margin_cells) if margin_cells else footprint.copy()
            # Two intact surrounding cells are needed by second differences.
            support = ndimage.binary_dilation(mask,structure=structure,iterations=2)
            padded_valid = np.pad(valid,2,constant_values=False)
            padded_mask = np.pad(mask,2,constant_values=False)
            padded_support = ndimage.binary_dilation(padded_mask,structure=structure,iterations=2)
            if np.any(padded_support & ~padded_valid):
                reason = "insufficient_closed_support"
            else:
                candidates.append(f["id"])
                masks[f["id"]] = mask
        if reason:
            rejected[f["id"]] = reason
    # Cascading protection: a rejected candidate becomes a retained extremum.
    # Protect retained peak cores, not entire parent footprints (which may
    # contain legitimate nested targets). A boundary-connected root plateau
    # is the background, not a local object to protect everywhere. No overlap
    # suppression by feature size.
    selected = list(candidates)
    changed = True
    while changed:
        changed = False
        protected = np.zeros(z.shape,dtype=bool)
        for f in classification["features"]:
            if f["id"] not in selected:
                if f["root"] and f["peak_boundary"] and len(f["peak_pixels"]) > 1:
                    continue
                protected.ravel()[f["peak_pixels"]] = True
        for identifier in list(selected):
            if np.any(masks[identifier] & protected):
                selected.remove(identifier)
                rejected[identifier] = "overlaps_retained_extremum"
                changed = True
    intervention = np.zeros(z.shape,dtype=bool)
    for identifier in selected:
        intervention |= masks[identifier]
    result = z.copy()
    solve_report = {"solver":"not_needed","unknown_nodes":0}
    if intervention.any():
        try:
            result,solve_report = _hard_curvature_fill(z,intervention,valid,
                float(np.diff(xv).mean()),float(np.diff(yv).mean()),tension)
        except (ValueError,RuntimeError,spla.MatrixRankWarning) as error:
            for identifier in selected:
                rejected[identifier] = "reconstruction_failed"
            selected = []
            intervention[:] = False
            solve_report = {"solver":"failed_original_retained","message":str(error),"unknown_nodes":0}
    # These are data invariants, not numerical tolerance assertions.
    if not np.array_equal(result[~intervention],z[~intervention],equal_nan=True):
        raise RuntimeError("Unexpected exterior modification")
    if np.any(np.isfinite(z)&~np.isfinite(result)):
        raise RuntimeError("Reconstruction created missing data")
    modified = intervention & (result!=z)
    correction = np.zeros(z.shape)
    correction[intervention] = result[intervention]-z[intervention]
    remaining = []
    for f in classification["features"]:
        f["selected"] = f["id"] in selected
        f["selection_reason"] = "selected" if f["selected"] else rejected.get(f["id"],"retained")
        if f["selected"]:
            rr,cc = f["row"],f["col"]
            patch = (result-classification["trend"])[rr-1:rr+2,cc-1:cc+2]
            centre = patch[1,1]
            other = np.delete(patch.ravel(),4)
            sign = 1 if f["polarity"]=="maxima" else -1
            scale = max(np.ptp(other),1.)
            remains = bool(sign*centre > np.max(sign*other)+1e-10*scale)
            f["residual_extremum_at_original_centre"] = remains
            f["filtered_value"] = float(result[rr,cc])
            if remains: remaining.append(f["id"])
    def restore(array):
        return np.asarray(array).ravel()[loc].reshape(shape).copy()
    return {"anomaly":restore(result),"classification":classification,
        "selected_ids":selected,"candidate_ids":candidates,"rejected":rejected,
        "modified_mask":restore(modified),"intervention_mask":restore(intervention),
        "correction":restore(correction),"selected_regions":{k:masks[k] for k in selected},
        "report":{"max_radius":max_radius,"polarity":polarity,
            "max_elongation":max_elongation,"max_extent_factor":max_extent_factor,
            "margin_cells":margin_cells,"reject_underresolved":bool(reject_underresolved),
            "features":len(classification["features"]),"candidates":len(candidates),
            "selected":len(selected),"modified_nodes":int(modified.sum()),
            "intervention_nodes":int(intervention.sum()),"exterior_identical":True,
            "new_missing_values":0,"residual_extrema_at_original_centres":remaining,
            "extrema_diagnostic_scope":"Only original selected centres are checked here; reclassify the output to audit new or shifted extrema throughout the map and at mask seams.",
            "reconstruction":solve_report,
            "limitations":["Observed-field size is not source size or a noise label.",
                "Overlapping source contributions cannot be uniquely separated.",
                "A finite footprint can retain anomaly tails; complete physical removal is not guaranteed.",
                "Minimum-curvature reconstruction can create or move extrema, including at the seam outside an intervention mask; unchanged exterior values do not imply unchanged neighbor ordering.",
                "Underresolved sizes are cell-based descriptors, not precise physical estimates."]}}
