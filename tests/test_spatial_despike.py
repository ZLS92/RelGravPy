"""Synthetic recovery and invariance checks for selective spatial screening."""
import numpy as np
import pytest

from relgravpy._spatial_despike import despike_spatial


@pytest.fixture
def plane():
    x, y = np.meshgrid(np.arange(21.0), np.arange(21.0))
    x, y = x.ravel(), y.ravel()
    truth = 4.0+0.2*x-0.1*y
    return x, y, truth


def test_positive_and_negative_spikes_repaired_without_smoothing(plane):
    x, y, truth = plane
    z = truth.copy()
    spikes = np.array([8*21+8, 13*21+14])
    z[spikes] += [20.0, -17.0]
    original = z.copy()
    result = despike_spatial(x, y, z, action="replace")
    np.testing.assert_array_equal(result["indices"], spikes)
    np.testing.assert_allclose(result["anomaly"][spikes], truth[spikes], atol=1e-10)
    np.testing.assert_array_equal(result["anomaly"][~result["changed_mask"]],
                                  z[~result["changed_mask"]])
    np.testing.assert_array_equal(z, original)
    np.testing.assert_array_equal(result["x"], x)
    np.testing.assert_array_equal(result["y"], y)
    assert result["predicted"].shape == (x.size, 2)
    assert result["score"].shape == result["radius"].shape == (x.size, 2)
    assert result["supported_mask"][spikes].all()


def test_exact_affine_field_has_no_candidates(plane):
    x, y, z = plane
    result = despike_spatial(x, y, z, action="replace")
    assert not result["candidate_mask"].any()
    np.testing.assert_array_equal(result["anomaly"], z)


def test_broad_gaussian_anomalies_are_not_flattened():
    x, y = np.meshgrid(np.arange(-16., 17.), np.arange(-16., 17.))
    x, y = x.ravel(), y.ravel()
    z = (10*np.exp(-((x+3)**2+(y-2)**2)/(2*7**2))
         -4*np.exp(-((x-9)**2+(y+8)**2)/(2*8**2))+.07*x-.12*y)
    result = despike_spatial(x, y, z, action="replace")
    assert not result["outlier_mask"].any()
    np.testing.assert_array_equal(result["anomaly"], z)


def test_default_flag_and_remove_keep_original_row_mapping(plane):
    x, y, truth = plane
    z = truth.copy()
    z[220] += 20.0
    flagged = despike_spatial(x, y, z)
    removed = despike_spatial(x, y, z, action="remove")
    assert flagged["outlier_mask"][220]
    assert not flagged["changed_mask"].any()
    assert flagged["keep_mask"].all()
    np.testing.assert_array_equal(flagged["anomaly"], z)
    assert not removed["keep_mask"][220]
    assert removed["changed_mask"][220]
    expected = np.delete(np.arange(z.size), 220)
    np.testing.assert_array_equal(removed["input_indices"], expected)
    np.testing.assert_array_equal(removed["x"], x[expected])
    np.testing.assert_array_equal(removed["anomaly"], z[expected])
    assert removed["candidate_mask"].shape == z.shape


def test_adjacent_candidates_are_flagged_but_not_edited(plane):
    x, y, z = plane
    z = z.copy()
    z[[220, 221]] += [20.0, 18.0]
    result = despike_spatial(x, y, z, action="replace")
    assert result["candidate_mask"][[220, 221]].all()
    assert result["cluster_mask"][[220, 221]].all()
    assert not result["outlier_mask"][[220, 221]].any()
    assert (result["reason"][[220, 221]] == "candidate_cluster").all()
    np.testing.assert_array_equal(result["anomaly"], z)


def test_regular_grid_permutation_does_not_change_results(plane):
    x, y, truth = plane
    z = truth.copy()
    z[[8*21+8, 13*21+14]] += [20.0, -17.0]
    original = despike_spatial(x, y, z, action="replace")
    permutation = np.random.default_rng(42).permutation(z.size)
    inverse = np.argsort(permutation)
    shuffled = despike_spatial(x[permutation], y[permutation], z[permutation],
                                action="replace")
    for key in ("candidate_mask", "outlier_mask", "supported_mask", "reason",
                "anomaly", "predicted", "score", "radius", "neighbor_count"):
        np.testing.assert_array_equal(original[key], shuffled[key][inverse])


def test_sign_flip_and_coordinate_value_offsets(plane):
    x, y, truth = plane
    z = truth.copy()
    z[220] += 20.0
    original = despike_spatial(x, y, z, action="replace")
    negative = despike_spatial(x, y, -z, action="replace")
    shifted = despike_spatial(x+1e6, y-2e6, z+1e4, action="replace")
    np.testing.assert_array_equal(original["outlier_mask"], negative["outlier_mask"])
    np.testing.assert_array_equal(original["candidate_mask"], shifted["candidate_mask"])
    np.testing.assert_array_equal(original["outlier_mask"], shifted["outlier_mask"])
    np.testing.assert_allclose(original["anomaly"], -negative["anomaly"], atol=1e-10)
    np.testing.assert_allclose(original["anomaly"], shifted["anomaly"]-1e4, atol=1e-9)


def test_finite_radius_and_physical_thresholds_guard_changes(plane):
    x, y, truth = plane
    z = truth.copy()
    z[220] += 20.0
    too_small = despike_spatial(x, y, z, radius=3.0, action="replace")
    assert not too_small["supported_mask"].any()
    np.testing.assert_array_equal(too_small["anomaly"], z)
    floor = despike_spatial(x, y, z, noise_floor=20.0, action="replace")
    deviation = despike_spatial(x, y, z, min_deviation=25.0, action="replace")
    assert not floor["candidate_mask"].any()
    assert not deviation["candidate_mask"].any()
    default = despike_spatial(x, y, z)
    assert default["parameters"]["effective_radius"] == 8.0
    explicit = despike_spatial(x, y, z, radius=8.0)
    np.testing.assert_array_equal(default["outlier_mask"], explicit["outlier_mask"])


def test_protected_candidate_is_never_changed(plane):
    x, y, z = plane
    z = z.copy()
    z[220] += 20.0
    protected = np.zeros(z.size, bool)
    protected[220] = True
    result = despike_spatial(x, y, z, protected_mask=protected, action="replace")
    assert result["candidate_mask"][220]
    assert not result["outlier_mask"][220]
    assert result["reason"][220] == "protected"
    np.testing.assert_array_equal(result["anomaly"], z)


def test_duplicates_nonfinite_rows_and_boundary_are_not_corrected(plane):
    x, y, z = (a.copy() for a in plane)
    edge = 10*21
    z[edge] += 100.0
    z[80] = np.nan
    x[90] = np.nan
    # Conflicting observations at one XY are both excluded, never collapsed.
    x = np.r_[x, x[220]]
    y = np.r_[y, y[220]]
    z = np.r_[z, z[220]+100.0]
    result = despike_spatial(x, y, z, action="replace")
    assert result["duplicate_mask"][[220, z.size-1]].all()
    assert not result["outlier_mask"][[edge, 80, 90, 220, z.size-1]].any()
    assert result["reason"][80] == "nonfinite_anomaly"
    assert result["reason"][90] == "nonfinite_coordinates"
    assert result["reason"][220] == "duplicate_xy"
    assert not result["supported_mask"][edge]
    np.testing.assert_equal(result["anomaly"][[edge, 80, 90, 220, z.size-1]],
                            z[[edge, 80, 90, 220, z.size-1]])


def test_line_sparse_points_and_empty_input_are_safe(plane):
    x = np.arange(80.)
    z = np.sin(x/10)
    z[40] += 100
    line = despike_spatial(x, np.zeros(80), z, action="replace")
    assert not line["supported_mask"].any()
    np.testing.assert_array_equal(line["anomaly"], z)
    gx, gy, values = plane
    isolated = despike_spatial(np.r_[gx, 1000.], np.r_[gy, 1000.],
                               np.r_[values, 100.], action="replace")
    assert not isolated["supported_mask"][-1]
    assert isolated["reason"][-1] == "insufficient_neighbors"
    assert isolated["anomaly"][-1] == 100.
    empty = despike_spatial([], [], [], action="remove")
    assert empty["anomaly"].shape == (0,)
    assert empty["score"].shape == (0, 2)


@pytest.mark.parametrize("kwargs", [
    {"action":"smooth"}, {"radius":0}, {"radius":np.inf},
    {"threshold":0}, {"noise_floor":-1}, {"min_deviation":np.nan},
    {"isolation_factor":0}, {"neighbors":(6,48)},
    {"neighbors":(24,24)}, {"neighbors":(24,48.5)},
    {"protected_mask":[1,0,0]},
])
def test_invalid_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        despike_spatial([0.,1.,2.], [0.,1.,2.], [1.,2.,3.], **kwargs)


def test_mismatched_shapes_rejected():
    with pytest.raises(ValueError):
        despike_spatial([0.,1.], [0.], [1.,2.])
    with pytest.raises(ValueError):
        despike_spatial([[0.,1.]], [[0.,1.]], [[1.,2.]])


def test_public_api_exports_same_numerical_function():
    # Check the public export without loading unrelated legacy GIS imports.
    import ast
    from pathlib import Path
    path = Path(__file__).resolve().parents[1]/"relgravpy/grav_processing.py"
    parsed = ast.parse(path.read_text(encoding="utf-8"))
    export = [node for node in parsed.body if isinstance(node, ast.ImportFrom)
              and node.module == "_spatial_despike"
              and any(alias.name == "despike_spatial" for alias in node.names)]
    assert len(export) == 1
    namespace = {"__package__": "relgravpy"}
    exec(compile(ast.Module(body=export, type_ignores=[]), str(path), "exec"), namespace)
    assert namespace["despike_spatial"] is despike_spatial
