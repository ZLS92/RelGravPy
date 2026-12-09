"""Independent checks of the selective, object-based spatial filter.

These tests exercise geometric selection and numerical invariants. They do not
claim that a morphology-defined feature is a uniquely separable gravity source.
"""
import ast
from pathlib import Path

import numpy as np
import pytest

from relgravpy._spatial_filter import spatial_classifier, spatial_filter


def gaussian(xx, yy, cx, cy, sx, sy=None):
    sy = sx if sy is None else sy
    return np.exp(-0.5 * (((xx-cx)/sx)**2 + ((yy-cy)/sy)**2))


@pytest.fixture(scope="module")
def paired_field():
    """Two small extrema plus stronger broad positive/negative parents."""
    x = np.arange(-40_000., 40_001., 1_000.)
    y = x.copy()
    xx, yy = np.meshgrid(x, y)
    background = (12*gaussian(xx, yy, 18_000., 16_000., 8_000.)
                  -12*gaussian(xx, yy, 18_000., -16_000., 8_000.))
    z = (background + 5*gaussian(xx, yy, -15_000., 16_000., 2_000.)
         -5*gaussian(xx, yy, -15_000., -16_000., 2_000.))
    return x, y, z, background


def nearest_feature(classification, x, y, polarity):
    features = [f for f in classification["features"] if f["polarity"] == polarity]
    assert features, f"No {polarity} features classified"
    return min(features, key=lambda f: (f["x"]-x)**2+(f["y"]-y)**2)


def test_both_polarities_selected_and_exterior_exact(paired_field):
    x, y, z, background = paired_field
    before = z.copy()
    result = spatial_filter(x, y, z, max_radius=5_000., min_prominence=.1)
    for cy, polarity in [(16_000., "maxima"), (-16_000., "minima")]:
        feature = nearest_feature(result["classification"], -15_000., cy, polarity)
        assert feature["id"] in result["selected_ids"]
        assert 1_500. < feature["radius_m"] < 3_500.
        row, col = feature["row"], feature["col"]
        assert result["intervention_mask"][row, col]
        before_error = abs(z[row, col]-background[row, col])
        after_error = abs(result["anomaly"][row, col]-background[row, col])
        assert after_error < .5*before_error
    assert np.isfinite(result["anomaly"]).all()
    np.testing.assert_array_equal(result["anomaly"][~result["intervention_mask"]],
                                  z[~result["intervention_mask"]])
    np.testing.assert_array_equal(z, before)
    np.testing.assert_array_equal(result["correction"], result["anomaly"]-z)
    assert not np.any(result["modified_mask"] & ~result["intervention_mask"])


def test_broad_peak_is_not_clipped_by_small_high_level_areas():
    x = np.arange(-60_000., 60_001., 1_000.)
    y = np.arange(-40_000., 40_001., 1_000.)
    xx, yy = np.meshgrid(x, y)
    z = (20*gaussian(xx, yy, -25_000., 0., 10_000.)
         +10*gaussian(xx, yy, 25_000., 0., 8_000.))
    result = spatial_filter(x, y, z, max_radius=5_000.,
                            polarity="maxima", min_prominence=.1)
    broad = nearest_feature(result["classification"], 25_000., 0., "maxima")
    assert broad["radius_m"] > 5_000.
    assert broad["id"] not in result["selected_ids"]
    np.testing.assert_array_equal(result["anomaly"], z)


def test_missing_cells_and_invalid_domain_preserved(paired_field):
    x, y, z, _ = paired_field
    z = z.copy()
    z[:3, :4] = np.nan
    valid = np.ones(z.shape, bool)
    valid[-4:, -5:] = False
    before = z.copy()
    result = spatial_filter(x, y, z, max_radius=5_000.,
                            min_prominence=.1, valid_mask=valid)
    np.testing.assert_array_equal(np.isnan(result["anomaly"]), np.isnan(z))
    np.testing.assert_array_equal(result["anomaly"][~valid], z[~valid])
    assert not result["intervention_mask"][~valid].any()
    np.testing.assert_equal(z, before)


def test_boundary_truncated_feature_is_protected():
    x = np.arange(-40_000., 40_001., 1_000.)
    xx, yy = np.meshgrid(x, x)
    z = (10*gaussian(xx, yy, 0., 0., 8_000.)
         +5*gaussian(xx, yy, 38_000., 0., 2_000.))
    result = spatial_filter(x, x, z, max_radius=5_000.,
                            polarity="maxima", min_prominence=.1)
    edge = nearest_feature(result["classification"], 38_000., 0., "maxima")
    assert edge["boundary"] or edge["censored"]
    assert edge["id"] not in result["selected_ids"]
    assert result["anomaly"][edge["row"], edge["col"]] == z[edge["row"], edge["col"]]


def test_plateau_is_one_deterministic_feature():
    x = np.arange(35.)*1_000.
    z = np.zeros((35, 35))
    z[10:13, 10:13] = 10.
    z[25:28, 25:28] = 20.
    first = spatial_classifier(x, x, z, min_prominence=.1)
    second = spatial_classifier(x, x, z, min_prominence=.1)
    assert first["features"] == second["features"]
    target = [f for f in first["features"] if f["polarity"] == "maxima"
              and 10 <= f["row"] < 13 and 10 <= f["col"] < 13]
    assert len(target) == 1
    assert target[0]["area_m2"] == pytest.approx(9_000_000.)
    result = spatial_filter(x, x, z, max_radius=5_000.,
                            polarity="maxima", min_prominence=.1)
    assert target[0]["id"] in result["selected_ids"]
    np.testing.assert_allclose(result["anomaly"][10:13, 10:13], 0., atol=1e-8)


def test_underresolved_flag_does_not_silently_discard_isolated_spikes():
    x = np.arange(25.)*1_000.
    z = np.zeros((25, 25))
    z[7, 7] = 10.
    z[18, 18] = 20.
    result = spatial_filter(x, x, z, max_radius=5_000.,
                            polarity="maxima", min_prominence=.1)
    feature = nearest_feature(result["classification"], 7_000., 7_000., "maxima")
    assert feature["underresolved"]
    assert feature["id"] in result["selected_ids"]
    assert abs(result["anomaly"][7, 7]) < 1e-8


def test_affine_background_is_removed_only_for_diagnosis(paired_field):
    x, y, z, _ = paired_field
    xx, yy = np.meshgrid(x, y)
    plane = 80.+.0002*xx-.00015*yy
    first = spatial_filter(x, y, z, max_radius=5_000.,
                           detrend=True, min_prominence=.1)
    shifted = spatial_filter(x, y, z+plane, max_radius=5_000.,
                             detrend=True, min_prominence=.1)
    np.testing.assert_array_equal(first["intervention_mask"], shifted["intervention_mask"])
    np.testing.assert_allclose(first["correction"], shifted["correction"], atol=1e-8)
    np.testing.assert_array_equal(shifted["anomaly"][~shifted["intervention_mask"]],
                                  (z+plane)[~shifted["intervention_mask"]])


def test_sign_reversal_is_symmetric(paired_field):
    x, y, z, _ = paired_field
    positive = spatial_filter(x, y, z, max_radius=5_000., min_prominence=.1)
    negative = spatial_filter(x, y, -z, max_radius=5_000., min_prominence=.1)
    np.testing.assert_array_equal(positive["intervention_mask"], negative["intervention_mask"])
    np.testing.assert_allclose(positive["anomaly"], -negative["anomaly"], atol=1e-9)


def test_nonsquare_flattened_permutation_restores_input_layout():
    x = np.arange(-40_000., 40_001., 1_000.)
    y = np.arange(-45_000., 45_001., 1_500.)
    xx, yy = np.meshgrid(x, y)
    z = (12*gaussian(xx, yy, 18_000., 16_000., 8_000.)
         -12*gaussian(xx, yy, 18_000., -16_000., 8_000.)
         +5*gaussian(xx, yy, -15_000., 16_000., 2_000.)
         -5*gaussian(xx, yy, -15_000., -16_000., 2_000.))
    baseline = spatial_filter(x, y, z, max_radius=5_000., min_prominence=.1)
    permutation = np.random.default_rng(2026).permutation(z.size)
    inverse = np.argsort(permutation)
    reordered = spatial_filter(xx.ravel()[permutation], yy.ravel()[permutation],
                                z.ravel()[permutation], max_radius=5_000., min_prominence=.1)
    assert reordered["anomaly"].shape == (z.size,)
    for key in ("anomaly", "correction", "modified_mask", "intervention_mask"):
        np.testing.assert_array_equal(reordered[key][inverse].reshape(z.shape), baseline[key])
    np.testing.assert_array_equal(reordered["classification"]["x"], x)
    np.testing.assert_array_equal(reordered["classification"]["y"], y)


def test_polarity_selects_only_requested_extrema(paired_field):
    x, y, z, _ = paired_field
    result = spatial_filter(x, y, z, max_radius=5_000.,
                            polarity="maxima", min_prominence=.1)
    by_id = {f["id"]: f for f in result["classification"]["features"]}
    assert result["selected_ids"]
    assert all(by_id[i]["polarity"] == "maxima" for i in result["selected_ids"])


def test_elongated_feature_is_protected():
    x = np.arange(-50_000., 50_001., 1_000.)
    y = np.arange(-40_000., 40_001., 1_000.)
    xx, yy = np.meshgrid(x, y)
    z = (15*gaussian(xx, yy, 0., 20_000., 8_000.)
         +6*gaussian(xx, yy, 0., -15_000., 10_000., 1_000.))
    result = spatial_filter(x, y, z, max_radius=5_000.,
                            polarity="maxima", min_prominence=.1)
    narrow_ridge = nearest_feature(result["classification"], 0., -15_000., "maxima")
    assert narrow_ridge["radius_m"] < 5_000.
    assert narrow_ridge["elongation"] > 3.
    assert narrow_ridge["id"] not in result["selected_ids"]


@pytest.mark.parametrize("kwargs", [
    {"max_radius":0.}, {"max_radius":np.inf},
    {"max_radius":5_000., "polarity":"unknown"},
    {"max_radius":5_000., "tension":-1.},
])
def test_invalid_filter_parameters_rejected(kwargs):
    x = np.arange(8.)*1_000.
    with pytest.raises(ValueError):
        spatial_filter(x, x, np.zeros((8, 8)), **kwargs)


def test_irregular_grid_and_bad_shapes_rejected():
    x = np.arange(8.)*1_000.
    x[-1] += 100.
    with pytest.raises(ValueError):
        spatial_classifier(x, np.arange(8.)*1_000., np.zeros((8, 8)))
    with pytest.raises(ValueError):
        spatial_classifier(np.arange(8.), np.arange(7.), np.zeros((8, 8)))


def test_public_api_exports_numeric_functions():
    path = Path(__file__).resolve().parents[1]/"relgravpy/grav_processing.py"
    parsed = ast.parse(path.read_text(encoding="utf-8"))
    exports = [n for n in parsed.body if isinstance(n, ast.ImportFrom)
               and n.module == "_spatial_filter"]
    namespace = {"__package__":"relgravpy"}
    exec(compile(ast.Module(body=exports, type_ignores=[]), str(path), "exec"), namespace)
    assert namespace["spatial_classifier"] is spatial_classifier
    assert namespace["spatial_filter"] is spatial_filter
