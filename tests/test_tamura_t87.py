"""Regression and physical consistency tests for the dependency-free T87 tide."""
from datetime import datetime, timezone, timedelta
import numpy as np
import pytest
from relgravpy.et_tools import tamura87
from relgravpy.et_tools import _catalogue, _legendre, _terrestrial_minus_utc


def test_catalogue_complete():
    args, degree, coeffs = _catalogue()
    assert args.shape == (1200, 11)
    assert degree.shape == (1200,)
    assert coeffs.shape == (1200, 5)
    assert set(degree).issubset(set(range(2, 7)))
    assert np.all(np.isfinite(coeffs))


def test_legendre_grs80_normalization():
    theta = np.deg2rad(30)
    assert _legendre(2,0,theta) == pytest.approx(1.39754248593737, abs=1e-12)
    assert _legendre(2,1,theta) == pytest.approx(1.67705098312484, abs=1e-12)
    assert _legendre(2,2,theta) == pytest.approx(0.48412291827593, abs=1e-12)


def test_utc_leap_seconds():
    assert _terrestrial_minus_utc(np.array(["2016-12-31", "2017-01-01"],
                                            dtype="datetime64[ns]")).tolist() == [68.184, 69.184]


def test_single_and_range():
    at = "2026-10-21T00:00:00"
    one = tamura87(45.5,10.2,150,DateTime=at)
    times, result = tamura87(
        45.5,10.2,150,start=at,end="2026-10-21T23:00:00",step=3600)
    assert len(times) == result.size == 24
    assert result[0] == pytest.approx(one, abs=1e-10)
    assert np.all(np.isfinite(result))
    assert np.ptp(result) > 0.001
    assert np.max(np.abs(result)) < 1.0  # mGal; physical tide scale


def test_units_and_correction():
    kwargs = dict(lat=45.5,lon=10.2,z=150,DateTime="2026-10-21T12:00:00")
    nm = tamura87(**kwargs,unit="nm/s2")
    micro = tamura87(**kwargs,unit="uGal")
    milli = tamura87(**kwargs,unit="mGal")
    assert nm == pytest.approx(10*micro,rel=1e-12)
    assert micro == pytest.approx(1000*milli,rel=1e-12)
    assert tamura87(**kwargs,correction=True)==pytest.approx(-milli)


def test_wavegroup_identity_and_factor():
    kwargs = dict(lat=45.5,lon=10.2,z=150,DateTime="2026-10-21T12:00:00")
    ungrouped=tamura87(**kwargs,delta=1.16)
    grouped=tamura87(**kwargs,wavegroups=[[0.,10.,1.16,0.]])
    assert grouped == pytest.approx(ungrouped,abs=1e-10)
    rigid=tamura87(**kwargs,delta=1.0)
    assert ungrouped == pytest.approx(1.16*rigid,abs=1e-10)


def test_utc_timezone_and_vectorization():
    utc=datetime(2026,10,21,10,tzinfo=timezone.utc)
    local=datetime(2026,10,21,12,tzinfo=timezone(timedelta(hours=2)))
    a=tamura87(45.5,10.2,150,DateTime=utc)
    b=tamura87(45.5,10.2,150,DateTime=local)
    assert a==pytest.approx(b,abs=1e-12)
    many=tamura87([45.5,46.0],[10.2,11.0],150,DateTime=[utc,utc])
    assert many.shape==(2,)
    assert many[0] == pytest.approx(a,abs=1e-12)


@pytest.mark.parametrize("kwargs",[
    {"DateTime":"1971-12-31"},
    {"DateTime":"2026-10-21","delta":0},
    {"DateTime":"2026-10-21","unit":"gal"},
    {"DateTime":"2026-10-21","wavegroups":[[0,2,1,0],[1,3,1,0]]},
])
def test_reject_invalid(kwargs):
    with pytest.raises(ValueError):
        tamura87(45.5,10.2,0,**kwargs)


def test_manual_wdd_preset():
    kwargs=dict(lat=50.6092,lon=6.0067,z=100,DateTime="2017-01-01T12:00:00")
    tide=tamura87(**kwargs,wavegroups="wdd",unit="uGal")
    assert np.isfinite(tide)
    assert abs(tide)<500
    with pytest.raises(ValueError):
        tamura87(**kwargs,wavegroups="invalid-preset")


def test_wdd_preset_includes_k1(monkeypatch):
    """Regression: major K1 band must not be discarded by the WDD preset."""
    import relgravpy.et_tools as t87

    args, degree, coefficients = t87._catalogue()
    # Test only the K1 constituent at about 1.002738 cycles per day.
    k1 = np.abs(coefficients[:, 0] / 15. - 1.00273791) < 1.e-5
    assert np.any(k1)
    monkeypatch.setattr(t87, "_catalogue",
                        lambda: (args[k1], degree[k1], coefficients[k1]))
    _, prediction = t87.tamura87(
        lat=45, lon=7, z=0,
        start="2026-10-20T00:00:00",
        end="2026-10-20T23:00:00",
        step=3600,
        wavegroups="wdd",
        unit="mGal")
    assert np.all(np.isfinite(prediction))
    assert np.ptp(prediction) > 0.02  # K1 spans tens of microGal.
