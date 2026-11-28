import numpy as np
import pytest
from relgravpy import grav_processing as gp

@pytest.mark.parametrize("method", ["longman", "tamura87"])
def test_public_api(method):
    times = ["2026-10-21T00:00:00", "2026-10-21T03:00:00"]
    a = gp.earth_tides(45.5, 10.2, DateTime=times[0], method=method)
    assert isinstance(a, float)
    assert abs(a) < 1
    for dates in (times, np.array(times,dtype="datetime64[ns]")):
        values = gp.earth_tides(45.5, 10.2, DateTime=dates, method=method)
        assert values.shape == (2,)
        assert values[0] == pytest.approx(a)
        paired = gp.earth_tides([45.5,46.], [10.2,11.], DateTime=dates, method=method)
        assert paired[0] == pytest.approx(a)
        assert paired[1] == pytest.approx(gp.earth_tides(46.,11.,DateTime=times[1],method=method))
    sites = gp.earth_tides([45.5,46.], [10.2,11.], DateTime=times[0], method=method)
    assert sites.shape == (2,)
    assert gp.earth_tides(45.5,10.2,DateTime="2026-10-21T02:00:00+02:00",method=method) == pytest.approx(a)
    assert gp.earth_tides(45.5,10.2,DateTime=times[0],method=method,correction=True,unit="uGal") == pytest.approx(-1000*a)
    dates, values = gp.earth_tides(45.5,10.2,start=times[0],end=times[1],step=7200,method=method)
    assert dates.size == values.size == 2
    assert values[0] == pytest.approx(a)
    with pytest.raises(ValueError):
        gp.earth_tides([45.,46.,47.],10.,DateTime=times,method=method)
    with pytest.raises(ValueError):
        gp.earth_tides(45.,10.,DateTime="NaT",method=method)

def test_longman_components():
    from relgravpy.et_tools import longman1959
    dates = np.array(["2026-10-21T00:00:00", "2026-10-21T03:00:00"],dtype="datetime64[ns]")
    lunar, solar, total = longman1959(45.5,10.2,0.,dates)
    np.testing.assert_allclose(lunar+solar,total)
    np.testing.assert_allclose(total,gp.earth_tides(45.5,10.2,DateTime=dates))
