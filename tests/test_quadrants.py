import numpy as np
import pytest

from microscientist_core.quadrants import quadrant_maps, score_orientations


def test_invalid_sum():
    z = np.zeros((32, 32))
    out = quadrant_maps(z, z, z, z)
    assert not out["valid"].any()


def test_missing_shape():
    with pytest.raises(ValueError):
        quadrant_maps(np.ones((8, 8)), np.ones((8, 7)), np.ones((8, 8)), np.ones((8, 8)))


def test_orientation_ambiguity_on_noise():
    rng = np.random.default_rng(0)
    gx = rng.normal(size=(64, 64))
    gy = rng.normal(size=(64, 64))
    afx = rng.normal(size=(64, 64))
    afy = rng.normal(size=(64, 64))
    mask = np.ones((64, 64), dtype=bool)
    rows = score_orientations(gx, gy, afx, afy, mask)
    assert len(rows) == 8
    assert abs(rows[0]["score"]) < 0.3


def test_known_orientation():
    yy, xx = np.mgrid[:64, :64]
    afx = xx.astype(float)
    afy = yy.astype(float)
    # Construct quadrants so gx ~ afx direction under identity formula
    # gx = ((NE+SE)-(NW+SW))/sum ; use NE=SE=xx+10, NW=SW=10
    ne = xx + 20
    se = xx + 20
    nw = np.full_like(xx, 20, dtype=float)
    sw = np.full_like(xx, 20, dtype=float)
    out = quadrant_maps(ne, nw, se, sw)
    rows = score_orientations(out["gx"], out["gy"] * 0.0 + afy * 0.0, afx, afy * 0.0 + 1.0, np.ones_like(xx, dtype=bool))
    # gx should correlate with afx
    assert any(r["name"] == "identity" and r["corr_x"] > 0.9 for r in rows)
