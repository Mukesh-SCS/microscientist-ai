import numpy as np

from microscientist_core.coordinates import GridSpec
from microscientist_core.registration import masked_pearson, nominal_stage_placement


def test_nominal_identity():
    g = GridSpec((32, 32), 0.0, 0.0, 3.2, 3.2)
    img = np.random.default_rng(0).normal(size=(32, 32))
    out = nominal_stage_placement(img, g, g)
    assert out["n_valid"] == 32 * 32
    assert masked_pearson(out["sampled"], img, out["valid"]) > 0.99
