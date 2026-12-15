"""Optional real-data integration tests — skipped when packages are absent."""
from __future__ import annotations

import numpy as np
import pytest

from microscientist_core import config
from microscientist_core.loader import crop_rows, load_channel


def _brass_se():
    try:
        return (
            config.package_root("brass")
            / "data"
            / "Brass"
            / "SEM_BSD_AFM"
            / "sem_secondary_electron.tif"
        )
    except FileNotFoundError:
        return None


@pytest.mark.integration
def test_brass_se_header_and_crop():
    path = _brass_se()
    if path is None or not path.exists():
        pytest.skip("FusionScope brass package not mounted")
    ch = load_channel(path, "survey_se")
    assert ch.array.shape == (1000, 1000)
    crop = crop_rows(ch, 0, 400)
    assert crop.array.shape == (400, 1000)


@pytest.mark.integration
def test_spectral_cube_not_spatial_energy():
    try:
        path = (
            config.package_root("brass")
            / "data"
            / "Brass"
            / "EDS"
            / "eds_spectral_cube_counts.npy"
        )
    except FileNotFoundError:
        pytest.skip("brass package missing")
    if not path.exists():
        pytest.skip("EDS cube missing")
    arr = np.load(path, mmap_mode="r")
    assert arr.ndim == 3
    assert arr.shape[2] == 2048
