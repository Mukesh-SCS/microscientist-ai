from pathlib import Path

import pytest

from microscientist_core.access_control import AccessDenied, assert_allowed_paths, is_forbidden_name


def test_forbid_afm_and_eds_names():
    assert is_forbidden_name(Path("afm_height_trace.tif"))
    assert is_forbidden_name(Path("eds_Cu_element_map.tif"))
    assert is_forbidden_name(Path("fire_stiffness_trace.tif"))
    assert is_forbidden_name(Path("height_shape_from_shading_raw.tif"))


def test_allow_se_and_bsd_quadrants():
    assert not is_forbidden_name(Path("sem_secondary_electron.tif"))
    assert not is_forbidden_name(Path("bsd_SE.tif"))  # southeast quadrant ≠ SE image
    assert not is_forbidden_name(Path("bsd_ne_broad.tif"))


def test_symlink_rejected(tmp_path: Path):
    real = tmp_path / "sem_secondary_electron.tif"
    real.write_bytes(b"abc")
    link = tmp_path / "alias.tif"
    link.symlink_to(real)
    with pytest.raises(AccessDenied):
        assert_allowed_paths([link], [tmp_path])


def test_outside_root_rejected(tmp_path: Path):
    other = tmp_path / "other"
    other.mkdir()
    f = other / "sem_secondary_electron.tif"
    f.write_bytes(b"x")
    allow = tmp_path / "allow"
    allow.mkdir()
    with pytest.raises(AccessDenied):
        assert_allowed_paths([f], [allow])
