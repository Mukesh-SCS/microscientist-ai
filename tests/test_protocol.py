import json
from pathlib import Path

from microscientist_core.protocol import (
    default_protocol,
    sha256_bytes,
    verify_freeze_hash,
    window_contained,
    window_side_px,
    write_protocol_freeze,
)


def test_window_sides():
    assert window_side_px((1000, 1000)) == 50
    assert window_side_px((4000, 4000)) == 200
    assert window_side_px((20, 20)) == 32


def test_half_open_window_and_split():
    assert window_contained(100, 100, 50, (0, 400), (1000, 1000))
    assert not window_contained(10, 100, 50, (0, 400), (1000, 1000))  # top overflow
    assert not window_contained(390, 100, 50, (0, 400), (1000, 1000))  # crosses 400


def test_freeze_hash_stable(tmp_path: Path):
    path = tmp_path / "protocol_freeze.json"
    info = write_protocol_freeze(path, overwrite=True)
    assert info["created"]
    assert verify_freeze_hash(path)
    # tamper
    obj = json.loads(path.read_text())
    obj["seed"] = 0
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    assert not verify_freeze_hash(path)


def test_existing_repo_freeze():
    assert verify_freeze_hash()
