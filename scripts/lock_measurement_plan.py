#!/usr/bin/env python3
"""Lock prospective targets before opening held-out AFM/EDS for scoring."""
from __future__ import annotations

import json
from pathlib import Path

from microscientist_core.config import PROJECT_ROOT
from microscientist_core.prospective import write_prospective_outputs
from microscientist_core.protocol import verify_freeze_hash


def main() -> None:
    assert verify_freeze_hash(), "protocol freeze verification failed"
    freeze = PROJECT_ROOT / "splits" / "parameter_freeze_v1.json"
    if not freeze.is_file():
        raise SystemExit("parameter_freeze_v1.json missing — write freeze before prospective lock")
    out = PROJECT_ROOT / "experiments" / "measurement_planning" / "prospective"
    hashes = write_prospective_outputs(out)
    print(json.dumps({"prospective_dir": str(out), "hashes": hashes}, indent=2))


if __name__ == "__main__":
    main()
