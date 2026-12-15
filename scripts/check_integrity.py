"""Compare transferred open files to nested archive members (CRC/size/sha)."""
from __future__ import annotations

import hashlib
import json
import struct
import zipfile
from pathlib import Path

from microscientist_core import config
from microscientist_core.protocol import sha256_file

ROOT = config.PROJECT_ROOT
OUT = config.REGISTRATION_DIR


def local_data_offset(zf_path: Path, header_offset: int) -> int:
    with zf_path.open("rb") as f:
        f.seek(header_offset)
        hdr = f.read(30)
        name_len, extra_len = struct.unpack("<HH", hdr[26:30])
        return header_offset + 30 + name_len + extra_len


def main() -> None:
    archive = config.archive_path()
    result = {
        "archive_path": str(archive),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256_file(archive),
        "expected_bytes": 705527304,
        "size_match": archive.stat().st_size == 705527304,
        "outer_crc_ok": None,
        "inner": {},
    }
    with zipfile.ZipFile(archive) as zf:
        bad = zf.testzip()
        result["outer_crc_ok"] = bad is None
        result["outer_bad_member"] = bad
        members = [i for i in zf.infolist() if i.filename.endswith(".zip")]
        # Map material to expected inner zip name
        mapping = {
            "brass": "FusionScope_Hackathon_Brass_Dataset_20261202.zip",
            "polymer": "FusionScope_Hackathon_Polymer_Dataset_20261202.zip",
            "wire": "FusionScope_Hackathon_Superconducting_Wire_Dataset_20261202_shortpaths.zip",
        }
        for material, zipname in mapping.items():
            info = next(i for i in members if i.filename == zipname)
            # Extract inner zip to temp ignored location only if needed — compare via ZipFile on sliced? 
            # Simpler: extract inner zip to experiments/registration/_inner_zips (gitignored via runs/)
            inner_dir = OUT / "_inner_zips"
            inner_dir.mkdir(parents=True, exist_ok=True)
            target = inner_dir / Path(zipname).name
            if not target.exists() or target.stat().st_size != info.file_size:
                with zf.open(info) as src, target.open("wb") as dst:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        dst.write(chunk)
            pkg = config.package_root(material)
            missing = []
            mismatched = []
            matched = 0
            with zipfile.ZipFile(target) as iz:
                inner_bad = iz.testzip()
                names = {i.filename: i for i in iz.infolist() if not i.is_dir()}
                # Local files relative to package root
                for path in pkg.rglob("*"):
                    if not path.is_file():
                        continue
                    if path.suffix.lower() == ".fsexp":
                        continue
                    # Find archive member ending with relative path
                    rel = path.relative_to(pkg).as_posix()
                    candidates = [n for n in names if n.endswith(rel)]
                    if not candidates:
                        # also try with package folder prefix stripped differently
                        missing.append(rel)
                        continue
                    # Prefer exact suffix match shortest
                    cand = sorted(candidates, key=len)[0]
                    zi = names[cand]
                    if zi.file_size != path.stat().st_size:
                        mismatched.append(
                            {
                                "rel": rel,
                                "local_bytes": path.stat().st_size,
                                "archive_bytes": zi.file_size,
                            }
                        )
                    else:
                        matched += 1
                result["inner"][material] = {
                    "inner_zip": zipname,
                    "inner_crc_ok": inner_bad is None,
                    "inner_bad_member": inner_bad,
                    "archive_members": len(names),
                    "matched_open_files": matched,
                    "missing_in_archive_or_unmatched": missing[:50],
                    "n_missing": len(missing),
                    "size_mismatches": mismatched[:50],
                    "n_size_mismatch": len(mismatched),
                    "package_root": str(pkg),
                }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dataset_integrity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("archive_bytes", "size_match", "outer_crc_ok", "archive_sha256")}, indent=2))
    for m, v in result["inner"].items():
        print(m, "crc", v["inner_crc_ok"], "matched", v["matched_open_files"], "missing", v["n_missing"], "mismatch", v["n_size_mismatch"])


if __name__ == "__main__":
    main()
