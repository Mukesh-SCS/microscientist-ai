# Loader report (Day 1)

## Dataset roots

See `dataset_paths.json`. Transferred packages are used; no `data/raw/` re-extract.

| Material | Package root | Open files inventoried |
| --- | --- | --- |
| brass | `.../FusionScope_Hackathon_Brass_Dataset_20261202/FusionScope_Hackathon_Brass_Dataset_20261202` | 96 |
| polymer | `.../FusionScope_Hackathon_Polymer_Dataset_20261202/FusionScope_Hackathon_Polymer_Dataset_20261202` | 123 |
| wire | `.../Wire_Dataset` | 44 |
| **Total** | | **263** |

## Integrity

| Check | Result |
| --- | --- |
| Archive bytes | 705527304 (match) |
| Archive SHA-256 | `a7d002b980aff8901a7e37839103cdb82cb6049bf1d7ddb40589baba1d6ae91c` |
| Outer ZIP CRC | OK |
| Inner brass/polymer/wire CRC | OK |
| Open-file size match vs archive | brass 94, polymer 122, wire 42 (`.fsexp` skipped) |
| Missing open files | 0 |
| Size mismatches | 0 |

Details: `dataset_integrity.json`.

## Channel inventory

Full table: `dataset_inventory.csv` and `channels.json`.

Roles assigned without guessing missing metadata. Southeast BSD (`bsd_SE` / `bsd_se`) is classified as `bsd_quadrant`, not secondary electron. Spectral cubes keep energy as a non-spatial axis.

## Protocol freeze

- File: `splits/protocol_freeze.json`
- SHA-256: `13e42159236fd9223dc4cea5f895d9645cc5b59e1995a18e75f986c7f136dad8`
- Written and verified **before** development-pixel analysis.
