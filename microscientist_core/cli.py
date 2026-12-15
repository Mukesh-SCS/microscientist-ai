"""CLI entry points for Day 1 foundation tasks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import config
from .inventory import inventory_package, write_inventory_csv
from .protocol import write_protocol_freeze, verify_freeze_hash, sha256_file
from .config import PROJECT_ROOT


def cmd_paths(_: argparse.Namespace) -> None:
    out = {
        "project_root": str(PROJECT_ROOT),
        "data_root": str(config.data_root()),
        "archive": str(config.archive_path()),
        "packages": {k: str(config.package_root(k)) for k in ("brass", "polymer", "wire")},
    }
    dest = PROJECT_ROOT / "runs" / "day1" / "dataset_paths.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def cmd_freeze(_: argparse.Namespace) -> None:
    info = write_protocol_freeze()
    print(json.dumps(info, indent=2))
    print("verify", verify_freeze_hash())


def cmd_inventory(_: argparse.Namespace) -> None:
    all_rows = []
    for material in ("brass", "polymer", "wire"):
        rows = inventory_package(material)
        all_rows.extend(rows)
        print(material, len(rows))
    dest = PROJECT_ROOT / "runs" / "day1"
    dest.mkdir(parents=True, exist_ok=True)
    write_inventory_csv(all_rows, dest / "dataset_inventory.csv")
    (dest / "channels.json").write_text(json.dumps(all_rows, indent=2) + "\n")
    print("wrote", dest / "dataset_inventory.csv", "n=", len(all_rows))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="microscientist_core")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("paths").set_defaults(func=cmd_paths)
    sub.add_parser("freeze").set_defaults(func=cmd_freeze)
    sub.add_parser("inventory").set_defaults(func=cmd_inventory)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
