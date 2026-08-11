"""Create one fail-closed horizon view from frozen long artifacts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml

from murac.features.horizon_views import derive_horizon_view


def read_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(os.path.expandvars(path.read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise TypeError("horizon-view configuration must be a mapping")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    result = derive_horizon_view(read_config(args.config.resolve()))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
