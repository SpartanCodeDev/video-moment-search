"""Run calibration on the validation split and write configs/calibration.json (task T05).

Usage (from the repo root, on a GPU runtime):
    python scripts/calibrate.py --root . --out configs/calibration.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Make `import vms` work when the script is run as `python scripts/calibrate.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vms.calibrate import calibrate  # noqa: E402
from vms.indexer import Indexer  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate thresholds on the val split")
    parser.add_argument("--root", default=".", help="repo root (default: current folder)")
    parser.add_argument("--out", default="configs/calibration.json")
    parser.add_argument("--cache-dir", default="/content/vms_cache", help="index cache folder")
    args = parser.parse_args(argv)

    result = calibrate(args.root, lambda cfg: Indexer(cfg, cache_dir=args.cache_dir), args.out)
    print("\nThreshold search (top 10):")
    print(result["threshold_top10"].to_string(index=False))
    print("\nVal metrics:")
    print(result["val_metrics"].T.to_string())
    print(f"\nWrote {result['path']}:")
    print(json.dumps({k: v for k, v in result["calibration"].items() if k != "val_summary"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
