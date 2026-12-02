"""Evaluate both methods on the test split with the frozen settings (task T06).

Usage (from the repo root, on a GPU runtime):
    python scripts/evaluate.py --root . --out results
"""

from __future__ import annotations

import argparse
import os
import sys

# Make `import vms` work when the script is run as `python scripts/evaluate.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vms.config import load_config  # noqa: E402
from vms.evaluate import evaluate, write_results  # noqa: E402
from vms.indexer import Indexer  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate on the test split with frozen settings")
    parser.add_argument("--root", default=".", help="repo root (default: current folder)")
    parser.add_argument("--out", default="results")
    parser.add_argument("--cache-dir", default="/content/vms_cache", help="index cache folder")
    args = parser.parse_args(argv)

    calibration = os.path.join(args.root, "configs", "calibration.json")
    if not os.path.exists(calibration):
        raise SystemExit("configs/calibration.json is missing. Run notebook 03 (or "
                         "`python scripts/calibrate.py --root .`) and have the planner commit the file first.")
    cfg = load_config(os.path.join(args.root, "configs", "config.yaml"), calibration)
    indexer = Indexer(cfg, cache_dir=args.cache_dir)
    indexer.load_models()  # load before timing starts, so clip timings do not include the model download
    frames = evaluate(args.root, indexer, cfg)
    out = args.out if os.path.isabs(args.out) else os.path.join(args.root, args.out)
    write_results(frames, out)
    print(frames["headline"].to_string(index=False))
    print(frames["metrics"].to_string(index=False))
    print(f"\nWrote {out}/ (summary.md, CSVs, figures, results.zip)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
