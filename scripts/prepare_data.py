"""Command-line entry point for data preparation (task T01).

Usage (from the repo root):
    python scripts/prepare_data.py download       # sources + data/manifest/sources.json
    python scripts/prepare_data.py door-suggest   # motion plot + contact sheets + suggested frames
    python scripts/prepare_data.py door-build     # data/clips/test_door_silent.mp4
    python scripts/prepare_data.py assets         # cut the 4 sound assets
    python scripts/prepare_data.py clips          # the 29 clips + clips.csv + events.csv
    python scripts/prepare_data.py queries        # queries.csv
    python scripts/prepare_data.py verify         # ffprobe check + waveform overview
    python scripts/prepare_data.py all            # download -> door-build -> assets -> clips -> queries -> verify

All logic lives in vms/data_prep.py; this file only wires the steps together.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Make `import vms` work when the script is run as `python scripts/prepare_data.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from vms import data_prep  # noqa: E402

# Clips shown in the waveform overview figure.
OVERVIEW_CLIPS = ["val_bark_A_two", "test_gun_B_doc_overlap",
                  "test_gun_B_doc_wrongtime", "test_door_silent"]


def step_download(root: str) -> list[str]:
    """Download the sources and write sources.json. Returns the missing files."""
    paths = data_prep.data_paths(root)
    missing = data_prep.download_sources(paths["raw"])
    data_prep.fetch_license_info(os.path.join(paths["manifest"], "sources.json"))
    return missing


def require_annotation(root: str) -> dict:
    """Load the door annotation or stop with a clear message."""
    ann = data_prep.load_door_annotation(root)
    if ann is None:
        raise SystemExit("No door annotation found (data/annotations/door_source.json or "
                         "data/work/door_source.json). Run notebook 01 first.")
    return ann


def step_door_build(root: str) -> None:
    path = data_prep.build_door_clip(root, require_annotation(root))
    print(f"Wrote {path}")


def step_assets(root: str) -> None:
    paths = data_prep.data_paths(root)
    info = data_prep.build_assets(paths["raw"], paths["assets"], paths["manifest"], paths["work"])
    print(json.dumps(info, indent=2))


def step_clips(root: str) -> None:
    require_annotation(root)
    data_prep.build_clips(root)


def step_queries(root: str) -> None:
    manifest = data_prep.data_paths(root)["manifest"]
    clips = pd.read_csv(os.path.join(manifest, "clips.csv"), keep_default_na=False)
    events = pd.read_csv(os.path.join(manifest, "events.csv"), keep_default_na=False)
    queries = data_prep.generate_queries(clips, events)
    queries.to_csv(os.path.join(manifest, "queries.csv"), index=False)
    print(queries.groupby(["split", "qtype"]).size().to_string())


def step_verify(root: str) -> None:
    work = data_prep.data_paths(root)["work"]
    os.makedirs(work, exist_ok=True)
    table = data_prep.verify_clips(root)
    table.to_csv(os.path.join(work, "verify.csv"), index=False)
    print(table.to_string(index=False))
    data_prep.save_waveform_overview(root, OVERVIEW_CLIPS, os.path.join(work, "waveforms.png"))


def step_all(root: str) -> None:
    """Full pipeline. Works in a fresh runtime: it downloads the sources first."""
    missing = step_download(root)
    if missing:
        raise SystemExit("Stopping: these source files are missing: " + ", ".join(missing)
                         + ". Upload them into data/raw/ (see the messages above) and run again.")
    require_annotation(root)
    step_door_build(root)
    step_assets(root)
    step_clips(root)
    step_queries(root)
    step_verify(root)


STEPS = {
    "download": step_download,
    "door-suggest": lambda root: data_prep.run_door_suggest(root),
    "door-build": step_door_build,
    "assets": step_assets,
    "clips": step_clips,
    "queries": step_queries,
    "verify": step_verify,
    "all": step_all,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Video Moment Search data preparation")
    parser.add_argument("command", choices=list(STEPS))
    parser.add_argument("--root", default=".", help="repo root (default: current folder)")
    args = parser.parse_args(argv)
    STEPS[args.command](args.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
