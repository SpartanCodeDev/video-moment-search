"""Load configs/config.yaml (+ optional calibration.json) into typed objects."""

from __future__ import annotations

import copy
import dataclasses
import json
import os
from dataclasses import dataclass

import yaml

# Top-level settings that calibration.json is allowed to change.
CALIBRATION_TOP_KEYS = ("clap_padding", "action_score_mode", "refine_sound_boundaries",
                        "baseline_threshold", "motion_gate", "silence_floor_db")
FLOAT_TOP_KEYS = ("baseline_threshold", "motion_gate", "silence_floor_db")


# Used when config.yaml has no free_text section (e.g. an older config file).
DEFAULT_FREE_TEXT = {
    "p_min": 0.5, "z_min": 2.0, "strong_p": 0.75, "strong_z": 3.0, "max_results": 10,
    "sound_background": ["silence", "people talking", "music", "background noise",
                         "wind blowing", "traffic", "a crowd of people"],
    "picture_background": ["a still scene where nothing happens", "people talking", "an empty room",
                           "a landscape", "text on a screen"],
}


@dataclass
class ClassConfig:
    """One vocabulary class (a sound or an action)."""
    label: str
    kind: str            # "sound" | "action"
    display: str
    aliases: list[str]
    prompts: list[str]
    norm_lo: float
    norm_hi: float
    threshold: float
    calibrated: bool = False


@dataclass
class AppConfig:
    """All settings of the system, flattened from config.yaml."""
    step: float
    audio_window: float
    video_window: float
    video_frames: int
    sample_rate: int
    clap_padding: str
    trim_silence: bool          # feed CLAP only the audible part of each window (PLAN §4.5)
    silence_floor_db: float     # 10-ms frames quieter than this count as silence
    motion_gate: float          # windows with less motion than this cannot contain an action
    clap_model: str
    xclip_model: str
    clap_batch_size: int
    xclip_batch_size: int
    action_score_mode: str
    refine_sound_boundaries: bool
    refine_db_below_peak: float
    refine_search_pad: float
    refine_floor_db: float
    envelope_frame: float
    baseline_threshold: float
    max_duration_s: float
    max_bytes: int
    connectors: list[str]
    example_query: str
    classes: dict[str, ClassConfig]
    diagnostics: dict
    free_text: dict             # free-text search settings (T21), see configs/config.yaml

    def sound_labels(self) -> list[str]:
        """Sound class labels in config order."""
        return [c.label for c in self.classes.values() if c.kind == "sound"]

    def action_labels(self) -> list[str]:
        """Action class labels in config order."""
        return [c.label for c in self.classes.values() if c.kind == "action"]


def _class_from_yaml(label: str, d: dict) -> ClassConfig:
    return ClassConfig(label=label, kind=d["kind"], display=d["display"],
                       aliases=[a.lower() for a in d["aliases"]], prompts=list(d["prompts"]),
                       norm_lo=float(d["norm"]["lo"]), norm_hi=float(d["norm"]["hi"]),
                       threshold=float(d["threshold"]))


def load_config(config_path: str = "configs/config.yaml",
                calibration_path: str | None = "configs/calibration.json") -> AppConfig:
    """Read the YAML config, then apply calibration.json if that file exists."""
    with open(config_path) as f:
        y = yaml.safe_load(f)
    cfg = AppConfig(
        step=float(y["grid"]["step"]),
        audio_window=float(y["grid"]["audio_window"]),
        video_window=float(y["grid"]["video_window"]),
        video_frames=int(y["grid"]["video_frames"]),
        sample_rate=int(y["audio"]["sample_rate"]),
        clap_padding=y["audio"]["clap_padding"],
        trim_silence=bool(y["audio"]["trim_silence"]),
        silence_floor_db=float(y["audio"]["silence_floor_db"]),
        motion_gate=float(y["video"]["motion_gate"]),
        clap_model=y["models"]["clap"],
        xclip_model=y["models"]["xclip"],
        clap_batch_size=int(y["models"]["clap_batch_size"]),
        xclip_batch_size=int(y["models"]["xclip_batch_size"]),
        action_score_mode=y["scoring"]["action_score_mode"],
        refine_sound_boundaries=bool(y["search"]["refine_sound_boundaries"]),
        refine_db_below_peak=float(y["search"]["refine_db_below_peak"]),
        refine_search_pad=float(y["search"]["refine_search_pad"]),
        refine_floor_db=float(y["search"]["refine_floor_db"]),
        envelope_frame=float(y["search"]["envelope_frame"]),
        baseline_threshold=float(y["search"]["baseline_threshold"]),
        max_duration_s=float(y["limits"]["max_duration_s"]),
        max_bytes=int(y["limits"]["max_bytes"]),
        connectors=list(y["limits"]["connectors"]),
        example_query=y["example_query"],
        classes={label: _class_from_yaml(label, d) for label, d in y["classes"].items()},
        diagnostics=y.get("diagnostics", {}) or {},
        free_text=dict(y.get("free_text") or DEFAULT_FREE_TEXT),
    )
    if calibration_path and os.path.exists(calibration_path):
        with open(calibration_path) as f:
            cfg = _apply_calibration(cfg, json.load(f))
    return cfg


def _apply_calibration(cfg: AppConfig, cal: dict) -> AppConfig:
    """Return a copy of cfg with the calibration values applied (PLAN §4.2)."""
    top = {k: cal[k] for k in CALIBRATION_TOP_KEYS if k in cal}
    for key in FLOAT_TOP_KEYS:
        if key in top:
            top[key] = float(top[key])
    cfg = with_overrides(cfg, **top)
    for label, c in cal.get("classes", {}).items():
        if label not in cfg.classes:
            raise ValueError(f"calibration.json mentions unknown class '{label}'")
        changes = {"calibrated": True}
        if "norm" in c:
            changes["norm_lo"] = float(c["norm"]["lo"])
            changes["norm_hi"] = float(c["norm"]["hi"])
        if "threshold" in c:
            changes["threshold"] = float(c["threshold"])
        if c.get("prompts"):
            changes["prompts"] = list(c["prompts"])
        cfg = with_class_overrides(cfg, label, **changes)
    return cfg


def with_overrides(cfg: AppConfig, **changes) -> AppConfig:
    """Copy of cfg with some top-level fields replaced (the original is not changed)."""
    return dataclasses.replace(copy.deepcopy(cfg), **changes)


def with_class_overrides(cfg: AppConfig, label: str, **changes) -> AppConfig:
    """Copy of cfg with some fields of one class replaced."""
    if label not in cfg.classes:
        raise ValueError(f"Unknown class '{label}'")
    new = copy.deepcopy(cfg)
    new.classes[label] = dataclasses.replace(new.classes[label], **changes)
    return new
