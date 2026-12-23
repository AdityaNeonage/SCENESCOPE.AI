from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2

from run_inference import content_hash, file_key


SCENE_TYPES = {
    "real_flame", "static_picture", "printed_photo", "screen_replay",
    "lookalike_nonfire", "public_real_fire",
}
FEATURE_FIELDS = [
    "manifest_row", "manifest_sha256", "clip_path", "clip_sha256", "model_sha256",
    "scene_type", "pair_id", "split", "ambient", "duration_s", "center_s",
    "roi_source", "roi_detection_index", "episode_peak_time_s", "roi_x1", "roi_y1", "roi_x2", "roi_y2", "frames_used", "effective_fps",
    "roi_area_px", "roi_area_fraction", "saturation_fraction", "exposure_global_mean_std",
    "exposure_global_mean_drift", "flicker_ratio", "flicker_roi_std", "flicker_background_std",
    "flicker_testable", "nonrigid_residual_ratio", "nonrigid_roi_residual",
    "nonrigid_background_residual", "nonrigid_testable", "light_coupling_0_5",
    "light_coupling_1", "light_coupling_2", "light_coupling_max", "light_coupling_power_ratio", "light_coupling_ring_noise_std",
    "light_coupling_testable", "shape_area_cv", "shape_mean_one_minus_iou",
    "shape_testable", "diagnostic_flicker", "diagnostic_residual", "diagnostic_coupling",
    "warnings",
]


def read_manifest(path: Path) -> tuple[list[dict[str, str]], str]:
    raw = path.read_bytes()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    return rows, hashlib.sha256(raw).hexdigest()


def validate_pair_splits(rows: list[dict[str, str]]) -> None:
    pair_splits: dict[str, set[str]] = {}
    for row_number, row in enumerate(rows, start=2):
        split = (row.get("split") or "").strip()
        if split and split not in {"calibration", "test"}:
            raise ValueError(f"Manifest row {row_number}: split must be calibration or test.")
        pair_id = (row.get("pair_id") or "").strip()
        if pair_id and split:
            pair_splits.setdefault(pair_id, set()).add(split)
    crossed = sorted(pair_id for pair_id, splits in pair_splits.items() if len(splits) > 1)
    if crossed:
        raise ValueError("Pair IDs must not cross calibration/test splits: " + ", ".join(crossed[:12]))


def parse_roi_json(raw: str, width: int, height: int) -> tuple[list[float] | None, str]:
    if not (raw or "").strip():
        return None, "detector_episode"
    value = json.loads(raw)
    if isinstance(value, dict):
        box = [float(value[key]) for key in ("x1", "y1", "x2", "y2")]
    elif isinstance(value, list) and len(value) == 4:
        box = [float(item) for item in value]
    else:
        raise ValueError("roi_json must be an object with x1,y1,x2,y2 or a four-value array.")
    if all(0 <= item <= 1 for item in box):
        box = [box[0] * width, box[1] * height, box[2] * width, box[3] * height]
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("roi_json must describe an ordered rectangle.")
    return box, "manifest_roi"


def cached_detections(cache_dir: Path, clip_text: str, clip_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cache_path = cache_dir / f"{file_key(clip_text)}.json"
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing inference cache for {clip_text}; run run_inference.py first.")
    record = json.loads(cache_path.read_text(encoding="utf-8"))
    if record.get("clip_sha256") and record["clip_sha256"] != content_hash(clip_path):
        raise ValueError(f"Inference cache for {clip_text} is stale; rerun run_inference.py.")
    return record, list(record.get("raw_detections", []))


def read_features(path: Path) -> dict[int, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    result: dict[int, dict[str, str]] = {}
    for row in rows:
        if row.get("manifest_row"):
            result[int(row["manifest_row"])] = row
    return result


def normalized_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def write_feature_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FEATURE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FEATURE_FIELDS})
