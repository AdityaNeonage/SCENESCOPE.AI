from __future__ import annotations

import re
import sys
from pathlib import Path

import cv2
import numpy as np

from app.liveness import decide, load_calibration, measure_liveness

EVAL_DIR = Path(__file__).resolve().parents[2] / "eval"
sys.path.insert(0, str(EVAL_DIR))
from liveness_eval_utils import validate_pair_splits


def test_measure_liveness_plumbing_static_image_with_sensor_noise():
    rng = np.random.default_rng(21)
    base = np.full((80, 100, 3), 72, dtype=np.uint8)
    base[24:48, 38:62] = (15, 105, 220)
    frames = []
    for _ in range(24):
        noise = rng.integers(-1, 2, size=base.shape, dtype=np.int16)
        frames.append(np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8))

    progress = []
    measured = measure_liveness(frames, (38, 24, 62, 48), 24.0, progress=progress.append)
    assert measured["frames_used"] == 24
    assert measured["roi_area_px"] == 24 * 24
    assert measured["testable"]["flicker_ratio"] is True
    assert measured["testable"]["nonrigid_residual"] is True
    assert measured["features"]["flicker_ratio"] < 5
    assert 0.5 < measured["features"]["nonrigid_residual_ratio"] < 2.5
    assert progress == sorted(progress)
    assert progress[-1] == 1.0


def test_measure_liveness_plumbing_flickering_roi_and_synchronous_ring():
    frames = []
    for index in range(48):
        frame = np.full((120, 120, 3), 55, dtype=np.uint8)
        pulse = 45 if index % 4 < 2 else 0
        frame[42:78, 42:78] = (15, 75 + pulse, 145 + pulse)
        frame[32:88, 32:88] = (55 + pulse, 55 + pulse, 55 + pulse)
        frame[42:78, 42:78] = (15, 75 + pulse, 145 + pulse)
        offset = (index // 2) % 3
        frame[50 + offset:62 + offset, 50:62] = (0, 125 + pulse, 230)
        frames.append(frame)

    measured = measure_liveness(frames, (42, 42, 78, 78), 24.0)
    assert measured["testable"]["light_coupling"] is True
    assert measured["features"]["light_coupling"]["max_correlation"] is not None
    assert measured["features"]["light_coupling"]["max_correlation"] > 0.4
    assert measured["diagnostic_files"] == {}


def test_measure_liveness_plumbing_global_exposure_drift_is_removed_from_coupling():
    frames = []
    for value in np.linspace(30, 205, 24).astype(np.uint8):
        frames.append(np.full((80, 100, 3), int(value), dtype=np.uint8))
    measured = measure_liveness(frames, (35, 25, 55, 45), 12.0)
    assert measured["exposure_stability"]["global_mean_drift"] > 100
    assert measured["testable"]["light_coupling"] is False


def test_measure_liveness_plumbing_saturated_and_tiny_regions_are_not_testable():
    saturated_frames = [np.full((64, 64, 3), 255, dtype=np.uint8) for _ in range(10)]
    saturated = measure_liveness(saturated_frames, (16, 16, 40, 40), 10.0)
    tiny = measure_liveness(saturated_frames, (16, 16, 17, 17), 10.0)
    assert saturated["saturation_fraction"] == 1.0
    assert not any(saturated["testable"].values())
    assert tiny["roi_area_px"] == 1
    assert not any(tiny["testable"].values())


def test_decide_liveness_requires_calibration_and_uses_only_its_thresholds():
    features = {
        "frames_used": 30,
        "roi_area_px": 900,
        "testable": {"flicker_ratio": True, "nonrigid_residual": True, "light_coupling": True},
        "features": {
            "flicker_ratio": 0.1,
            "nonrigid_residual_ratio": 0.2,
            "light_coupling": {"max_correlation": 0.1, "power_ratio": 0.5, "ring_noise_std": 1.0},
        },
    }
    assert decide(features, None)["verdict"] == "not_calibrated"
    calibration = {
        "calibration_status": "calibrated",
        "quality_gates": {"min_frames": 10, "min_roi_area_px": 100, "min_light_power_ratio": 0.1, "min_ring_noise_std": 0.2},
        "demotion_thresholds": {"max_flicker_ratio": 0.2, "max_nonrigid_residual_ratio": 0.4, "max_light_coupling": 0.3},
        "positive_thresholds": {"min_flicker_ratio": 0.8, "min_nonrigid_residual_ratio": 1.2, "min_light_coupling": 0.7},
    }
    assert decide(features, calibration)["verdict"] == "static_picture"
    features["frames_used"] = 3
    assert decide(features, calibration)["verdict"] == "inconclusive"


def test_liveness_decision_wording_avoids_prohibited_claims():
    prohibited = re.compile(r"\breal\s+fire\b|\bconfirmed\b|\bsafe\b|\bno\s+fire\b", re.IGNORECASE)
    calibration = {
        "calibration_status": "calibrated",
        "quality_gates": {"min_frames": 2, "min_roi_area_px": 1, "min_light_power_ratio": 0, "min_ring_noise_std": 0},
        "demotion_thresholds": {"max_flicker_ratio": 0.2, "max_nonrigid_residual_ratio": 0.4, "max_light_coupling": 0.3},
        "positive_thresholds": {"min_flicker_ratio": 0.8, "min_nonrigid_residual_ratio": 1.2, "min_light_coupling": 0.7},
    }
    features = {
        "frames_used": 5, "roi_area_px": 80,
        "testable": {"flicker_ratio": True, "nonrigid_residual": True, "light_coupling": True},
        "features": {"flicker_ratio": 1.1, "nonrigid_residual_ratio": 1.5, "light_coupling": {"max_correlation": 0.8, "power_ratio": 0.5, "ring_noise_std": 1}},
    }
    decision = decide(features, calibration)
    assert decision["verdict"] == "live_motion_scene_reacts"
    assert not any(prohibited.search(text) for text in decision["reasons"])
    static = decide({
        **features,
        "features": {
            "flicker_ratio": 0.1,
            "nonrigid_residual_ratio": 0.2,
            "light_coupling": {"max_correlation": 0.1, "power_ratio": 0.5, "ring_noise_std": 1},
        },
    }, calibration)
    assert static["verdict"] == "static_picture"
    assert not any(prohibited.search(text) for text in static["reasons"])


def test_load_calibration_rejects_incomplete_or_stale_calibration(tmp_path):
    import hashlib
    import json

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("clip_path,split\n", encoding="utf-8")
    calibration = {
        "calibration_status": "calibrated",
        "calibration_split_only": True,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "quality_gates": {
            "min_frames": 10, "min_roi_area_px": 100,
            "min_light_power_ratio": 0.1, "min_ring_noise_std": 0.2,
        },
        "demotion_thresholds": {
            "max_flicker_ratio": 0.2,
            "max_nonrigid_residual_ratio": 0.4,
            "max_light_coupling": 0.3,
        },
        "calibration_summary": {
            "real_flame_retention": 0.95,
            "real_flame_clips": 20,
            "real_flame_retained": 19,
        },
        "class_counts": {"real_flame": 20, "static_picture": 10, "printed_photo": 10},
    }
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(calibration), encoding="utf-8")
    assert load_calibration(path, manifest) is not None

    calibration["calibration_split_only"] = False
    path.write_text(json.dumps(calibration), encoding="utf-8")
    assert load_calibration(path, manifest) is None
    calibration["calibration_split_only"] = True
    calibration["manifest_sha256"] = "stale"
    path.write_text(json.dumps(calibration), encoding="utf-8")
    assert load_calibration(path, manifest) is None


def test_pair_recordings_cannot_cross_calibration_and_test_splits():
    import pytest

    rows = [
        {"pair_id": "scene-01", "split": "calibration"},
        {"pair_id": "scene-01", "split": "test"},
    ]
    with pytest.raises(ValueError, match="Pair IDs must not cross"):
        validate_pair_splits(rows)
    validate_pair_splits([
        {"pair_id": "scene-01", "split": "calibration"},
        {"pair_id": "scene-01", "split": "calibration"},
    ])
