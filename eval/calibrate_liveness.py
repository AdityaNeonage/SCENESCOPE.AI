from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from liveness_eval_utils import SCENE_TYPES, normalized_bool, read_features, read_manifest, validate_pair_splits


FEATURE_KEYS = ("flicker_ratio", "nonrigid_residual_ratio", "light_coupling_max")


def _number(row: dict[str, str], key: str) -> float | None:
    try:
        value = float(row.get(key, ""))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _usable(row: dict[str, str]) -> bool:
    return (
        normalized_bool(row.get("flicker_testable"))
        and normalized_bool(row.get("nonrigid_testable"))
        and normalized_bool(row.get("light_coupling_testable"))
        and all(_number(row, key) is not None for key in FEATURE_KEYS)
    )


def _empty_payload(manifest_hash: str, counts: dict[str, int], warnings: list[str], reason: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "calibration_date": datetime.now(timezone.utc).date().isoformat(),
        "manifest_sha256": manifest_hash,
        "calibration_status": "measure_only",
        "class_counts": counts,
        "warnings": warnings,
        "reason": reason,
        "demotion_thresholds": None,
        "positive_thresholds": None,
        "quality_gates": None,
    }


def calibrate(manifest_path: Path, features_path: Path) -> dict[str, Any]:
    manifest_rows, manifest_hash = read_manifest(manifest_path)
    validate_pair_splits(manifest_rows)
    calibration_rows = [
        (index, row) for index, row in enumerate(manifest_rows, start=2)
        if (row.get("split") or "").strip() == "calibration"
    ]
    counts = {scene_type: 0 for scene_type in sorted(SCENE_TYPES)}
    for _, row in calibration_rows:
        scene_type = (row.get("scene_type") or "").strip()
        if scene_type not in SCENE_TYPES:
            raise ValueError("Calibration manifest rows need a valid scene_type: " + str(row.get("clip_path", "")))
        counts[scene_type] += 1
    warnings = [f"Fewer than 10 calibration clips for class {name}: {count}." for name, count in counts.items() if count < 10]
    if not calibration_rows:
        payload = _empty_payload(manifest_hash, counts, warnings, "No rows have split=calibration.")
        payload["warnings"].append("No real calibration clips were available; filtering remains measure-only.")
        return payload

    feature_rows = read_features(features_path)
    for row in feature_rows.values():
        if row.get("manifest_sha256") != manifest_hash:
            raise ValueError("Liveness features do not match this manifest hash; rerun liveness_probe.py.")
    joined = [(manifest_index, manifest, feature_rows.get(manifest_index)) for manifest_index, manifest in calibration_rows]
    real_rows = [feature for _, manifest, feature in joined if manifest.get("scene_type") == "real_flame" and feature and _usable(feature)]
    static_rows = [feature for _, manifest, feature in joined if manifest.get("scene_type") in {"static_picture", "printed_photo"} and feature and _usable(feature)]
    static_class_counts = {scene: counts[scene] for scene in ("static_picture", "printed_photo")}
    if not counts["real_flame"] or not all(static_class_counts.values()):
        payload = _empty_payload(manifest_hash, counts, warnings, "Calibration requires real_flame, static_picture, and printed_photo calibration clips.")
        payload["warnings"].append("At least one required calibration class is missing; filtering remains measure-only.")
        return payload
    usable_by_class = {
        scene: [feature for _, manifest, feature in joined if manifest.get("scene_type") == scene and feature and _usable(feature)]
        for scene in ("real_flame", "static_picture", "printed_photo")
    }
    if any(not usable_by_class[scene] for scene in usable_by_class):
        missing = ", ".join(scene for scene, rows in usable_by_class.items() if not rows)
        payload = _empty_payload(manifest_hash, counts, warnings, "Required calibration clips do not have testable measurements for: " + missing + ".")
        payload["warnings"].append("Every required class needs testable measurements; filtering remains measure-only.")
        return payload

    real_all = [feature for _, manifest, feature in joined if manifest.get("scene_type") == "real_flame"]
    real_frames = [_number(row, "frames_used") for row in real_all if _number(row, "frames_used") is not None]
    real_areas = [_number(row, "roi_area_px") for row in real_all if _number(row, "roi_area_px") is not None]
    real_light_power = [_number(row, "light_coupling_power_ratio") for row in real_rows if _number(row, "light_coupling_power_ratio") is not None]
    real_ring_noise = [_number(row, "light_coupling_ring_noise_std") for row in real_rows if _number(row, "light_coupling_ring_noise_std") is not None]
    if not real_frames or not real_areas:
        payload = _empty_payload(manifest_hash, counts, warnings, "Calibration lacks frame-count or ROI-area measurements for real_flame clips.")
        payload["warnings"].append("Quality gates could not be derived; filtering remains measure-only.")
        return payload
    quality_gates = {
        "min_frames": max(3, int(math.floor(float(np.quantile(real_frames, 0.10))))),
        "min_roi_area_px": max(16, int(math.floor(float(np.quantile(real_areas, 0.10))))),
        "min_light_power_ratio": float(np.quantile(real_light_power, 0.05)) if real_light_power else 0.0,
        "min_ring_noise_std": float(np.quantile(real_ring_noise, 0.05)) if real_ring_noise else 0.0,
        "required_testable_features": list(FEATURE_KEYS),
    }

    all_usable = real_rows + static_rows
    quantiles = np.linspace(0.0, 1.0, 21)
    candidates = []
    for key in FEATURE_KEYS:
        values = np.asarray([float(row[key]) for row in all_usable], dtype=np.float64)
        candidates.append(np.unique(np.quantile(values, quantiles)).tolist())
    real_total = counts["real_flame"]
    minimum_retained = math.ceil(0.95 * real_total)
    best: tuple[int, int, tuple[float, float, float], int] | None = None
    for indexes in product(*(range(len(values)) for values in candidates)):
        thresholds = tuple(candidates[axis][index] for axis, index in enumerate(indexes))
        demoted_real = sum(all(float(row[key]) <= threshold for key, threshold in zip(FEATURE_KEYS, thresholds)) for row in real_rows)
        retained_real = real_total - demoted_real
        if retained_real < minimum_retained:
            continue
        rejected_static = sum(all(float(row[key]) <= threshold for key, threshold in zip(FEATURE_KEYS, thresholds)) for row in static_rows)
        if rejected_static == 0:
            continue
        candidate = (rejected_static, -sum(indexes), thresholds, retained_real)
        if best is None or candidate[:2] > best[:2]:
            best = candidate

    if best is None:
        payload = _empty_payload(manifest_hash, counts, warnings, "No calibrated cutoff rejects a static-picture or printed-photo clip while retaining at least 95% of real_flame clips.")
        payload["warnings"].append("The retention constraint could not be met with useful rejection; filtering remains measure-only.")
        return payload

    rejected_count, _, thresholds, retained_real = best
    real_feature_values = {key: [_number(row, key) for row in real_rows if _number(row, key) is not None] for key in FEATURE_KEYS}
    positive_thresholds = {
        "min_flicker_ratio": float(np.quantile(real_feature_values["flicker_ratio"], 0.05)),
        "min_nonrigid_residual_ratio": float(np.quantile(real_feature_values["nonrigid_residual_ratio"], 0.05)),
        "min_light_coupling": float(np.quantile([_number(row, "light_coupling_max") for row in real_rows if _number(row, "light_coupling_max") is not None], 0.05)),
    }
    return {
        "schema_version": 1,
        "calibration_date": datetime.now(timezone.utc).date().isoformat(),
        "manifest_sha256": manifest_hash,
        "calibration_status": "calibrated",
        "calibration_split_only": True,
        "class_counts": counts,
        "warnings": warnings,
        "quality_gates": quality_gates,
        "demotion_thresholds": {
            "max_flicker_ratio": thresholds[0],
            "max_nonrigid_residual_ratio": thresholds[1],
            "max_light_coupling": thresholds[2],
        },
        "positive_thresholds": positive_thresholds,
        "calibration_summary": {
            "real_flame_clips": real_total,
            "real_flame_retained": retained_real,
            "real_flame_retention": retained_real / real_total,
            "static_picture_and_printed_photo_clips": counts["static_picture"] + counts["printed_photo"],
            "static_picture_and_printed_photo_rejected": rejected_count,
        },
        "threshold_search": {"method": "21 observed-data quantiles per cue; maximize static/photo rejection subject to at least 95% real_flame retention", "quantile_steps": 20},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit liveness thresholds from calibration-split real clips only.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "eval" / "manifest.csv")
    parser.add_argument("--features", type=Path, default=ROOT / "eval" / "out" / "liveness_features.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "calibration.json")
    args = parser.parse_args()
    payload = calibrate(args.manifest, args.features)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if payload["calibration_status"] != "calibrated":
        print("No usable calibration rows. Wrote measure-only calibration; no demotion thresholds were produced.")
    else:
        print("Calibration fitted from split=calibration rows only.")
        print(f"Real-flame retention on calibration rows: {payload['calibration_summary']['real_flame_retention']:.3f}.")
    for warning in payload.get("warnings", []):
        print("WARNING: " + warning)
    print(f"Calibration metadata written to {args.out}.")


if __name__ == "__main__":
    main()
