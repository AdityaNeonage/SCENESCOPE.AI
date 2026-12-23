from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.alert_engine import compute_alerts
from app.liveness import measure_liveness
from app.liveness.features import MAX_FRAMES, MAX_WIDTH, MAX_WINDOW_S
from liveness_eval_utils import FEATURE_FIELDS, cached_detections, parse_roi_json, read_manifest, validate_pair_splits, write_feature_csv


def extract_window(path: Path, center_s: float) -> tuple[list[Any], float, float, float, float, float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open clip: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if fps <= 0 or count <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError(f"Clip has incomplete video metadata: {path}")
    duration = count / fps
    frame_limit = min(MAX_FRAMES, max(2, int(math.floor(MAX_WINDOW_S * fps))))
    window_s = min(MAX_WINDOW_S, frame_limit / fps)
    start_s = max(0.0, min(float(center_s) - window_s / 2, max(0.0, duration - window_s)))
    scale = min(1.0, MAX_WIDTH / width)
    frames = []
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(start_s * fps))))
        for _ in range(frame_limit):
            ok, frame = capture.read()
            if not ok:
                break
            if scale < 1:
                frame = cv2.resize(frame, (MAX_WIDTH, max(1, round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            frames.append(frame)
    finally:
        capture.release()
    return frames, fps, duration, width, height, scale


def flatten_measurement(measurement: dict[str, Any]) -> dict[str, Any]:
    features = measurement.get("features", {})
    coupling = features.get("light_coupling", {})
    shape = features.get("shape_variation", {})
    testable = measurement.get("testable", {})
    diagnostics = measurement.get("diagnostic_files", {})
    return {
        "frames_used": measurement.get("frames_used", 0),
        "effective_fps": measurement.get("effective_fps"),
        "roi_area_px": measurement.get("roi_area_px"),
        "roi_area_fraction": measurement.get("roi_area_fraction"),
        "saturation_fraction": measurement.get("saturation_fraction"),
        "exposure_global_mean_std": (measurement.get("exposure_stability") or {}).get("global_mean_std"),
        "exposure_global_mean_drift": (measurement.get("exposure_stability") or {}).get("global_mean_drift"),
        "flicker_ratio": features.get("flicker_ratio"),
        "flicker_roi_std": features.get("flicker_roi_std"),
        "flicker_background_std": features.get("flicker_background_std"),
        "flicker_testable": testable.get("flicker_ratio", False),
        "nonrigid_residual_ratio": features.get("nonrigid_residual_ratio"),
        "nonrigid_roi_residual": features.get("nonrigid_roi_residual"),
        "nonrigid_background_residual": features.get("nonrigid_background_residual"),
        "nonrigid_testable": testable.get("nonrigid_residual", False),
        "light_coupling_0_5": (coupling.get("ring_correlations") or {}).get("0.5"),
        "light_coupling_1": (coupling.get("ring_correlations") or {}).get("1"),
        "light_coupling_2": (coupling.get("ring_correlations") or {}).get("2"),
        "light_coupling_max": coupling.get("max_correlation"),
        "light_coupling_power_ratio": coupling.get("power_ratio"),
        "light_coupling_ring_noise_std": coupling.get("ring_noise_std"),
        "light_coupling_testable": testable.get("light_coupling", False),
        "shape_area_cv": shape.get("area_coefficient_of_variation"),
        "shape_mean_one_minus_iou": shape.get("mean_one_minus_iou"),
        "shape_testable": testable.get("shape_variation", False),
        "diagnostic_flicker": diagnostics.get("flicker_plot", ""),
        "diagnostic_residual": diagnostics.get("alignment_residual", ""),
        "diagnostic_coupling": diagnostics.get("light_coupling", ""),
        "warnings": "; ".join(measurement.get("warnings", [])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure flame-motion cues on real manifest videos.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "eval" / "manifest.csv")
    parser.add_argument("--cache", type=Path, default=ROOT / "eval" / "cache")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "out")
    args = parser.parse_args()
    rows, manifest_hash = read_manifest(args.manifest)
    validate_pair_splits(rows)
    output_rows: list[dict[str, Any]] = []
    if not rows:
        write_feature_csv(args.out / "liveness_features.csv", [])
        print("Manifest is empty. No liveness features or diagnostic images were generated.")
        return

    diagnostics = args.out / "liveness_diagnostics"
    for row_number, manifest_row in enumerate(rows, start=2):
        clip_text = (manifest_row.get("clip_path") or "").strip()
        if not clip_text:
            raise ValueError(f"Manifest row {row_number} is missing clip_path.")
        clip_path = Path(clip_text)
        if not clip_path.is_absolute():
            clip_path = args.manifest.resolve().parent / clip_path
        if not clip_path.is_file():
            raise FileNotFoundError(f"Manifest row {row_number}: clip not found: {clip_path}")
        cache, raw = cached_detections(args.cache, clip_text, clip_path)
        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open clip: {clip_path}")
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()
        roi, roi_source = parse_roi_json(manifest_row.get("roi_json", ""), original_width, original_height)
        alerts = compute_alerts(raw, 0.0, 0.0, 1.0, []).alerts if raw else ()
        strongest = max(alerts, key=lambda alert: (alert.peak_conf, -alert.peak_time), default=None)
        if strongest is not None:
            center_s = float(strongest.peak_time)
            if roi is None:
                roi = raw[strongest.peak_detection_index].get("bbox_xyxy")
        else:
            center_s = float((cache.get("video") or {}).get("duration_s", 0.0)) / 2.0
        frames, fps, duration_s, width, height, scale = extract_window(clip_path, center_s)
        clip_hash = cache.get("clip_sha256", "")
        base = {
            "manifest_row": row_number, "manifest_sha256": manifest_hash,
            "clip_path": clip_text, "clip_sha256": clip_hash,
            "model_sha256": cache.get("model_sha256", ""),
            "scene_type": (manifest_row.get("scene_type") or "").strip(),
            "pair_id": (manifest_row.get("pair_id") or "").strip(),
            "split": (manifest_row.get("split") or "").strip(),
            "ambient": (manifest_row.get("ambient") or "").strip(),
            "duration_s": duration_s, "center_s": center_s, "roi_source": roi_source,
            "roi_detection_index": strongest.peak_detection_index if strongest is not None else "",
            "episode_peak_time_s": strongest.peak_time if strongest is not None else "",
        }
        if roi is None:
            base["warnings"] = "No fire-detector episode or manifest ROI was available."
            output_rows.append(base)
            print(f"[{row_number - 1}/{len(rows)}] Skipped measurement: {Path(clip_text).name}; no ROI")
            continue
        scaled_roi = [float(value) * scale for value in roi]
        measurement = measure_liveness(
            frames, scaled_roi, fps, diagnostics_dir=diagnostics,
            prefix=f"row_{row_number:04d}_{clip_path.stem}",
        )
        flat = flatten_measurement(measurement)
        roi_scaled = measurement.get("roi_box_scaled", scaled_roi)
        base.update(flat)
        base.update({"roi_x1": roi_scaled[0], "roi_y1": roi_scaled[1], "roi_x2": roi_scaled[2], "roi_y2": roi_scaled[3]})
        for diagnostic_field in ("diagnostic_flicker", "diagnostic_residual", "diagnostic_coupling"):
            if base.get(diagnostic_field):
                base[diagnostic_field] = str(Path("liveness_diagnostics") / base[diagnostic_field])
        output_rows.append(base)
        print(f"[{row_number - 1}/{len(rows)}] Measured {Path(clip_text).name}: {measurement.get('frames_used', 0)} native-rate frames")

    write_feature_csv(args.out / "liveness_features.csv", output_rows)
    print(f"Wrote {len(output_rows)} measurement row(s) to {args.out / 'liveness_features.csv'}.")


if __name__ == "__main__":
    main()
