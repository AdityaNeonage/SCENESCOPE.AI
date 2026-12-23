from __future__ import annotations

import json
import math
import copy
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2

from app.alert_engine import compute_alerts, detection_center_in_ignore_zone
from app.config import settings
from app.liveness import decide as decide_liveness, load_calibration, measure_liveness
from app.liveness.features import MAX_FRAMES, MAX_WINDOW_S, MAX_WIDTH
from app.model import MODEL_CATALOG, annotate_frame, model_confidence_thresholds
from app.review_summary import add_flame_size_growth, build_review_summary


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm"}
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_EXTENSIONS = SUPPORTED_VIDEO_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS
MAX_WEAPON_BOX_AREA = float(MODEL_CATALOG["weapon"]["max_box_area_fraction"])


class VideoRejected(ValueError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def summarize_review(
    detections: list[dict[str, Any]],
    confidence_threshold: float,
    configuration: dict[str, Any],
    sample_count: int,
    rejected_weapon_boxes: int = 0,
    model_keys: list[str] | None = None,
    ignored_zone_boxes: int = 0,
    model_thresholds: dict[str, float] | None = None,
) -> str:
    """Explain detector output in plain language without interpreting intent or cause."""
    selected_model_list = model_keys or [str(item.get("model_key", "fire")) for item in detections]
    selected_models = set(selected_model_list)
    thresholds = model_thresholds or {}
    qualifying = [
        item for item in detections
        if float(item["conf"]) >= max(
            float(confidence_threshold),
            float(thresholds.get(str(item.get("model_key", "fire")), confidence_threshold)),
        )
    ]
    if len(selected_models) > 1:
        model_counts: dict[str, int] = {}
        model_frames: dict[str, set[int]] = {}
        for item in qualifying:
            key = str(item.get("model_key", "fire"))
            model_counts[key] = model_counts.get(key, 0) + 1
            model_frames.setdefault(key, set()).add(int(item["sample_index"]))
        if model_counts:
            details = "; ".join(
                f"{MODEL_CATALOG.get(key, {}).get('label', key)}: {count} match(es) in {len(model_frames[key])} frame(s)"
                for key, count in sorted(model_counts.items())
            )
            summary = f"Threat review found possible model matches: {details}. Check the marked evidence; these are visual suggestions, not verified threats."
        else:
            summary = f"No selected model match passed its review threshold in {sample_count} analyzed frame(s). This does not prove the targets are absent."
        if ignored_zone_boxes:
            summary += f" {ignored_zone_boxes} box(es) inside your marked ignore zone(s) were hidden."
        return summary
    if "weapon" in selected_models:
        matching = [item for item in qualifying if item.get("model_key") == "weapon"]
        matching_frames = len({int(item["sample_index"]) for item in matching})
        if matching:
            summary = (
                f"Possible firearm-like matches: {len(matching)} box(es) in {matching_frames} of "
                f"{sample_count} analyzed frame(s). Open the marked frames and check them yourself; "
                "the model has not confirmed that these are firearms."
            )
        else:
            summary = (
                f"No firearm-like match passed the review filters in {sample_count} analyzed frame(s). "
                "This does not prove that a firearm is absent."
            )
        if rejected_weapon_boxes:
            summary += (
                f" The review filter also hid {rejected_weapon_boxes} oversized weapon-model box"
                f"{'es' if rejected_weapon_boxes != 1 else ''} covering more than "
                f"{MAX_WEAPON_BOX_AREA:.0%} of the frame. This can also hide a close-up object."
            )
        if ignored_zone_boxes:
            summary += f" {ignored_zone_boxes} box(es) inside your marked ignore zone(s) were hidden."
        return summary

    if not qualifying:
        summary = (
            f"No possible matches passed the review threshold in {sample_count} analyzed frame(s). "
            "This does not prove the target is absent."
        )
        if ignored_zone_boxes:
            summary += f" {ignored_zone_boxes} box(es) inside your marked ignore zone(s) were hidden."
        return summary

    peak = max(qualifying, key=lambda item: float(item["conf"]))
    positive_frames = len({int(item["sample_index"]) for item in qualifying})
    class_counts: dict[tuple[str, str], int] = {}
    for item in qualifying:
        key = (str(item.get("model_key", "fire")), str(item["class_name"]))
        class_counts[key] = class_counts.get(key, 0) + 1
    class_summary = "; ".join(
        f"{class_name} ({MODEL_CATALOG.get(model_key, {}).get('label', model_key)}): {count} box(es)"
        for (model_key, class_name), count in sorted(class_counts.items(), key=lambda item: (-item[1], item[0]))[:5]
    )
    frame_count = f"{positive_frames} of {sample_count} analyzed frame(s)" if sample_count > 1 else "the uploaded image"
    time_note = "" if sample_count == 1 else f" Highest score: {float(peak['conf']):.2f} at {float(peak['t']):.2f}s."
    summary = f"Possible matches: {class_summary}. Found in {frame_count}.{time_note} Review the marked evidence; model scores are not probabilities."
    if ignored_zone_boxes:
        summary += f" {ignored_zone_boxes} box(es) inside your marked ignore zone(s) were hidden."
    return summary


def _predict(
    detector: Any, frame: Any, model_keys: list[str], low_light_weapon_assist: bool = False,
) -> list[dict[str, Any]]:
    if hasattr(detector, "predict_many"):
        try:
            return detector.predict_many(frame, model_keys, low_light_weapon_assist=low_light_weapon_assist)
        except TypeError as exc:
            if "low_light_weapon_assist" not in str(exc):
                raise
            return detector.predict_many(frame, model_keys)
    return detector.predict(frame)


def _model_metadata(detector: Any, model_keys: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if hasattr(detector, "health_for"):
        models = detector.health_for(model_keys)
        return {
            "model_file": ", ".join(item["model_file"] for item in models),
            "sha256_short": ", ".join(item["sha256_short"] for item in models),
            "device": getattr(detector, "device", "unknown"),
            "selected_models": model_keys,
        }, models
    model = detector.health()
    return model, [model]


def _build_result(
    raw: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    timeline: list[dict[str, Any]],
    media: dict[str, Any],
    detector: Any,
    run_settings: dict[str, Any],
    inference_times: list[float],
    job_dir: Path,
    liveness_by_detection_index: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    model_keys = run_settings.get("selected_models", ["fire"])
    model_thresholds = run_settings.get("model_thresholds") or model_confidence_thresholds(
        model_keys, float(run_settings["conf"]),
    )
    results = {
        "baseline": compute_alerts(raw, run_settings["conf"], 0, run_settings["gap_s"], [], model_thresholds).to_dict(),
        "persistence_only": compute_alerts(raw, run_settings["conf"], run_settings["persistence_s"], run_settings["gap_s"], [], model_thresholds).to_dict(),
        "persistence_plus_zones": compute_alerts(raw, run_settings["conf"], run_settings["persistence_s"], run_settings["gap_s"], run_settings["ignore_zones"], model_thresholds).to_dict(),
    }
    review_detections, ignored_zone_detections = _exclude_ignore_zones(raw, run_settings.get("ignore_zones", []))
    evidence_dir = job_dir / "evidence"
    available_evidence = {path.name for path in evidence_dir.glob("frame_*.jpg")} if evidence_dir.exists() else set()
    evidence_map = {
        item["detection_index"]: f'frame_{item["sample_index"]:06d}.jpg'
        for item in raw
        if f'frame_{item["sample_index"]:06d}.jpg' in available_evidence
    }
    for config_name, result in results.items():
        for alert in result["alerts"]:
            alert["evidence_file"] = evidence_map.get(alert["peak_detection_index"])
            source = raw[alert["peak_detection_index"]]
            alert["model_key"] = source.get("model_key", "fire")
            alert["model_label"] = source.get("model_label", "Fire")
        for event in result["suppressed"]:
            event["evidence_file"] = evidence_map.get(event["detection_index"])
            source = raw[event["detection_index"]]
            event["model_key"] = source.get("model_key", "fire")
            event["model_label"] = source.get("model_label", "Fire")
        summary_detections = review_detections if config_name == "persistence_plus_zones" else raw
        result["summary"] = summarize_review(
            summary_detections, run_settings["conf"], result, len(timeline),
            sum(item.get("model_key") == "weapon" for item in rejected),
            model_keys,
            len(ignored_zone_detections) if config_name == "persistence_plus_zones" else 0,
            model_thresholds,
        )

    model, models = _model_metadata(detector, model_keys)
    timing = {
        "sample_count": len(inference_times),
        "mean_ms": round(sum(inference_times) / len(inference_times), 3) if inference_times else 0.0,
        "median_ms": round(sorted(inference_times)[len(inference_times) // 2], 3) if inference_times else 0.0,
        "p95_ms": round(sorted(inference_times)[min(len(inference_times) - 1, int(len(inference_times) * 0.95))], 3) if inference_times else 0.0,
    }
    review_summary = build_review_summary(
        raw,
        module_key="threats" if len(model_keys) > 1 else (model_keys[0] if model_keys else "objects"),
        confidence_threshold=float(run_settings["conf"]),
        persistence_s=float(run_settings["persistence_s"]),
        gap_s=float(run_settings["gap_s"]),
        ignore_zones=run_settings.get("ignore_zones", []),
        sample_fps=float(run_settings.get("sample_fps", settings.sample_fps)),
        filename=str(run_settings.get("filename", "uploaded media")),
        job_id=job_dir.name,
        evidence_files=list(evidence_map.values()),
        live_flame_check=str(run_settings.get("live_flame_check", "off")),
        liveness_by_detection_index=liveness_by_detection_index or {},
        media_kind=str(media.get("kind", "video")),
        model_thresholds=model_thresholds,
    )
    add_flame_size_growth(review_summary, raw)
    if str(run_settings.get("live_flame_check", "off")) == "on" and "fire" in model_keys:
        live_configuration = copy.deepcopy(results["persistence_plus_zones"])
        _apply_static_picture_demotion(
            live_configuration, raw, liveness_by_detection_index or {}, list(evidence_map.values()),
        )
        live_configuration["summary"] = (
            f"{review_summary['verdict']['headline']}. {review_summary['verdict']['advice']} "
            f"{review_summary['verdict']['disclaimer']}"
        )
        live_configuration["review_summary"] = review_summary
        results["persistence_zones_live_flame"] = live_configuration
    output = {
        "job_id": job_dir.name,
        "video": media,
        "media_type": media.get("kind", "video"),
        "video_width": int(media.get("width", 0)),
        "video_height": int(media.get("height", 0)),
        "sample_fps": float(run_settings.get("sample_fps", settings.sample_fps)),
        "model": model,
        "models": models,
        "settings": run_settings,
        "timeline": timeline,
        "raw_detections": raw,
        "detections": review_summary["detections"],
        "review_summary": review_summary,
        "liveness": {
            "mode": str(run_settings.get("live_flame_check", "off")),
            "calibration_available": bool(load_calibration(
                Path(__file__).resolve().parents[2] / "eval" / "calibration.json",
                Path(__file__).resolve().parents[2] / "eval" / "manifest.csv",
            )),
            "episodes_analyzed": len({item.get("peak_time_s") for item in (liveness_by_detection_index or {}).values()}),
            "by_detection_index": liveness_by_detection_index or {},
        },
        "review_detections": review_detections,
        "rejected_detections": rejected,
        "ignored_detections": ignored_zone_detections,
        "review_filter": {
            "oversized_weapon_boxes_hidden": sum(item.get("model_key") == "weapon" for item in rejected),
            "weapon_box_max_area_fraction": MAX_WEAPON_BOX_AREA,
            "ignore_zone_detections_hidden": len(ignored_zone_detections),
        },
        "configurations": results,
        "inference_timing": timing,
        "evidence_files": sorted(set(evidence_map.values())),
    }
    (job_dir / "result.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    write_events_csv(job_dir / "events.csv", results)
    write_report(job_dir / "report.html", output)
    return output


def _separate_oversized_weapon_boxes(
    detections: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Hide giant weapon-model boxes that span background regions, retaining an audit record."""
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for item in detections:
        box = item.get("bbox_xyxy_normalized", [])
        area = 0.0
        if len(box) == 4:
            area = max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))
        if item.get("model_key") == "weapon" and area > MAX_WEAPON_BOX_AREA:
            rejected.append({**item, "review_reason": "oversized_weapon_box", "box_area_fraction": area})
        else:
            accepted.append(item)
    return accepted, rejected


def _exclude_ignore_zones(
    detections: list[dict[str, Any]],
    zones: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep zone hits in the audit data but remove them from visible review output."""
    visible: list[dict[str, Any]] = []
    ignored: list[dict[str, Any]] = []
    for item in detections:
        if detection_center_in_ignore_zone(item, zones):
            ignored.append({**item, "review_reason": "inside_ignore_zone"})
        else:
            visible.append(item)
    return visible, ignored


def _native_episode_frames(
    video_path: Path,
    center_s: float,
    fps: float,
    duration_s: float,
) -> tuple[list[Any], float, float]:
    """Read at native rate from the still-temporary upload, bounded by time and frame count."""
    if fps <= 0:
        return [], fps, 1.0
    frame_limit = min(MAX_FRAMES, max(2, int(math.floor(MAX_WINDOW_S * fps))))
    window_s = min(MAX_WINDOW_S, frame_limit / fps)
    start_s = max(0.0, min(float(center_s) - window_s / 2, max(0.0, duration_s - window_s)))
    start_frame = max(0, int(round(start_s * fps)))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return [], fps, 1.0
    original_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    scale = min(1.0, MAX_WIDTH / max(1, original_width))
    frames = []
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for _ in range(frame_limit):
            ok, frame = capture.read()
            if not ok:
                break
            if scale < 1.0:
                frame = cv2.resize(
                    frame,
                    (MAX_WIDTH, max(1, round(frame.shape[0] * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            frames.append(frame)
    finally:
        capture.release()
    return frames, fps, scale


def _measure_fire_alerts(
    video_path: Path,
    raw: list[dict[str, Any]],
    run_settings: dict[str, Any],
    duration_s: float,
    fps: float,
    video_width: int,
    video_height: int,
    job_dir: Path,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, dict[str, Any]]:
    mode = str(run_settings.get("live_flame_check", "off"))
    if mode == "off" or "fire" not in run_settings.get("selected_models", ["fire"]):
        return {}
    eval_dir = Path(__file__).resolve().parents[2] / "eval"
    calibration = load_calibration(eval_dir / "calibration.json", eval_dir / "manifest.csv")
    alerts = compute_alerts(
        raw,
        float(run_settings["conf"]),
        float(run_settings.get("persistence_s", 0.0)),
        float(run_settings.get("gap_s", 1.0)),
        run_settings.get("ignore_zones", []),
        run_settings.get("model_thresholds"),
    ).alerts
    fire_alerts = [
        alert for alert in alerts
        if raw[alert.peak_detection_index].get("model_key", "fire") == "fire"
    ]
    strongest = sorted(fire_alerts, key=lambda alert: (-alert.peak_conf, alert.alert_time))
    measured: dict[str, dict[str, Any]] = {}
    diagnostics_dir = job_dir / "liveness"
    selected_alerts = strongest[:3]
    for number, alert in enumerate(selected_alerts, start=1):
        peak = raw[alert.peak_detection_index]
        box = peak.get("bbox_xyxy")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            normalized = peak.get("bbox_xyxy_normalized", [0, 0, 0, 0])
            box = [normalized[0] * video_width, normalized[1] * video_height, normalized[2] * video_width, normalized[3] * video_height]
        frames, effective_fps, scale = _native_episode_frames(video_path, alert.peak_time, fps, duration_s)
        scaled_box = [float(value) * scale for value in box]
        episode_start = 0.73 + 0.20 * (number - 1) / max(1, len(selected_alerts))
        episode_width = 0.20 / max(1, len(selected_alerts))
        if progress:
            progress(episode_start, f"Measuring live-flame evidence ({number}/{len(selected_alerts)})")
        measurement = measure_liveness(
            frames, scaled_box, effective_fps, diagnostics_dir=diagnostics_dir,
            prefix=f"episode_{number:02d}_{alert.peak_detection_index}",
            progress=(lambda fraction: progress(
                episode_start + episode_width * fraction,
                f"Measuring live-flame evidence ({number}/{len(selected_alerts)})",
            )) if progress else None,
        )
        decision = decide_liveness(measurement, calibration)
        diagnostic_files = measurement.pop("diagnostic_files", {})
        measurement.update(decision)
        measurement["diagnostic_urls"] = {
            key: f"/api/jobs/{job_dir.name}/liveness/{filename}"
            for key, filename in diagnostic_files.items()
        }
        measurement["episode_start_s"] = alert.episode_start
        measurement["episode_end_s"] = alert.episode_end
        measurement["peak_time_s"] = alert.peak_time
        for detection_index in alert.detection_indexes:
            measured[str(detection_index)] = measurement
    return measured


def _apply_static_picture_demotion(
    configuration: dict[str, Any],
    raw: list[dict[str, Any]],
    liveness_by_detection_index: dict[str, dict[str, Any]],
    evidence_files: Sequence[str] = (),
) -> int:
    """Move only calibrated static-picture alerts into the visible suppressed-event list."""
    static_indexes = {
        int(index) for index, measurement in liveness_by_detection_index.items()
        if measurement.get("verdict") == "static_picture"
    }
    if not static_indexes:
        return 0
    available_evidence = set(evidence_files)
    kept_alerts = []
    demoted = 0
    for alert in configuration.get("alerts", []):
        peak_index = int(alert.get("peak_detection_index", -1))
        if peak_index not in static_indexes:
            kept_alerts.append(alert)
            continue
        demoted += 1
        for detection_index in alert.get("detection_indexes", [peak_index]):
            if not 0 <= int(detection_index) < len(raw):
                continue
            detection = raw[int(detection_index)]
            evidence_name = f"frame_{int(detection.get('sample_index', 0)):06d}.jpg"
            configuration.setdefault("suppressed", []).append({
                "t": float(detection["t"]),
                "class_name": str(detection["class_name"]),
                "conf": float(detection["conf"]),
                "reason": "static_picture",
                "reason_text": "Looks like a static picture: the flame region did not move or flicker like a live flame and the surroundings did not react. This check can be wrong; please look.",
                "detection_index": int(detection_index),
                "evidence_file": evidence_name if evidence_name in available_evidence else None,
                "model_key": detection.get("model_key", "fire"),
                "model_label": detection.get("model_label", "Fire"),
            })
    configuration["alerts"] = kept_alerts
    configuration["suppressed"].sort(key=lambda item: (float(item["t"]), int(item["detection_index"])))
    return demoted


def analyze_video(
    video_path: Path,
    job_dir: Path,
    detector: Any,
    initial_settings: dict[str, Any],
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Timestamp-sample a video, cache real raw detections and build review evidence."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoRejected(400, "The uploaded file could not be opened as a video.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
        if duration > settings.max_duration_s:
            raise VideoRejected(413, f"Video duration exceeds the {settings.max_duration_s} second limit.")
        if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            raise VideoRejected(400, "Video metadata is incomplete; provide a playable video with a valid frame rate.")

        sample_period = 1.0 / settings.sample_fps
        next_target = 0.0
        frame_index = 0
        sample_index = 0
        previous_timestamp = -1.0
        raw: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        timeline: list[dict[str, Any]] = []
        inference_times: list[float] = []
        candidates_dir = job_dir / "evidence"
        candidates_dir.mkdir(parents=True, exist_ok=True)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            metadata_t = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
            timestamp = metadata_t if metadata_t > previous_timestamp else frame_index / fps
            previous_timestamp = timestamp
            if timestamp > settings.max_duration_s:
                raise VideoRejected(413, f"Video duration exceeds the {settings.max_duration_s} second limit.")
            if timestamp + (0.5 / fps) >= next_target:
                started = time.perf_counter()
                detected = _predict(
                    detector, frame, initial_settings.get("selected_models", ["fire"]),
                    bool(initial_settings.get("low_light_weapon_assist", False)),
                )
                elapsed_ms = (time.perf_counter() - started) * 1000
                inference_times.append(elapsed_ms)
                normalized: list[dict[str, Any]] = []
                frame_detections: list[dict[str, Any]] = []
                for item in detected:
                    entry = {
                        "t": round(timestamp, 4),
                        "model_key": str(item.get("model_key", "fire")),
                        "model_label": str(item.get("model_label", "Fire")),
                        "inference_view": str(item.get("inference_view", "original")),
                        "class_name": str(item["class_name"]),
                        "conf": float(item["conf"]),
                        "bbox_xyxy_normalized": list(map(float, item["bbox_xyxy_normalized"])),
                        "bbox_xyxy": list(map(float, item["bbox_xyxy"])),
                        "sample_index": sample_index,
                    }
                    frame_detections.append(entry)
                normalized, hidden = _separate_oversized_weapon_boxes(frame_detections)
                rejected.extend(hidden)
                for entry in normalized:
                    entry["detection_index"] = len(raw)
                    raw.append(entry)
                review_frame, _ = _exclude_ignore_zones(normalized, initial_settings.get("ignore_zones", []))
                timeline.append({
                    "t": round(timestamp, 4),
                    "max_conf": max((item["conf"] for item in review_frame), default=0.0),
                    "n_det": len(review_frame),
                    "inference_ms": round(elapsed_ms, 3),
                })
                thresholds = initial_settings.get("model_thresholds", {})
                visible = [item for item in review_frame if float(item["conf"]) >= max(float(initial_settings["conf"]), float(thresholds.get(item["model_key"], initial_settings["conf"]))) ]
                if visible:
                    annotated = annotate_frame(frame, visible, f"Evidence  |  {timestamp:.2f}s")
                    candidate = candidates_dir / f"frame_{sample_index:06d}.jpg"
                    cv2.imwrite(str(candidate), annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                elif any(float(item["conf"]) >= max(float(initial_settings["conf"]), float(thresholds.get(item["model_key"], initial_settings["conf"]))) for item in normalized):
                    # Keep a source frame for dismissed moments without drawing a box that the filter hid.
                    candidate = candidates_dir / f"frame_{sample_index:06d}.jpg"
                    cv2.imwrite(str(candidate), annotate_frame(frame, [], f"Review frame  |  {timestamp:.2f}s"), [cv2.IMWRITE_JPEG_QUALITY, 82])
                sample_index += 1
                while next_target <= timestamp + (0.5 / fps):
                    next_target += sample_period
            frame_index += 1
            if progress and frame_index % max(1, round(fps)) == 0:
                progress(min(0.72, 0.72 * timestamp / max(duration, 0.01)), "Detecting objects in video frames")

        if frame_index == 0:
            raise VideoRejected(400, "The uploaded video contains no readable frames.")
        actual_duration = min(duration, frame_index / fps)
        if progress:
            progress(0.73, "Preparing motion analysis")
        liveness_by_detection_index = _measure_fire_alerts(
            video_path, raw, initial_settings, actual_duration, fps, width, height, job_dir, progress,
        )
        if progress:
            progress(0.94, "Building review summary and report")
        result = _build_result(
            raw,
            rejected,
            timeline,
            {"kind": "video", "duration_s": round(actual_duration, 3), "fps": fps, "width": width, "height": height},
            detector,
            initial_settings,
            inference_times,
            job_dir,
            liveness_by_detection_index,
        )
        if progress:
            progress(0.985, "Saving analysis results")
        return result
    finally:
        cap.release()


def analyze_image(
    image_path: Path,
    job_dir: Path,
    detector: Any,
    initial_settings: dict[str, Any],
) -> dict[str, Any]:
    """Analyze one still image with the selected model modules."""
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise VideoRejected(400, "The uploaded file could not be decoded as an image.")
    height, width = frame.shape[:2]
    started = time.perf_counter()
    detected = _predict(
        detector, frame, initial_settings.get("selected_models", ["fire"]),
        bool(initial_settings.get("low_light_weapon_assist", False)),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    detections = []
    for item in detected:
        detections.append({
            "t": 0.0,
            "model_key": str(item.get("model_key", "fire")),
            "model_label": str(item.get("model_label", "Fire")),
            "inference_view": str(item.get("inference_view", "original")),
            "class_name": str(item["class_name"]),
            "conf": float(item["conf"]),
            "bbox_xyxy_normalized": list(map(float, item["bbox_xyxy_normalized"])),
            "bbox_xyxy": list(map(float, item["bbox_xyxy"])),
            "sample_index": 0,
        })
    raw, rejected = _separate_oversized_weapon_boxes(detections)
    for index, item in enumerate(raw):
        item["detection_index"] = index
    review_detections, _ = _exclude_ignore_zones(raw, initial_settings.get("ignore_zones", []))
    timeline = [{"t": 0.0, "max_conf": max((item["conf"] for item in review_detections), default=0.0), "n_det": len(review_detections), "inference_ms": round(elapsed_ms, 3)}]
    thresholds = initial_settings.get("model_thresholds", {})
    threshold_for = lambda item: max(float(initial_settings["conf"]), float(thresholds.get(item["model_key"], initial_settings["conf"])))
    visible = [item for item in review_detections if float(item["conf"]) >= threshold_for(item)]
    has_review_candidate = any(float(item["conf"]) >= threshold_for(item) for item in raw)
    if visible or has_review_candidate:
        evidence_dir = job_dir / "evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        title = "Evidence  |  uploaded image" if visible else "Review frame  |  uploaded image"
        annotated = annotate_frame(frame, visible, title)
        cv2.imwrite(str(evidence_dir / "frame_000000.jpg"), annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])
    run_settings = {**initial_settings, "persistence_s": 0.0}
    return _build_result(
        raw,
        rejected,
        timeline,
        {"kind": "image", "duration_s": 0.0, "fps": 0.0, "width": width, "height": height},
        detector,
        run_settings,
        [elapsed_ms],
        job_dir,
    )


def reconfigure_result(result: dict[str, Any], conf: float, persistence_s: float, gap_s: float, ignore_zones: list[dict[str, Any]]) -> dict[str, Any]:
    model_keys = result.get("settings", {}).get("selected_models") or ["objects"]
    model_thresholds = model_confidence_thresholds(model_keys, conf)
    computed = compute_alerts(result["raw_detections"], conf, persistence_s, gap_s, ignore_zones, model_thresholds).to_dict()
    review_detections, ignored_zone_detections = _exclude_ignore_zones(result["raw_detections"], ignore_zones)
    available_evidence = set(result.get("evidence_files", []))
    for alert in computed["alerts"]:
        evidence_file = f'frame_{result["raw_detections"][alert["peak_detection_index"]]["sample_index"]:06d}.jpg'
        alert["evidence_file"] = evidence_file if evidence_file in available_evidence else None
        source = result["raw_detections"][alert["peak_detection_index"]]
        alert["model_key"] = source.get("model_key", "fire")
        alert["model_label"] = source.get("model_label", "Fire")
    for event in computed["suppressed"]:
        evidence_file = f'frame_{result["raw_detections"][event["detection_index"]]["sample_index"]:06d}.jpg'
        event["evidence_file"] = evidence_file if evidence_file in available_evidence else None
        source = result["raw_detections"][event["detection_index"]]
        event["model_key"] = source.get("model_key", "fire")
        event["model_label"] = source.get("model_label", "Fire")
    computed["summary"] = summarize_review(
        review_detections, conf, computed, len(result["timeline"]),
        int(result.get("review_filter", {}).get("oversized_weapon_boxes_hidden", 0)),
        result.get("settings", {}).get("selected_models", ["fire"]),
        len(ignored_zone_detections),
        model_thresholds,
    )
    computed["ignored_zone_boxes"] = len(ignored_zone_detections)
    computed["model_thresholds"] = model_thresholds
    summary = build_review_summary(
        result["raw_detections"],
        module_key="threats" if len(model_keys) > 1 else model_keys[0],
        confidence_threshold=conf,
        persistence_s=persistence_s,
        gap_s=gap_s,
        ignore_zones=ignore_zones,
        sample_fps=float(result.get("sample_fps", settings.sample_fps)),
        filename=str(result.get("settings", {}).get("filename", "uploaded media")),
        job_id=str(result.get("job_id", "")) or None,
        evidence_files=result.get("evidence_files", []),
        live_flame_check=str(result.get("settings", {}).get("live_flame_check", "off")),
        liveness_by_detection_index=result.get("liveness", {}).get("by_detection_index", {}),
        media_kind=str(result.get("media_type", "video")),
        model_thresholds=model_thresholds,
    )
    add_flame_size_growth(summary, result["raw_detections"])
    computed["review_summary"] = summary
    computed["detections"] = summary["detections"]
    selected_models = result.get("settings", {}).get("selected_models") or ["objects"]
    if result.get("settings", {}).get("live_flame_check") == "on" and "fire" in selected_models:
        _apply_static_picture_demotion(
            computed, result["raw_detections"],
            result.get("liveness", {}).get("by_detection_index", {}),
            result.get("evidence_files", []),
        )
        computed["summary"] = (
            f"{summary['verdict']['headline']}. {summary['verdict']['advice']} "
            f"{summary['verdict']['disclaimer']}"
        )
    return computed


def write_events_csv(path: Path, configurations: dict[str, Any]) -> None:
    import csv

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["config", "event_type", "model", "class", "time_s", "episode_start_s", "episode_end_s", "peak_conf", "reason", "evidence_file"])
        for config_name, payload in configurations.items():
            for alert in payload["alerts"]:
                writer.writerow([config_name, "candidate", alert.get("model_label", ""), alert["class_name"], alert["alert_time"], alert["episode_start"], alert["episode_end"], alert["peak_conf"], "", alert.get("evidence_file", "")])
            for event in payload["suppressed"]:
                writer.writerow([config_name, "filtered", event.get("model_label", ""), event["class_name"], event["t"], "", "", event["conf"], event["reason"], event.get("evidence_file", "")])


def write_report(path: Path, result: dict[str, Any]) -> None:
    import html

    configurations = result["configurations"]
    shown_settings = result.get("current_settings", result["settings"])
    model_thresholds = shown_settings.get("model_thresholds") or result.get("settings", {}).get("model_thresholds", {})
    score_threshold_text = ", ".join(
        f"{MODEL_CATALOG.get(key, {}).get('label', key)}: {float(value):.2f}"
        for key, value in model_thresholds.items()
    ) or f"requested minimum: {float(shown_settings['conf']):.2f}"
    if result.get("current_settings"):
        active_name = "custom"
    elif result.get("settings", {}).get("live_flame_check") == "on" and "persistence_zones_live_flame" in configurations:
        active_name = "persistence_zones_live_flame"
    else:
        active_name = "persistence_plus_zones"
    active_configuration = configurations.get(active_name, {})
    summary_html = html.escape(active_configuration.get("summary", "Summary unavailable for this run."))

    comparison_rows = []
    for name, payload in configurations.items():
        comparison_rows.append(
            f"<tr><td>{html.escape(name.replace('_', ' ').title())}</td>"
            f"<td>{len(payload['alerts'])}</td><td>{len(payload['suppressed'])}</td></tr>"
        )
    comparison_body = "\n".join(comparison_rows)

    class_counts: dict[tuple[str, str], int] = {}
    for detection in result.get("review_detections", result.get("raw_detections", [])):
        if float(detection["conf"]) >= max(float(shown_settings["conf"]), float(model_thresholds.get(str(detection.get("model_key", "fire")), shown_settings["conf"]))):
            key = (str(detection.get("model_label", "Model")), str(detection["class_name"]))
            class_counts[key] = class_counts.get(key, 0) + 1
    class_body = "\n".join(
        f"<tr><td>{html.escape(model_label)}</td><td>{html.escape(class_name)}</td><td>{count}</td></tr>"
        for (model_label, class_name), count in sorted(class_counts.items(), key=lambda item: (-item[1], item[0]))
    ) or '<tr><td colspan="3">No detections met the selected confidence threshold.</td></tr>'

    width, height = 900, 250
    left, right, top, bottom = 56, 20, 18, 30
    duration = max(float(result["video"]["duration_s"]), 0.01)
    points = " ".join(
        f'{left + float(point["t"]) / duration * (width - left - right):.1f},'
        f'{top + (1 - float(point["max_conf"])) * (height - top - bottom):.1f}'
        for point in result["timeline"]
    )
    svg_parts = []
    for tick in range(5):
        value = tick / 4
        y = top + (1 - value) * (height - top - bottom)
        svg_parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e3e7e2"/>'
            f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" fill="#66746e" font-size="11">{value:.2f}</text>'
        )
    for alert in active_configuration.get("alerts", []):
        x1 = left + float(alert["episode_start"]) / duration * (width - left - right)
        x2 = left + float(alert["episode_end"]) / duration * (width - left - right)
        svg_parts.append(
            f'<rect x="{x1:.1f}" y="{top}" width="{max(2, x2-x1):.1f}" '
            f'height="{height-top-bottom}" fill="#e87959" opacity=".13"/>'
        )
    if len(model_thresholds) == 1:
        threshold_value = next(iter(model_thresholds.values()))
        threshold_y = top + (1 - float(threshold_value)) * (height - top - bottom)
        svg_parts.append(f'<line x1="{left}" y1="{threshold_y:.1f}" x2="{width-right}" y2="{threshold_y:.1f}" stroke="#d47b20" stroke-dasharray="5 4"/>')
    svg_parts.append(f'<polyline points="{points}" fill="none" stroke="#155a49" stroke-width="2.4"/>')
    x_start, x_end = ("Image", "Image") if result.get("media_type") == "image" else ("0s", f"{duration:.1f}s")
    svg_parts.append(
        f'<text x="{left}" y="{height-7}" fill="#66746e" font-size="11">{x_start}</text>'
        f'<text x="{width-right}" y="{height-7}" text-anchor="end" fill="#66746e" font-size="11">{x_end}</text>'
    )

    job_id = html.escape(path.parent.name, quote=True)
    event_rows, thumbnails, seen_evidence = [], [], set()
    for name, payload in configurations.items():
        for alert in payload["alerts"]:
            filename = alert.get("evidence_file")
            link = f'/api/jobs/{job_id}/evidence/{html.escape(filename, quote=True)}' if filename else ""
            evidence_cell = f'<a href="{link}">Open</a>' if link else "?"
            event_rows.append(
                f'<tr><td>{html.escape(name.replace("_", " ").title())}</td>'
                f'<td>{html.escape(str(alert.get("model_label", "Model")))}</td>'
                f'<td>{html.escape(str(alert["class_name"]))}</td>'
                f'<td>{float(alert["alert_time"]):.2f}s</td>'
                f'<td>{float(alert["episode_start"]):.2f}?{float(alert["episode_end"]):.2f}s</td>'
                f'<td>{float(alert["peak_conf"]):.3f}</td><td>{evidence_cell}</td></tr>'
            )
            if filename and filename not in seen_evidence:
                seen_evidence.add(filename)
                thumbnails.append(
                    f'<a class="thumb" href="{link}"><img src="{link}" alt="Annotated model evidence">'
                    f'<span>{html.escape(str(alert.get("model_label", "Model")))} ? {float(alert["peak_time"]):.2f}s</span></a>'
                )
    event_body = "\n".join(event_rows) or '<tr><td colspan="7">No candidate events in the listed configurations.</td></tr>'
    thumbnails_body = "\n".join(thumbnails) or '<p>No candidate evidence frames are available.</p>'

    current_settings_html = ""
    if result.get("current_settings"):
        current = result["current_settings"]
        current_settings_html = (
            f"<p class='meta'>Latest filters: score minimums {html.escape(score_threshold_text)}; "
            f"persistence {float(current['persistence_s']):.2f}s; gap {float(current['gap_s']):.2f}s.</p>"
        )
    media_details = (
        f"Still image ? {result['video']['width']}?{result['video']['height']}"
        if result.get("media_type") == "image"
        else f"Video ? {result['video']['duration_s']:.2f}s ? {result['video']['width']}?{result['video']['height']} ? {result['video']['fps']:.2f} fps"
    )
    model_names = ", ".join(
        html.escape(str(item.get("label", item.get("model_file", "Model"))))
        for item in result.get("models", [])
    ) or html.escape(str(result["model"].get("model_file", "Model")))
    document = f"""<!doctype html><html><head><meta charset="utf-8"><title>SceneScope Threat Review</title>
<style>body{{font:15px Arial,sans-serif;max-width:1000px;margin:36px auto;padding:0 18px;color:#172a27}}table{{border-collapse:collapse;width:100%;margin:12px 0 28px}}td,th{{padding:9px;border:1px solid #d9dfd9;text-align:left;font-size:13px}}th{{background:#f3f5f1}}.notice{{background:#fff3dc;padding:14px;border-left:4px solid #d88900}}.chart{{width:100%;height:auto;border:1px solid #e2e6df;border-radius:8px}}.meta{{color:#66746e;font-size:13px}}.thumbs{{display:flex;flex-wrap:wrap;gap:12px}}.thumb{{width:190px;color:#27604f;text-decoration:none;font-size:11px}}.thumb img{{display:block;width:100%;border-radius:6px;margin-bottom:5px}}@media print{{body{{margin:0 auto}}a{{color:#172a27}}}}</style></head>
<body><h1>SceneScope Threat Review</h1><p class="meta">{media_details}. Analyzed frames: {result['inference_timing']['sample_count']}.</p>
<p class="meta">Analysis modules: {model_names}. Device: {html.escape(str(result['model'].get('device', 'unknown')))}.</p>
<p class="meta">Per-model score minimums: {html.escape(score_threshold_text)}; persistence: {float(shown_settings['persistence_s']):.2f}s; detection gap: {float(shown_settings['gap_s']):.2f}s. Scores are not probabilities.</p>
<p class="meta">Low-light Weapon preprocessing: {'enabled (experimental)' if result.get('settings', {}).get('low_light_weapon_assist') else 'off'}.</p>
{current_settings_html}
<h2>Model-based media summary</h2><p>{summary_html}</p><p class="meta">This summary reports model labels and scores. It does not establish identity, cause, intent, medical condition, or real-world threat.</p>
<p class="notice"><strong>Visual review aid. Model detections can be wrong and are not emergency warnings or professional assessments.</strong></p>
<h2>Detection timeline</h2><svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="Confidence over media time">{''.join(svg_parts)}</svg>
<h2>Detected labels</h2><table><thead><tr><th>Module</th><th>Label</th><th>Boxes above threshold</th></tr></thead><tbody>{class_body}</tbody></table>
<h2>Configuration comparison</h2><table><thead><tr><th>Configuration</th><th>Candidate episodes</th><th>Filtered detections</th></tr></thead><tbody>{comparison_body}</tbody></table>
<h2>Candidate events</h2><table><thead><tr><th>Configuration</th><th>Module</th><th>Label</th><th>Candidate time</th><th>Episode</th><th>Peak score</th><th>Evidence</th></tr></thead><tbody>{event_body}</tbody></table>
<h2>Evidence frames</h2><div class="thumbs">{thumbnails_body}</div>
<p class="meta">Results describe only this input and selected model run; they are not general accuracy estimates. Scores are not calibrated probabilities. Review the original media with appropriate professional judgment.</p></body></html>"""
    path.write_text(document, encoding="utf-8")
