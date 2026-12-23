from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np


MAX_WIDTH = 640
MAX_FRAMES = 150
MAX_WINDOW_S = 6.0
_EPSILON = 1e-6
_SATURATION_VALUE = 250


def load_calibration(path: Path, manifest_path: Path | None = None) -> dict[str, Any] | None:
    """Load an evaluation-produced calibration file; never supply fallback thresholds."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or value.get("calibration_status") != "calibrated" or not isinstance(value.get("demotion_thresholds"), dict):
        return None
    required = ("max_flicker_ratio", "max_nonrigid_residual_ratio", "max_light_coupling")
    if any(not isinstance(value["demotion_thresholds"].get(key), (int, float)) or not math.isfinite(float(value["demotion_thresholds"][key])) for key in required):
        return None
    gates = value.get("quality_gates")
    if not isinstance(gates, dict):
        return None
    for key, minimum in (("min_frames", 3), ("min_roi_area_px", 16)):
        try:
            gate_value = float(gates[key])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(gate_value) or gate_value < minimum:
            return None
    for key in ("min_light_power_ratio", "min_ring_noise_std"):
        try:
            gate_value = float(gates[key])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(gate_value) or gate_value < 0:
            return None
    summary = value.get("calibration_summary")
    counts = value.get("class_counts")
    try:
        retained = float(summary["real_flame_retention"])
        real_count = int(summary["real_flame_clips"])
        retained_count = int(summary["real_flame_retained"])
        required_counts = {
            name: int(counts[name]) for name in ("real_flame", "static_picture", "printed_photo")
        }
    except (KeyError, TypeError, ValueError):
        return None
    if (
        not math.isfinite(retained) or retained < 0.95 or real_count <= 0
        or real_count != required_counts["real_flame"]
        or any(count <= 0 for count in required_counts.values())
        or not 0 <= retained_count <= real_count
        or not math.isclose(retained, retained_count / real_count, rel_tol=1e-6, abs_tol=1e-6)
    ):
        return None
    if value.get("calibration_split_only") is not True:
        return None
    if manifest_path is not None:
        try:
            import hashlib
            current_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        except OSError:
            return None
        if value.get("manifest_sha256") != current_hash:
            return None
    return value


def _finite(value: float | None) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)


def _correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if first.size < 3 or second.size != first.size:
        return None
    a = first.astype(np.float64) - float(np.mean(first))
    b = second.astype(np.float64) - float(np.mean(second))
    denominator = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    if denominator <= _EPSILON:
        return None
    return float(np.clip(np.sum(a * b) / denominator, -1.0, 1.0))


def _highpass(series: Sequence[float]) -> np.ndarray:
    values = np.asarray(series, dtype=np.float64)
    if values.size < 3:
        return values - np.mean(values) if values.size else values
    padded = np.pad(values, (1, 1), mode="edge")
    baseline = (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0
    return values - baseline


def _safe_roi(roi_box: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    if len(roi_box) != 4:
        return 0, 0, 0, 0
    x1, y1, x2, y2 = (int(round(float(value))) for value in roi_box)
    x1, x2 = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
    y1, y2 = sorted((max(0, min(height, y1)), max(0, min(height, y2))))
    return x1, y1, x2, y2


def _candidate_background_patches(
    gray_frames: list[np.ndarray], roi: tuple[int, int, int, int],
) -> list[tuple[int, int, int, int]]:
    height, width = gray_frames[0].shape
    x1, y1, x2, y2 = roi
    patch_width, patch_height = x2 - x1, y2 - y1
    if patch_width < 1 or patch_height < 1 or patch_width > width or patch_height > height:
        return []
    xs = sorted(set((0, max(0, width - patch_width), max(0, min(width - patch_width, (width - patch_width) // 2)))) )
    ys = sorted(set((0, max(0, height - patch_height), max(0, min(height - patch_height, (height - patch_height) // 2)))) )
    candidates: list[tuple[int, int, int, int]] = []
    for y in ys:
        for x in xs:
            if x < x2 and x + patch_width > x1 and y < y2 and y + patch_height > y1:
                continue
            box = (x, y, x + patch_width, y + patch_height)
            if box not in candidates:
                candidates.append(box)

    scored = []
    for box in candidates:
        bx1, by1, bx2, by2 = box
        stack = np.stack([frame[by1:by2, bx1:bx2] for frame in gray_frames])
        saturation = float(np.mean(stack >= _SATURATION_VALUE))
        temporal_motion = float(np.mean(np.abs(np.diff(stack.astype(np.float32), axis=0)))) if len(stack) > 1 else 0.0
        scored.append((saturation, temporal_motion, box))
    scored.sort(key=lambda item: (item[0], item[1]))
    # Ranking selects the least saturated and least moving matched patches without
    # turning an unmeasured visual cutoff into an alert decision threshold.
    selected = [box for saturation, _, box in scored if saturation == 0.0][:3]
    return selected if len(selected) >= 2 else []


def _masked_means(stack: np.ndarray, mask: np.ndarray) -> np.ndarray:
    count = int(np.count_nonzero(mask))
    if count == 0:
        return np.zeros(stack.shape[0], dtype=np.float64)
    return np.mean(stack[:, mask], axis=1, dtype=np.float64)


def _ring_masks(shape: tuple[int, int], roi: tuple[int, int, int, int]) -> dict[str, np.ndarray]:
    height, width = shape
    x1, y1, x2, y2 = roi
    box_size = max(x2 - x1, y2 - y1)
    rings: dict[str, np.ndarray] = {}
    previous = np.zeros((height, width), dtype=bool)
    for multiplier in (0.5, 1.0, 2.0):
        margin = max(1, int(round(box_size * multiplier)))
        left, right = max(0, x1 - margin), min(width, x2 + margin)
        top, bottom = max(0, y1 - margin), min(height, y2 + margin)
        outer = np.zeros((height, width), dtype=bool)
        outer[top:bottom, left:right] = True
        rings[f"{multiplier:g}"] = outer & ~previous
        previous = outer
    inside = np.zeros((height, width), dtype=bool)
    inside[y1:y2, x1:x2] = True
    return {key: mask & ~inside for key, mask in rings.items()}


def _draw_series(values: Sequence[float], path: Path, title: str, second: Sequence[float] | None = None) -> bool:
    canvas = np.full((240, 720, 3), 250, dtype=np.uint8)
    cv2.putText(canvas, title[:72], (18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (35, 55, 48), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (42, 42), (700, 210), (218, 223, 219), 1)
    series = [np.asarray(values, dtype=np.float64)]
    colors = [(37, 116, 85)]
    if second is not None:
        series.append(np.asarray(second, dtype=np.float64))
        colors.append((225, 133, 42))
    finite_values = np.concatenate([row[np.isfinite(row)] for row in series if row.size]) if any(row.size for row in series) else np.asarray([0.0])
    if finite_values.size == 0:
        finite_values = np.asarray([0.0])
    low, high = float(np.min(finite_values)), float(np.max(finite_values))
    span = max(high - low, _EPSILON)
    for row, color in zip(series, colors):
        if row.size < 2:
            continue
        points = []
        for index, value in enumerate(row):
            x = 44 + round(index * 654 / max(1, row.size - 1))
            y = 207 - round((float(value) - low) / span * 160)
            points.append((x, y))
        cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
    if second is not None:
        cv2.putText(canvas, "ROI", (50, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[0], 1, cv2.LINE_AA)
        cv2.putText(canvas, "Background", (108, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[1], 1, cv2.LINE_AA)
    return bool(cv2.imwrite(str(path), canvas))


def _write_diagnostics(
    frames: list[np.ndarray],
    roi: tuple[int, int, int, int],
    flicker_roi: np.ndarray,
    flicker_background: np.ndarray,
    residual_map: np.ndarray,
    cell_correlations: list[dict[str, float]],
    diagnostics_dir: Path | None,
    prefix: str,
) -> dict[str, str]:
    if diagnostics_dir is None:
        return {}
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = re.sub(r"[^A-Za-z0-9_-]", "_", prefix)[:50] or "clip"
    files: dict[str, str] = {}
    flicker_path = diagnostics_dir / f"{safe_prefix}_flicker.png"
    if _draw_series(flicker_roi, flicker_path, "High-pass luminance: ROI and background", flicker_background):
        files["flicker_plot"] = flicker_path.name

    residual = residual_map
    if residual.size:
        normalized = cv2.normalize(residual.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        residual_color = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
        residual_path = diagnostics_dir / f"{safe_prefix}_residual.png"
        if cv2.imwrite(str(residual_path), residual_color):
            files["alignment_residual"] = residual_path.name

    if frames:
        frame = frames[len(frames) // 2].copy()
        x1, y1, x2, y2 = roi
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        overlay = frame.copy()
        height, width = frame.shape[:2]
        cell_size_x, cell_size_y = max(1, width // 8), max(1, height // 8)
        for cell in cell_correlations:
            cx, cy, corr = int(cell["x"]), int(cell["y"]), float(cell["correlation"])
            color = (20, 60, 230) if corr > 0 else (230, 110, 20)
            cv2.rectangle(overlay, (cx, cy), (min(width, cx + cell_size_x), min(height, cy + cell_size_y)), color, -1)
        frame = cv2.addWeighted(overlay, 0.24, frame, 0.76, 0)
        coupling_path = diagnostics_dir / f"{safe_prefix}_coupling.png"
        if cv2.imwrite(str(coupling_path), frame):
            files["light_coupling"] = coupling_path.name
    return files


def measure_liveness(
    frames: Sequence[np.ndarray],
    roi_box: Sequence[float],
    fps: float,
    *,
    diagnostics_dir: Path | None = None,
    prefix: str = "episode",
    progress: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Measure temporal flame cues from native-rate frames. No classifier cutoffs live here."""
    if not frames or fps <= 0:
        return {
            "frames_used": 0, "effective_fps": _finite(fps), "roi_area_px": 0,
            "roi_area_fraction": None, "features": {}, "testable": {},
            "warnings": ["No usable native-rate frames were available for measurement."],
            "diagnostic_files": {},
        }
    first = frames[0]
    if first is None or first.size == 0:
        return {
            "frames_used": 0, "effective_fps": _finite(fps), "roi_area_px": 0,
            "roi_area_fraction": None, "features": {}, "testable": {},
            "warnings": ["The selected frame window could not be decoded."],
            "diagnostic_files": {},
        }
    original_height, original_width = first.shape[:2]
    max_by_duration = max(2, int(math.floor(MAX_WINDOW_S * fps)))
    frames_limit = min(MAX_FRAMES, max_by_duration)
    prepared = []
    scale = min(1.0, MAX_WIDTH / max(1, original_width))
    for frame in frames[:frames_limit]:
        if frame is None or frame.size == 0:
            continue
        if frame.ndim == 2:
            gray = frame
            color = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            color = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        else:
            color = frame
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale < 1.0:
            target = (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale)))
            color = cv2.resize(color, target, interpolation=cv2.INTER_AREA)
            gray = cv2.resize(gray, target, interpolation=cv2.INTER_AREA)
        prepared.append((color, gray))
    if not prepared:
        return {
            "frames_used": 0, "effective_fps": _finite(fps), "roi_area_px": 0,
            "roi_area_fraction": None, "features": {}, "testable": {},
            "warnings": ["The selected frame window could not be decoded."],
            "diagnostic_files": {},
        }

    colors = [item[0] for item in prepared]
    gray_frames = [item[1] for item in prepared]
    height, width = gray_frames[0].shape
    factor_x, factor_y = width / max(1, original_width), height / max(1, original_height)
    original_roi = _safe_roi(roi_box, original_width, original_height)
    roi = _safe_roi((original_roi[0] * factor_x, original_roi[1] * factor_y, original_roi[2] * factor_x, original_roi[3] * factor_y), width, height)
    x1, y1, x2, y2 = roi
    roi_width, roi_height = x2 - x1, y2 - y1
    roi_area = roi_width * roi_height
    area_fraction = roi_area / max(1, width * height)
    warnings: list[str] = []
    if roi_area < 16:
        warnings.append("The ROI is too small for stable spatial measurements.")

    gray_stack = np.stack(gray_frames).astype(np.float32)
    saturation_stack = np.stack([np.max(color, axis=2) >= _SATURATION_VALUE for color in colors])
    saturation_fraction = float(np.mean(saturation_stack[:, y1:y2, x1:x2])) if roi_area else 1.0
    global_series = np.mean(gray_stack, axis=(1, 2), dtype=np.float64)
    exposure = {
        "global_mean_std": _finite(float(np.std(global_series))),
        "global_mean_drift": _finite(float(global_series[-1] - global_series[0])) if len(global_series) > 1 else 0.0,
        "global_mean_step_std": _finite(float(np.std(np.diff(global_series)))) if len(global_series) > 1 else 0.0,
    }
    patch_boxes = _candidate_background_patches(gray_frames, roi)
    if roi_area:
        roi_series = _masked_means(gray_stack, np.pad(np.ones((roi_height, roi_width), dtype=bool), ((y1, height - y2), (x1, width - x2))))
    else:
        roi_series = np.zeros(len(gray_stack), dtype=np.float64)
    if patch_boxes:
        patch_series = []
        for px1, py1, px2, py2 in patch_boxes:
            mask = np.zeros((height, width), dtype=bool)
            mask[py1:py2, px1:px2] = True
            patch_series.append(_masked_means(gray_stack, mask))
        background_series = np.mean(np.stack(patch_series), axis=0)
        background_source = "matched_low_motion_patches"
    else:
        outside = np.ones((height, width), dtype=bool)
        if roi_area:
            outside[y1:y2, x1:x2] = False
        background_series = _masked_means(gray_stack, outside)
        background_source = "outside_roi_fallback"
        warnings.append("No matched background patch was available; used the outside-ROI mean.")

    roi_hp, background_hp = _highpass(roi_series), _highpass(background_series)
    flicker_roi = float(np.std(roi_hp)) if len(roi_hp) else 0.0
    flicker_background = float(np.std(background_hp)) if len(background_hp) else 0.0
    flicker_testable = len(gray_stack) >= 3 and roi_area >= 16 and saturation_fraction < 1.0 and flicker_background > _EPSILON
    flicker_ratio = flicker_roi / flicker_background if flicker_testable else None

    # Align each full frame pair so camera motion is shared by the ROI and background.
    residual_roi_values: list[float] = []
    residual_background_values: list[float] = []
    residual_maps: list[np.ndarray] = []
    alignment_success = 0
    alignment_width = min(320, width)
    alignment_scale = alignment_width / max(1, width)
    alignment_height = max(1, round(height * alignment_scale))
    alignment_scale_x = alignment_width / max(1, width)
    alignment_scale_y = alignment_height / max(1, height)
    pair_count = max(1, len(gray_frames) - 1)
    progress_stride = max(1, pair_count // 30)
    background_masks = []
    for px1, py1, px2, py2 in patch_boxes:
        patch_mask = np.zeros((height, width), dtype=bool)
        patch_mask[py1:py2, px1:px2] = True
        background_masks.append(patch_mask)
    if not background_masks:
        fallback_mask = np.ones((height, width), dtype=bool)
        if roi_area:
            fallback_mask[y1:y2, x1:x2] = False
        background_masks = [fallback_mask]
    roi_mask = np.zeros((height, width), dtype=bool)
    if roi_area:
        roi_mask[y1:y2, x1:x2] = True
    for pair_index, (previous, current) in enumerate(zip(gray_frames[:-1], gray_frames[1:]), start=1):
        warp = np.eye(2, 3, dtype=np.float32)
        aligned = current
        try:
            previous_small = cv2.resize(previous, (alignment_width, alignment_height), interpolation=cv2.INTER_AREA)
            current_small = cv2.resize(current, (alignment_width, alignment_height), interpolation=cv2.INTER_AREA)
            _, warp = cv2.findTransformECC(
                previous_small, current_small, warp, cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 1e-4), None, 1,
            )
            # Convert the small-image transform back to the measurement resolution.
            warp[0, 1] *= alignment_scale_y / max(alignment_scale_x, _EPSILON)
            warp[1, 0] *= alignment_scale_x / max(alignment_scale_y, _EPSILON)
            warp[0, 2] /= max(alignment_scale_x, _EPSILON)
            warp[1, 2] /= max(alignment_scale_y, _EPSILON)
            aligned = cv2.warpAffine(current, warp, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
            alignment_success += 1
        except cv2.error:
            warnings.append("Some adjacent frames could not be aligned; raw frame differences were used for those pairs.")
        delta = np.abs(previous.astype(np.float32) - aligned.astype(np.float32))
        if roi_area:
            residual_roi_values.append(float(np.mean(delta[roi_mask])))
            residual_maps.append(delta[y1:y2, x1:x2])
        patch_values = [float(np.mean(delta[mask])) for mask in background_masks if np.any(mask)]
        if patch_values:
            residual_background_values.append(float(np.median(patch_values)))
        if progress and (pair_index % progress_stride == 0 or pair_index == pair_count):
            progress(0.12 + 0.76 * pair_index / pair_count)
    roi_residual = float(np.mean(residual_roi_values)) if residual_roi_values else None
    background_residual = float(np.mean(residual_background_values)) if residual_background_values else None
    residual_testable = len(gray_frames) >= 2 and roi_area >= 16 and saturation_fraction < 1.0 and background_residual is not None and background_residual > _EPSILON
    residual_ratio = roi_residual / background_residual if residual_testable and roi_residual is not None else None
    residual_map = np.mean(np.stack(residual_maps), axis=0) if residual_maps else np.zeros((0, 0), dtype=np.float32)

    ring_masks = _ring_masks((height, width), roi) if roi_area else {}
    unsaturated = ~np.any(saturation_stack, axis=0)
    global_hp = _highpass(global_series)
    roi_detrended = roi_hp - global_hp
    ring_correlations: dict[str, float | None] = {}
    ring_noise = []
    for name, mask in ring_masks.items():
        valid = mask & unsaturated
        values = _masked_means(gray_stack, valid)
        detrended = _highpass(values) - global_hp
        ring_noise.append(float(np.std(detrended)) if np.any(valid) else 0.0)
        ring_correlations[name] = _correlation(roi_detrended, detrended) if np.count_nonzero(valid) else None
    max_correlation = max((value for value in ring_correlations.values() if value is not None), default=None)
    ring_power = float(max(ring_noise, default=0.0))
    power_ratio = ring_power / float(np.std(roi_detrended)) if np.std(roi_detrended) > _EPSILON else None
    coupling_testable = len(gray_stack) >= 3 and roi_area >= 16 and any(np.any(mask & unsaturated) for mask in ring_masks.values()) and max_correlation is not None and ring_power > _EPSILON
    if not coupling_testable:
        warnings.append("Surrounding-light coupling was not testable because usable ROI/ring variation was insufficient.")

    cell_correlations: list[dict[str, float]] = []
    cell_width, cell_height = max(1, width // 8), max(1, height // 8)
    outer_mask = ring_masks.get("2", np.zeros((height, width), dtype=bool))
    for cy in range(0, height, cell_height):
        for cx in range(0, width, cell_width):
            cell = np.zeros((height, width), dtype=bool)
            cell[cy:min(height, cy + cell_height), cx:min(width, cx + cell_width)] = True
            valid = cell & outer_mask & unsaturated
            if np.count_nonzero(valid) < 4:
                continue
            series = _highpass(_masked_means(gray_stack, valid)) - global_hp
            corr = _correlation(roi_detrended, series)
            if corr is not None:
                cell_correlations.append({"x": float(cx), "y": float(cy), "correlation": float(corr)})

    flame_areas: list[float] = []
    overlap_changes: list[float] = []
    prior_mask = None
    if roi_area:
        expand_x, expand_y = max(1, roi_width // 4), max(1, roi_height // 4)
        ex1, ey1 = max(0, x1 - expand_x), max(0, y1 - expand_y)
        ex2, ey2 = min(width, x2 + expand_x), min(height, y2 + expand_y)
        for color in colors:
            hsv = cv2.cvtColor(color[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2HSV)
            hue, saturation, value = cv2.split(hsv)
            mask = ((hue <= 28) | (hue >= 170)) & (saturation >= 70) & (value >= 100)
            flame_areas.append(float(np.count_nonzero(mask)))
            if prior_mask is not None:
                union = int(np.count_nonzero(mask | prior_mask))
                intersection = int(np.count_nonzero(mask & prior_mask))
                overlap_changes.append(1.0 - intersection / union if union else 0.0)
            prior_mask = mask
    area_mean = float(np.mean(flame_areas)) if flame_areas else 0.0
    shape_cv = float(np.std(flame_areas) / area_mean) if area_mean > _EPSILON else None
    shape_variation = float(np.mean(overlap_changes)) if overlap_changes else None
    shape_testable = len(gray_frames) >= 2 and area_mean > 0 and len(overlap_changes) > 0

    features = {
        "flicker_ratio": _finite(flicker_ratio),
        "flicker_roi_std": _finite(flicker_roi),
        "flicker_background_std": _finite(flicker_background),
        "background_source": background_source,
        "nonrigid_residual_ratio": _finite(residual_ratio),
        "nonrigid_roi_residual": _finite(roi_residual),
        "nonrigid_background_residual": _finite(background_residual),
        "alignment_success_pairs": alignment_success,
        "light_coupling": {
            "ring_correlations": ring_correlations,
            "max_correlation": _finite(max_correlation),
            "power_ratio": _finite(power_ratio),
            "ring_noise_std": _finite(ring_power),
            "cell_correlations": cell_correlations,
        },
        "shape_variation": {"area_coefficient_of_variation": _finite(shape_cv), "mean_one_minus_iou": _finite(shape_variation)},
    }
    testable = {
        "flicker_ratio": bool(flicker_testable),
        "nonrigid_residual": bool(residual_testable),
        "light_coupling": bool(coupling_testable),
        "shape_variation": bool(shape_testable),
    }
    diagnostic_files = _write_diagnostics(
        colors, roi, roi_hp, background_hp, residual_map, cell_correlations, diagnostics_dir, prefix,
    )
    if progress:
        progress(1.0)
    return {
        "frames_used": len(gray_frames),
        "effective_fps": _finite(fps),
        "window_duration_s": round((len(gray_frames) - 1) / fps, 4) if fps > 0 and len(gray_frames) > 1 else 0.0,
        "roi_area_px": int(roi_area),
        "roi_area_fraction": _finite(area_fraction),
        "saturation_fraction": _finite(saturation_fraction),
        "exposure_stability": exposure,
        "features": features,
        "testable": testable,
        "warnings": list(dict.fromkeys(warnings)),
        "diagnostic_files": diagnostic_files,
    }


def decide(features: dict[str, Any], calibration: dict[str, Any] | None) -> dict[str, Any]:
    """Apply only data-derived thresholds stored in calibration.json."""
    if not calibration or not isinstance(calibration.get("demotion_thresholds"), dict):
        return {"verdict": "not_calibrated", "level": None, "reasons": ["Measurements only; calibration thresholds are unavailable, so alert filtering is unchanged."]}
    if calibration.get("calibration_status") == "measure_only":
        return {"verdict": "not_calibrated", "level": None, "reasons": ["Calibration could not satisfy the fire-retention constraint; alert filtering is unchanged."]}
    gates = calibration.get("quality_gates") or {}
    testable = features.get("testable", {})
    required = ("flicker_ratio", "nonrigid_residual", "light_coupling")
    if any(not testable.get(key, False) for key in required):
        return {"verdict": "inconclusive", "level": None, "reasons": ["One or more required motion or lighting measurements were not testable; the alert remains visible."]}
    if int(features.get("frames_used", 0)) < int(gates.get("min_frames", 0)):
        return {"verdict": "inconclusive", "level": None, "reasons": ["The frame window is shorter than the calibration quality gate; the alert remains visible."]}
    if float(features.get("roi_area_px") or 0) < float(gates.get("min_roi_area_px", 0)):
        return {"verdict": "inconclusive", "level": None, "reasons": ["The selected region is smaller than the calibration quality gate; the alert remains visible."]}
    values = features.get("features", {})
    coupling = values.get("light_coupling", {})
    flicker = values.get("flicker_ratio")
    residual = values.get("nonrigid_residual_ratio")
    light = coupling.get("max_correlation")
    thresholds = calibration["demotion_thresholds"]
    if any(value is None for value in (flicker, residual, light)):
        return {"verdict": "inconclusive", "level": None, "reasons": ["A required feature value is unavailable; the alert remains visible."]}
    power_ratio = coupling.get("power_ratio")
    ring_noise = coupling.get("ring_noise_std")
    minimum_power = gates.get("min_light_power_ratio")
    minimum_ring_noise = gates.get("min_ring_noise_std")
    if (
        power_ratio is None or ring_noise is None
        or (minimum_power is not None and float(power_ratio) < float(minimum_power))
        or (minimum_ring_noise is not None and float(ring_noise) < float(minimum_ring_noise))
    ):
        return {"verdict": "inconclusive", "level": None, "reasons": ["Surrounding-light variation is too weak for a reliable coupling comparison; the alert remains visible."]}
    static_picture = (
        float(flicker) <= float(thresholds["max_flicker_ratio"])
        and float(residual) <= float(thresholds["max_nonrigid_residual_ratio"])
        and float(light) <= float(thresholds["max_light_coupling"])
    )
    if static_picture:
        return {"verdict": "static_picture", "level": 1, "reasons": ["All calibrated motion and surrounding-light cues fall in the static-picture range."]}
    positive = calibration.get("positive_thresholds") or {}
    live_motion = (
        (positive.get("min_flicker_ratio") is not None and float(flicker) >= float(positive["min_flicker_ratio"]))
        or (positive.get("min_nonrigid_residual_ratio") is not None and float(residual) >= float(positive["min_nonrigid_residual_ratio"]))
    )
    if live_motion:
        coupling_threshold = positive.get("min_light_coupling")
        if coupling_threshold is not None and float(light) >= float(coupling_threshold):
            return {"verdict": "live_motion_scene_reacts", "level": 3, "reasons": ["Motion is present and the calibrated surrounding-light cue changes in sync."]}
        return {"verdict": "live_motion", "level": 2, "reasons": ["Motion cues are present; the result is not a confirmation."]}
    return {"verdict": "inconclusive", "level": None, "reasons": ["The measured cues do not clearly separate a live flame from a displayed picture; the alert remains visible."]}
