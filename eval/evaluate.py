from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import numpy as np
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.alert_engine import compute_alerts
from app.liveness import decide as decide_liveness, load_calibration
from liveness_eval_utils import normalized_bool, read_features, read_manifest, validate_pair_splits
from run_inference import file_key


CONFIDENCES = [round(0.10 + 0.05 * i, 2) for i in range(17)]
PERSISTENCES = [0, 1, 2, 3, 5]


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    if total <= 0:
        return None, None
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def bootstrap_rate(clips: list[dict], seed: int = 42, samples: int = 2000) -> tuple[float | None, float | None]:
    if not clips:
        return None, None
    rng = random.Random(seed)
    rates = []
    for _ in range(samples):
        draw = [rng.choice(clips) for _ in clips]
        minutes = sum(item["duration_s"] for item in draw) / 60
        if minutes > 0:
            rates.append(sum(item["false_alerts"] for item in draw) / minutes * 10)
    if not rates:
        return None, None
    rates.sort()
    return rates[int(0.025 * (len(rates) - 1))], rates[int(0.975 * (len(rates) - 1))]


def _json_zones(row: dict) -> list[dict[str, float]]:
    raw = row.get("zones_json") or ""
    if not raw.strip():
        return []
    zones = json.loads(raw)
    return [{key: float(zone[key]) for key in ("x1", "y1", "x2", "y2")} for zone in zones]


def _load_clips(manifest: Path, cache_dir: Path, split_filter: str | None = None) -> list[dict]:
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    validate_pair_splits(rows)
    clips = []
    for index, row in enumerate(rows, start=2):
        if split_filter is not None and (row.get("split") or "").strip() != split_filter:
            continue
        clip_path = (row.get("clip_path") or "").strip()
        if not clip_path:
            raise ValueError(f"manifest row {index} is missing clip_path")
        cache_file = cache_dir / f"{file_key(clip_path)}.json"
        if not cache_file.is_file():
            raise FileNotFoundError(f"Missing inference cache for {clip_path}; run run_inference.py first")
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
        if cache.get("label") != row.get("label"):
            raise ValueError(f"Cache label does not match manifest for {clip_path}; rerun inference")
        duration = float(cache["video"]["duration_s"])
        onset_text = (row.get("fire_onset_s") or "").strip()
        onset = float(onset_text) if onset_text else None
        label = (row.get("label") or "").strip()
        if label not in {"fire", "no_fire"} or (label == "fire" and onset is None):
            raise ValueError(f"Invalid label/onset in manifest row {index}")
        clips.append({
            **row,
            "manifest_row": index,
            "label": label,
            "scene_type": (row.get("scene_type") or "").strip(),
            "split": (row.get("split") or "").strip(),
            "ambient": (row.get("ambient") or "unknown").strip() or "unknown",
            "pair_id": (row.get("pair_id") or "").strip(),
            "fire_onset_s": onset,
            "duration_s": duration,
            "raw_detections": cache.get("raw_detections", []),
            "model_sha256": cache.get("model_sha256", ""),
            "zones": _json_zones(row),
            "in_training_set": (row.get("in_training_set") or "unknown").strip().lower(),
        })
    return clips


def alerts_for_api_logic(detections: list[dict], conf: float, persistence: float, zones: list[dict], gap_s: float = 1.0) -> dict:
    """Same pure alert function as the API; kept public for cross-layer tests."""
    return compute_alerts(detections, conf, persistence, gap_s, zones).to_dict()


def evaluate_group(clips: list[dict], conf: float, persistence: float, use_zones: bool, onset_tolerance: float) -> dict:
    no_fire_rows = []
    fire_total = fire_recalled = 0
    all_alerts = true_alerts = 0
    fire_pre_onset_false_alerts = 0
    delays: list[float] = []
    evaluated = []
    for clip in clips:
        zones = clip["zones"] if use_zones else []
        output = compute_alerts(clip["raw_detections"], conf, persistence, 1.0, zones)
        times = [alert.alert_time for alert in output.alerts]
        all_alerts += len(times)
        if clip["label"] == "no_fire":
            false_count = len(times)
            no_fire_rows.append({"false_alerts": false_count, "duration_s": clip["duration_s"]})
            true_for_clip = []
        else:
            onset = float(clip["fire_onset_s"])
            true_for_clip = [t for t in times if t >= onset]
            true_alerts += len(true_for_clip)
            fire_total += 1
            valid_for_recall = [t for t in times if t >= onset - onset_tolerance]
            if valid_for_recall:
                fire_recalled += 1
                delays.append(min(valid_for_recall) - onset)
            # Any alert before the annotated onset is a false alert, including
            # early alerts within the recall tolerance window.
            false_count = sum(t < onset for t in times)
            fire_pre_onset_false_alerts += false_count
        evaluated.append({
            **clip,
            "alerts": times,
            "false_alerts": false_count,
            "true_alerts": len(true_for_clip),
            "fire_recalled": bool(clip["label"] == "fire" and any(t >= float(clip["fire_onset_s"]) - onset_tolerance for t in times)),
        })

    no_fire_minutes = sum(item["duration_s"] for item in no_fire_rows) / 60
    no_fire_false_count = sum(item["false_alerts"] for item in no_fire_rows)
    no_fire_rate = no_fire_false_count / no_fire_minutes * 10 if no_fire_minutes else None
    no_fire_clip_alerts = sum(item["false_alerts"] > 0 for item in no_fire_rows)
    recall_low, recall_high = wilson(fire_recalled, fire_total)
    fpr_low, fpr_high = wilson(no_fire_clip_alerts, len(no_fire_rows))
    precision_low, precision_high = wilson(true_alerts, all_alerts)
    boot_low, boot_high = bootstrap_rate(no_fire_rows)
    return {
        "clip_count": len(clips),
        "no_fire_clips": len(no_fire_rows),
        "fire_clips": fire_total,
        "false_alerts_no_fire": no_fire_false_count,
        "false_alerts_before_onset_fire_clips": fire_pre_onset_false_alerts,
        "false_alerts_all_clips": no_fire_false_count + fire_pre_onset_false_alerts,
        "no_fire_minutes": round(no_fire_minutes, 4),
        "false_alerts_per_10min": no_fire_rate,
        "false_alert_rate_ci_low": boot_low,
        "false_alert_rate_ci_high": boot_high,
        "no_fire_clips_with_alert": no_fire_clip_alerts,
        "no_fire_clip_alert_share": no_fire_clip_alerts / len(no_fire_rows) if no_fire_rows else None,
        "no_fire_clip_ci_low": fpr_low,
        "no_fire_clip_ci_high": fpr_high,
        "fire_clip_recall_count": fire_recalled,
        "fire_clip_recall": fire_recalled / fire_total if fire_total else None,
        "fire_recall_ci_low": recall_low,
        "fire_recall_ci_high": recall_high,
        "alert_count": all_alerts,
        "true_alert_count": true_alerts,
        "alert_precision": true_alerts / all_alerts if all_alerts else None,
        "alert_precision_ci_low": precision_low,
        "alert_precision_ci_high": precision_high,
        "delay_median_s": median(delays) if delays else None,
        "delay_q1_s": sorted(delays)[int(0.25 * (len(delays) - 1))] if delays else None,
        "delay_q3_s": sorted(delays)[int(0.75 * (len(delays) - 1))] if delays else None,
        "evaluated_clips": evaluated,
    }


def make_rows(clips: list[dict], onset_tolerance: float) -> tuple[list[dict], list[dict]]:
    metric_rows = []
    breakdown_rows = []
    for conf in CONFIDENCES:
        for persistence in PERSISTENCES:
            for use_zones in (False, True):
                row = evaluate_group(clips, conf, persistence, use_zones, onset_tolerance)
                row.pop("evaluated_clips")
                metric_rows.append({"config": "detector_only", "conf": conf, "persistence_s": persistence, "zones": use_zones, **row})
                for dimension in ("category", "in_training_set"):
                    values = defaultdict(list)
                    for clip in clips:
                        label = (clip.get(dimension) or "unknown").strip() or "unknown"
                        values[label].append(clip)
                    for label, subset in values.items():
                        breakdown = evaluate_group(subset, conf, persistence, use_zones, onset_tolerance)
                        breakdown.pop("evaluated_clips")
                        breakdown_rows.append({
                            "config": "detector_only", "dimension": dimension, "group": label, "conf": conf,
                            "persistence_s": persistence, "zones": use_zones, **breakdown,
                        })
    return metric_rows, breakdown_rows


def _feature_input(row: dict[str, str] | None) -> dict | None:
    if not row:
        return None
    def number(key):
        try:
            value = float(row.get(key, ""))
            return value if math.isfinite(value) else None
        except (TypeError, ValueError):
            return None
    return {
        "frames_used": int(float(row.get("frames_used") or 0)),
        "roi_area_px": number("roi_area_px"),
        "testable": {
            "flicker_ratio": normalized_bool(row.get("flicker_testable")),
            "nonrigid_residual": normalized_bool(row.get("nonrigid_testable")),
            "light_coupling": normalized_bool(row.get("light_coupling_testable")),
        },
        "features": {
            "flicker_ratio": number("flicker_ratio"),
            "nonrigid_residual_ratio": number("nonrigid_residual_ratio"),
            "light_coupling": {
                "max_correlation": number("light_coupling_max"),
                "power_ratio": number("light_coupling_power_ratio"),
                "ring_noise_std": number("light_coupling_ring_noise_std"),
            },
        },
    }


def _wilson_fields(successes: int, total: int, prefix: str) -> dict:
    low, high = wilson(successes, total)
    return {
        f"{prefix}_count": successes,
        f"{prefix}_total": total,
        f"{prefix}_share": successes / total if total else None,
        f"{prefix}_wilson_low": low,
        f"{prefix}_wilson_high": high,
    }


def evaluate_liveness_config(
    clips: list[dict],
    feature_rows: dict[int, dict[str, str]],
    calibration: dict,
    onset_tolerance: float,
) -> tuple[dict, list[dict]]:
    """Evaluate detector-only versus calibrated demotion on the held-out test split."""
    evaluated = []
    for clip in clips:
        feature = feature_rows.get(int(clip["manifest_row"]))
        decision = decide_liveness(_feature_input(feature) or {}, calibration)
        zones = clip.get("zones", [])
        alerts = list(compute_alerts(clip["raw_detections"], 0.5, 1.0, 1.0, zones).alerts)
        peak_index = None
        if feature and feature.get("roi_detection_index") not in (None, ""):
            try:
                peak_index = int(feature["roi_detection_index"])
            except ValueError:
                peak_index = None
        after = [alert for alert in alerts if not (decision["verdict"] == "static_picture" and alert.peak_detection_index == peak_index)]
        onset = clip.get("fire_onset_s")
        baseline_event_times = [alert.alert_time for alert in alerts if onset is not None and alert.alert_time >= float(onset) - onset_tolerance]
        after_event_times = [alert.alert_time for alert in after if onset is not None and alert.alert_time >= float(onset) - onset_tolerance]
        evaluated.append({
            **clip,
            "liveness_verdict": decision["verdict"],
            "liveness_testable": decision["verdict"] in {"static_picture", "live_motion", "live_motion_scene_reacts"},
            "baseline_alerts": alerts,
            "alerts_after_liveness": after,
            "baseline_event_time": min(baseline_event_times) if baseline_event_times else None,
            "event_time": min(after_event_times) if after_event_times else None,
        })

    static_clips = [clip for clip in evaluated if clip["scene_type"] in {"static_picture", "printed_photo"}]
    real_clips = [clip for clip in evaluated if clip["scene_type"] == "real_flame"]
    public_clips = [clip for clip in evaluated if clip["scene_type"] == "public_real_fire"]
    replay_clips = [clip for clip in evaluated if clip["scene_type"] == "screen_replay"]
    static_minutes = sum(float(clip["duration_s"]) for clip in static_clips) / 60
    static_before_alerts = sum(len(clip["baseline_alerts"]) for clip in static_clips)
    static_after_alerts = sum(len(clip["alerts_after_liveness"]) for clip in static_clips)
    static_before_rate = static_before_alerts / static_minutes * 10 if static_minutes else None
    static_after_rate = static_after_alerts / static_minutes * 10 if static_minutes else None
    static_bootstrap = bootstrap_rate([
        {"false_alerts": len(clip["alerts_after_liveness"]), "duration_s": float(clip["duration_s"])}
        for clip in static_clips
    ])

    def recall_rows(group):
        before = sum(clip["baseline_event_time"] is not None for clip in group)
        after = sum(clip["event_time"] is not None for clip in group)
        return before, after

    real_before, real_after = recall_rows(real_clips)
    public_before, public_after = recall_rows(public_clips)
    positive = real_clips + public_clips
    positive_before, positive_after = recall_rows(positive)
    paired_delay_changes = [
        clip["event_time"] - clip["baseline_event_time"]
        for clip in positive
        if clip["event_time"] is not None and clip["baseline_event_time"] is not None
    ]
    replay_passes = sum(clip["liveness_verdict"] != "static_picture" for clip in replay_clips)
    testable_count = sum(bool(clip["liveness_testable"]) for clip in evaluated)
    inconclusive_count = len(evaluated) - testable_count
    summary = {
        "config": "persistence + zones + live-flame check",
        "conf": 0.5, "persistence_s": 1, "zones": True,
        "clip_count": len(evaluated),
        "static_picture_printed_photo_minutes": round(static_minutes, 4),
        "static_picture_printed_photo_false_alerts_before": static_before_alerts,
        "static_picture_printed_photo_false_alerts_after": static_after_alerts,
        "static_picture_printed_photo_false_alert_rate_before_per_10min": static_before_rate,
        "static_picture_printed_photo_false_alert_rate_after_per_10min": static_after_rate,
        "static_picture_printed_photo_rate_bootstrap_low": static_bootstrap[0],
        "static_picture_printed_photo_rate_bootstrap_high": static_bootstrap[1],
        "static_picture_printed_photo_clips_with_alert_before": sum(bool(clip["baseline_alerts"]) for clip in static_clips),
        "static_picture_printed_photo_clips_with_alert_after": sum(bool(clip["alerts_after_liveness"]) for clip in static_clips),
        "real_flame_recall_before": real_before / len(real_clips) if real_clips else None,
        "real_flame_recall_after": real_after / len(real_clips) if real_clips else None,
        "public_real_fire_recall_before": public_before / len(public_clips) if public_clips else None,
        "public_real_fire_recall_after": public_after / len(public_clips) if public_clips else None,
        "real_and_public_fire_recall_before": positive_before / len(positive) if positive else None,
        "real_and_public_fire_recall_after": positive_after / len(positive) if positive else None,
        "median_detection_delay_change_s": float(np.median(paired_delay_changes)) if paired_delay_changes else None,
        "delay_change_clip_count": len(paired_delay_changes),
        "screen_replay_pass_rate": replay_passes / len(replay_clips) if replay_clips else None,
        "screen_replay_pass_count": replay_passes, "screen_replay_clip_count": len(replay_clips),
        "screen_replay_known_weakness": "Screen replays may pass because displayed motion can resemble live motion.",
        "liveness_testable_clip_count": testable_count,
        "liveness_inconclusive_clip_count": inconclusive_count,
    }
    summary.update(_wilson_fields(real_after, len(real_clips), "real_flame_recall_after"))
    summary.update(_wilson_fields(public_after, len(public_clips), "public_real_fire_recall_after"))
    summary.update(_wilson_fields(positive_after, len(positive), "combined_real_recall_after"))
    summary.update(_wilson_fields(replay_passes, len(replay_clips), "screen_replay_pass"))
    static_with_alert = sum(bool(clip["alerts_after_liveness"]) for clip in static_clips)
    summary.update(_wilson_fields(static_with_alert, len(static_clips), "static_picture_printed_photo_alert_share_after"))

    breakdowns = []
    dimensions = {
        "ambient": lambda clip: clip.get("ambient") or "unknown",
        "liveness_testability": lambda clip: "testable" if clip["liveness_testable"] else "inconclusive",
    }
    for dimension, key_func in dimensions.items():
        groups: dict[str, list[dict]] = defaultdict(list)
        for clip in evaluated:
            groups[str(key_func(clip))].append(clip)
        for name, subset in sorted(groups.items()):
            statics = [clip for clip in subset if clip["scene_type"] in {"static_picture", "printed_photo"}]
            static_hit = sum(bool(clip["alerts_after_liveness"]) for clip in statics)
            fires = [clip for clip in subset if clip["scene_type"] in {"real_flame", "public_real_fire"}]
            fire_hit = sum(clip["event_time"] is not None for clip in fires)
            row = {
                "config": "persistence + zones + live-flame check",
                "dimension": dimension, "group": name, "clip_count": len(subset),
                "static_photo_alert_clip_share": static_hit / len(statics) if statics else None,
                "fire_clip_recall": fire_hit / len(fires) if fires else None,
            }
            row.update(_wilson_fields(static_hit, len(statics), "static_photo_alert_clip_share"))
            row.update(_wilson_fields(fire_hit, len(fires), "fire_clip_recall"))
            breakdowns.append(row)
    return summary, breakdowns


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    else:
        fields = ["config", "conf", "persistence_s", "zones", "clip_count", "false_alerts_per_10min", "fire_clip_recall", "delay_median_s", "alert_precision"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_figures(out_dir: Path, rows: list[dict]) -> None:
    if not rows:
        return
    for use_zones in (False, True):
        plt.figure(figsize=(9, 5.5))
        for persistence in PERSISTENCES:
            series = [r for r in rows if r.get("config") == "detector_only" and r["zones"] == use_zones and r["persistence_s"] == persistence]
            plt.plot([r["conf"] for r in series], [r["false_alerts_per_10min"] if r["false_alerts_per_10min"] is not None else math.nan for r in series], marker="o", label=f"{persistence}s")
        plt.xlabel("Confidence threshold")
        plt.ylabel("False alerts per 10 minutes (no-fire clips)")
        plt.title(f"False alerts vs confidence — {'with' if use_zones else 'without'} manifest zones")
        plt.grid(alpha=0.25)
        plt.legend(title="Persistence")
        plt.tight_layout()
        plt.savefig(out_dir / f"false_alerts_confidence_zones_{str(use_zones).lower()}.png", dpi=150)
        plt.close()

    plt.figure(figsize=(9, 5.5))
    for use_zones in (False, True):
        series = [r for r in rows if r.get("config") == "detector_only" and r["zones"] == use_zones and r["conf"] == 0.5]
        plt.plot([r["persistence_s"] for r in series], [r["delay_median_s"] if r["delay_median_s"] is not None else math.nan for r in series], marker="o", label=f"{'with' if use_zones else 'without'} zones")
    plt.xlabel("Persistence (seconds)")
    plt.ylabel("Median detection delay (seconds)")
    plt.title("Detection delay vs persistence (confidence 0.50)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "detection_delay_persistence.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate cached real FireWatch video detections.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "eval" / "manifest.csv")
    parser.add_argument("--cache", type=Path, default=ROOT / "eval" / "cache")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "output")
    parser.add_argument("--liveness-features", type=Path, default=ROOT / "eval" / "out" / "liveness_features.csv")
    parser.add_argument("--calibration", type=Path, default=ROOT / "eval" / "calibration.json")
    parser.add_argument("--onset-tolerance-s", type=float, default=1.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_rows, manifest_hash = read_manifest(args.manifest)
    validate_pair_splits(manifest_rows)
    test_rows = [row for row in manifest_rows if (row.get("split") or "").strip() == "test"]
    if not test_rows:
        write_csv(args.out / "metrics.csv", [])
        write_csv(args.out / "breakdowns.csv", [])
        print("No split=test rows are present. Wrote header-only evaluation tables; no metrics or figures were generated.")
        return

    for row_number, row in enumerate(test_rows, start=2):
        if (row.get("scene_type") or "").strip() not in {
            "real_flame", "static_picture", "printed_photo", "screen_replay", "lookalike_nonfire", "public_real_fire",
        }:
            raise ValueError(f"Test manifest row {row_number} needs a recognized scene_type.")
    clips = _load_clips(args.manifest, args.cache, split_filter="test")

    model_hashes = {clip["model_sha256"] for clip in clips}
    if len(model_hashes) != 1 or not next(iter(model_hashes)):
        raise SystemExit("Inference cache contains missing or mixed model hashes; rerun run_inference.py with one model version.")

    fire_clips = [clip for clip in clips if clip["label"] == "fire"]
    if any(clip["in_training_set"] != "no" for clip in fire_clips):
        print("WARNING: At least one fire clip has in_training_set other than 'no'. These are NOT independent test results.", file=sys.stderr)
    metric_rows, breakdown_rows = make_rows(clips, args.onset_tolerance_s)
    calibration = None
    if args.calibration.is_file():
        calibration_record = json.loads(args.calibration.read_text(encoding="utf-8"))
        if calibration_record.get("manifest_sha256") != manifest_hash:
            raise ValueError("Calibration manifest hash is stale; rerun calibration using the current manifest.")
        calibration = load_calibration(args.calibration, args.manifest)
        if calibration_record.get("calibration_status") == "calibrated" and calibration is None:
            raise ValueError("Calibration metadata or quality gates are invalid; rerun calibrate_liveness.py.")
    if calibration is not None:
        features = read_features(args.liveness_features)
        for row in features.values():
            if row.get("manifest_sha256") != manifest_hash:
                raise ValueError("Liveness features do not match the current manifest; rerun liveness_probe.py.")
        liveness_row, liveness_breakdowns = evaluate_liveness_config(clips, features, calibration, args.onset_tolerance_s)
        metric_rows.append(liveness_row)
        breakdown_rows.extend(liveness_breakdowns)
    else:
        print("Calibration thresholds are unavailable. Config 4 is omitted; detector-only test metrics are reported separately.")
    write_csv(args.out / "metrics.csv", metric_rows)
    write_csv(args.out / "breakdowns.csv", breakdown_rows)
    write_figures(args.out, metric_rows)
    print(f"Evaluated {len(clips)} split=test clips across {len(metric_rows)} metric rows.")
    print(f"Wrote CSV tables and figures to {args.out.resolve()}")


if __name__ == "__main__":
    main()
