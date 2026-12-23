"""Pure, deterministic wording and moment summaries for the Review Desk."""

from __future__ import annotations

import re
from typing import Any, Sequence

from app.alert_engine import classify_detections, compute_alerts, sanitize_zone_label


STANDING_DISCLAIMER = "Model matches can be incorrect; review the evidence."
FILTER_CAVEAT = "Filters can also remove real events. Always glance at the dismissed list."

MODULE_CAVEATS = {
    "fire": "Flags visible flame-like patterns in the selected media.",
    "weapon": "Experimental: high false-positive risk; treat any result as a prompt for human review only.",
    "injury": "Appearance-based labels only; seek qualified clinical advice for health concerns.",
    "number_plate": "Locates plates; does not read the number.",
    "currency": "Locates currency-like objects; does not identify denomination or authenticity.",
    "objects": "General-purpose object detector; results depend on image conditions and framing.",
    "threats": "Possible fire-like or firearm-like visual matches only. Models can be wrong; this feed does not confirm danger or intent.",
}

MODULE_NAMES = {
    "fire": "fire-like",
    "weapon": "firearm-like",
    "injury": "injury-appearance",
    "number_plate": "number-plate",
    "currency": "currency-like",
    "objects": "object",
    "threats": "visual",
}

_FORBIDDEN_OUTPUT = re.compile(
    r"\bsafe\b|\bno\s+danger\b|\bdangerous\b|\bhazardous\b|\bconfirmed\b|"
    r"\bweapon\s+confirmed\b|\barmed\b|\bthreat\b|\bsuspect\b|\bdiagnosis\b|"
    r"\bintent\b|\breal\s+fire\b|\bno\s+fire\b",
    re.IGNORECASE,
)

_UNSAFE_TEXT = (
    (r"\bweapon\s+confirmed\b", "possible firearm-like match"),
    (r"\bconfirmed\s+fire\b", "possible fire-like match"),
    (r"\bconfirmed\s+weapon\b", "possible firearm-like match"),
    (r"\bno\s+danger\b", "not assessed"),
    (r"\bno\s+fire\b", "no matching pattern"),
    (r"\bdangerous\b|\bhazardous\b|\bsafe\b", "needs review"),
    (r"\bconfirmed\b", "possible"),
    (r"\barmed\b|\bsuspect\b", "visible object"),
    (r"\bthreat\b", "possible visual match"),
    (r"\bdiagnosis\b", "clinical assessment"),
    (r"\bintent\b", "purpose"),
    (r"\breal\s+fire\b", "fire-like appearance"),
)


def contains_forbidden_claim(value: str) -> bool:
    """Detect prohibited claims before any AI text or mapping is shown."""
    return bool(_FORBIDDEN_OUTPUT.search(str(value or "")))


def _safe_untrusted_text(value: Any, limit: int = 80) -> str:
    text = " ".join(str(value or "media").split())
    text = "".join(character for character in text if character.isprintable())
    for pattern, replacement in _UNSAFE_TEXT:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text[:limit].strip() or "media"


def format_time(seconds: float) -> str:
    total = max(0, int(float(seconds)))
    return f"{total // 60:02d}:{total % 60:02d}"


def location_phrase(bbox: Sequence[float] | None) -> str:
    if not bbox or len(bbox) != 4:
        return "location unavailable"
    center_x = (float(bbox[0]) + float(bbox[2])) / 2
    center_y = (float(bbox[1]) + float(bbox[3])) / 2
    horizontal = "left" if center_x < 1 / 3 else "right" if center_x >= 2 / 3 else "centre"
    vertical = "upper" if center_y < 1 / 3 else "lower" if center_y >= 2 / 3 else "centre"
    return "centre" if horizontal == vertical == "centre" else f"{vertical}-{horizontal}"


def _group_review_detections(
    detections: list[dict[str, Any]], statuses: list[dict[str, Any]], gap_s: float,
) -> list[list[dict[str, Any]]]:
    eligible = [
        (index, item, statuses[index])
        for index, item in enumerate(detections)
        if statuses[index]["status_filtered"] in {"alert", "suppressed_brief", "suppressed_zone"}
    ]
    eligible.sort(key=lambda item: (float(item[1]["t"]), item[0]))
    groups: list[list[dict[str, Any]]] = []
    active_groups: dict[tuple[Any, ...], int] = {}
    zone_groups: dict[tuple[Any, ...], int] = {}
    for _, detection, status in eligible:
        state = status["status_filtered"]
        if state in {"alert", "suppressed_brief"}:
            key = (
                state,
                str(detection.get("model_key", "fire")),
                str(detection["class_name"]),
                status.get("episode_start_s"),
                status.get("episode_end_s"),
            )
            if key in active_groups:
                groups[active_groups[key]].append(status)
            else:
                active_groups[key] = len(groups)
                groups.append([status])
            continue

        key = (state, str(detection.get("model_key", "fire")), str(detection["class_name"]), status.get("zone_label"))
        previous_group = zone_groups.get(key)
        if previous_group is not None and float(detection["t"]) - float(groups[previous_group][-1]["t"]) <= gap_s:
            groups[previous_group].append(status)
        else:
            zone_groups[key] = len(groups)
            groups.append([status])
    return groups


def _moment(
    index: int,
    group: list[dict[str, Any]],
    module_key: str,
    persistence_s: float,
    job_id: str | None,
    evidence_files: set[str],
) -> dict[str, Any]:
    group = sorted(group, key=lambda item: float(item["t"]))
    first, last = group[0], group[-1]
    peak = max(group, key=lambda item: float(item["conf"]))
    start_s, end_s = float(first["t"]), float(last["t"])
    duration = max(0.0, end_s - start_s)
    status = peak["status_filtered"]
    model_key = str(peak.get("model_key", module_key))
    model_label = str(peak.get("model_label", MODULE_NAMES.get(model_key, "Model")))
    class_name = _safe_untrusted_text(peak.get("class_name", MODULE_NAMES.get(module_key, "object")), 48)
    place = location_phrase(peak.get("bbox_xyxy_normalized"))
    zone_label = sanitize_zone_label(peak.get("zone_label")) if status == "suppressed_zone" else None
    if status == "suppressed_zone":
        reason_code = "zone"
        reason_text = f"Ignored because it is inside your area marked '{zone_label}'."
        plain_text = f"Possible {model_label} match near {place} at {format_time(start_s)} was hidden by that marked area."
        state = "dismissed"
        alert_time_s = None
    elif status == "suppressed_brief":
        reason_code = "brief"
        if model_key == "fire":
            reason_text = (
                f"Dismissed because it lasted only {duration:.1f} s, shorter than the "
                f"{persistence_s:.1f} s persistence rule; brief flame-like flickers can be filtered this way."
            )
        else:
            reason_text = (
                f"Dismissed because the possible firearm-like match appeared for only {duration:.1f} s, "
                f"below the {persistence_s:.1f} s persistence rule."
            )
        plain_text = f"Possible {model_label} match near {place} lasted {duration:.1f} s and was shorter than the selected persistence rule."
        state = "dismissed"
        alert_time_s = None
    else:
        reason_code = "none"
        reason_text = "This moment passed the selected review filters and needs a human check."
        plain_text = f"Possible {model_label} match near {place} from {format_time(start_s)} to {format_time(end_s)} needs a human check."
        state = "alert"
        alert_time_s = float(first.get("alert_time_s") or (start_s + persistence_s))

    sample_index = int(peak.get("sample_index", 0))
    evidence_name = f"frame_{sample_index:06d}.jpg"
    evidence_url = (
        f"/api/jobs/{job_id}/evidence/{evidence_name}"
        if job_id and evidence_name in evidence_files else None
    )
    return {
        "id": f"moment-{index:04d}",
        "peak_detection_index": int(peak.get("detection_index", 0)),
        "start_s": start_s,
        "end_s": end_s,
        "duration_s": duration,
        "alert_time_s": alert_time_s,
        "peak_score": float(peak["conf"]),
        "model_key": model_key,
        "model_label": model_label,
        "peak_time_s": float(peak["t"]),
        "location_phrase": place,
        "state": state,
        "reason_code": reason_code,
        "reason_text": reason_text,
        "zone_label": zone_label,
        "evidence_url": evidence_url,
        "plain_text": plain_text,
        "start_label": format_time(start_s),
        "end_label": format_time(end_s),
        "alert_label": format_time(alert_time_s) if alert_time_s is not None else None,
        "detection_count": len(group),
    }


def _detection_box_area(detection: dict[str, Any]) -> float | None:
    box = detection.get("bbox_xyxy_normalized", [])
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    left, top, right, bottom = map(float, box)
    return max(0.0, right - left) * max(0.0, bottom - top)


def flame_size_growth(moment: dict[str, Any], detections: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Describe detector-box area changes relative to the image frame only."""
    if moment.get("model_key") != "fire":
        return None
    start_s = float(moment.get("start_s", 0.0))
    end_s = float(moment.get("end_s", start_s))
    peak_index = int(moment.get("peak_detection_index", -1))
    peak_detection = next(
        (item for index, item in enumerate(detections)
         if int(item.get("detection_index", index)) == peak_index),
        None,
    )
    if peak_detection is None or peak_detection.get("model_key", "fire") != "fire":
        return None
    class_name = str(peak_detection.get("class_name", ""))
    episode = [
        item for item in detections
        if item.get("model_key", "fire") == "fire"
        and str(item.get("class_name", "")) == class_name
        and start_s - 1e-4 <= float(item.get("t", 0.0)) <= end_s + 1e-4
    ]
    episode.sort(key=lambda item: float(item.get("t", 0.0)))
    if not episode:
        return None
    start_area = _detection_box_area(episode[0])
    peak_area = _detection_box_area(peak_detection)
    end_area = _detection_box_area(episode[-1])
    if start_area is None or peak_area is None or end_area is None:
        return None
    duration = max(0.0, float(episode[-1].get("t", end_s)) - float(episode[0].get("t", start_s)))
    growth = peak_area / start_area if start_area > 0 else None
    if growth is None:
        sentence = (
            f"The flame region covers about {peak_area * 100:.1f}% of the frame at its peak. "
            "Relative growth could not be computed from these samples. "
            "This is relative to the frame, not real-world size."
        )
    else:
        sentence = (
            f"The flame region covers about {peak_area * 100:.1f}% of the frame at its peak and grew "
            f"about {growth:.1f} times over {duration:.1f} s. "
            "This is relative to the frame, not real-world size."
        )
    return {
        "basis": "normalized detector-box area",
        "start_area_fraction": round(start_area, 6),
        "peak_area_fraction": round(peak_area, 6),
        "end_area_fraction": round(end_area, 6),
        "growth_ratio": round(growth, 3) if growth is not None else None,
        "duration_s": round(duration, 3),
        "text": sentence,
    }


def add_flame_size_growth(summary: dict[str, Any], detections: list[dict[str, Any]]) -> None:
    for moment in summary.get("moments", []):
        cue = flame_size_growth(moment, detections)
        if cue is not None:
            moment["size_growth"] = cue


def build_review_summary(
    detections: list[dict[str, Any]],
    *,
    module_key: str,
    confidence_threshold: float,
    persistence_s: float,
    gap_s: float,
    ignore_zones: Sequence[dict[str, Any]] | None,
    sample_fps: float,
    filename: str,
    job_id: str | None = None,
    evidence_files: Sequence[str] | None = None,
    live_flame_check: str = "off",
    liveness_by_detection_index: dict[str | int, dict[str, Any]] | None = None,
    media_kind: str = "video",
    model_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Create the human-readable verdict, funnel, and moments from real detections."""
    zones = list(ignore_zones or [])
    model_thresholds = model_thresholds or {}
    statuses = classify_detections(detections, confidence_threshold, persistence_s, gap_s, zones, model_thresholds)
    moments = [
        _moment(index, group, module_key, persistence_s, job_id, set(evidence_files or []))
        for index, group in enumerate(_group_review_detections(detections, statuses, gap_s), start=1)
    ]
    moments.sort(key=lambda item: (item["start_s"], item["id"]))

    liveness_by_detection_index = liveness_by_detection_index or {}
    static_picture_count = 0
    if live_flame_check != "off":
        for moment in moments:
            if moment["state"] != "alert" or moment.get("model_key") != "fire":
                continue
            measurement = liveness_by_detection_index.get(moment["peak_detection_index"])
            if measurement is None:
                measurement = liveness_by_detection_index.get(str(moment["peak_detection_index"]))
            if measurement is None and media_kind == "image":
                measurement = {
                    "verdict": "inconclusive", "level": None,
                    "reasons": ["A single image can't show whether a flame is live."],
                    "features": {}, "testable": {}, "diagnostic_urls": {},
                    "warnings": ["A single image can't show whether a flame is live."],
                }
            elif measurement is None:
                measurement = {
                    "verdict": "not_analysed", "level": None,
                    "reasons": ["Only the three strongest alert episodes are measured per job; this episode was not analysed."],
                    "features": {}, "testable": {}, "diagnostic_urls": {},
                    "warnings": ["This episode was not analysed because the per-job measurement limit was reached."],
                }
            moment["liveness"] = measurement
            if live_flame_check == "on" and measurement.get("verdict") == "static_picture":
                moment["state"] = "dismissed"
                moment["reason_code"] = "static_picture"
                moment["reason_text"] = (
                    "Looks like a static picture: the flame region did not move or flicker like a live flame and the surroundings did not react. "
                    "This check can be wrong; please look."
                )
                moment["plain_text"] = moment["reason_text"]
                moment["alert_time_s"] = None
                moment["alert_label"] = None
                static_picture_count += 1
                static_indexes = {
                    int(index) for index, item in liveness_by_detection_index.items()
                    if item.get("verdict") == "static_picture"
                }
                for status_row in statuses:
                    if int(status_row.get("detection_index", -1)) in static_indexes and status_row.get("status_filtered") == "alert":
                        status_row["status_filtered"] = "suppressed_liveness"
                        status_row["reason_code"] = "static_picture"
                        status_row["reason_text"] = moment["reason_text"]

    baseline = compute_alerts(detections, confidence_threshold, 0.0, gap_s, [], model_thresholds).to_dict()
    persistent = compute_alerts(detections, confidence_threshold, persistence_s, gap_s, [], model_thresholds).to_dict()
    filtered = compute_alerts(detections, confidence_threshold, persistence_s, gap_s, zones, model_thresholds).to_dict()
    raw_hits = sum(item["status_raw"] == "alert" for item in statuses)
    alert_moments = [item for item in moments if item["state"] == "alert"]
    dismissed_moments = [item for item in moments if item["state"] == "dismissed"]
    if alert_moments:
        level = "attention"
        headline = f"{len(alert_moments)} possible match moment(s) need a human check"
        advice = "Review the marked moments and evidence before deciding what to do."
    elif raw_hits:
        level = "dismissed_only"
        headline = f"No moments passed the filters; {len(dismissed_moments)} possible moment(s) were dismissed"
        advice = "Open the dismissed list to see which filter removed each possible match."
    else:
        level = "nothing_found"
        headline = f"No selected model detections passed the review thresholds in sampled frames"
        advice = "Check that the clip shows the area you want reviewed; the Analyst view can change the score threshold."

    times = [item["start_label"] for item in alert_moments[:5]]
    if len(alert_moments) > 5:
        times.append("and more")
    safe_filename = _safe_untrusted_text(filename, 80)
    if alert_moments:
        time_text = ", ".join(times)
        share_text = (
            f"SceneScope review of {safe_filename}: {len(alert_moments)} moment(s) need a human check at {time_text}. "
            f"{len(dismissed_moments)} other possible moment(s) were dismissed. {STANDING_DISCLAIMER}"
        )
    else:
        share_text = (
            f"SceneScope review of {safe_filename}: no candidate moments passed the selected filters in sampled frames. "
            f"{len(dismissed_moments)} possible moment(s) were dismissed. {STANDING_DISCLAIMER}"
        )
    share_text = share_text[:600]

    funnel = {
        "raw_moments": len(baseline["alerts"]),
        "after_persistence": len(persistent["alerts"]),
        "after_zones": len(filtered["alerts"]),
        "caveat": FILTER_CAVEAT,
    }
    if live_flame_check == "on":
        funnel["after_liveness"] = max(0, len(filtered["alerts"]) - static_picture_count)
    return {
        "verdict": {
            "level": level,
            "headline": headline,
            "advice": advice,
            "disclaimer": STANDING_DISCLAIMER,
        },
        "funnel": funnel,
        "moments": moments,
        "caveats": ([MODULE_CAVEATS["fire"], MODULE_CAVEATS["weapon"]] if module_key == "threats" else [MODULE_CAVEATS.get(module_key, MODULE_CAVEATS["objects"])]),
        "share_text": share_text,
        "detections": statuses,
        "sample_fps": float(sample_fps),
        "sample_note": f"Boxes refresh about {float(sample_fps):g} times per second (sampled).",
    }
