"""Pure alert rules shared by the API and evaluation scripts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Sequence


@dataclass(frozen=True)
class Alert:
    episode_start: float
    episode_end: float
    alert_time: float
    peak_conf: float
    peak_time: float
    peak_detection_index: int
    class_name: str
    detection_indexes: tuple[int, ...]


@dataclass(frozen=True)
class SuppressedEvent:
    t: float
    class_name: str
    conf: float
    reason: str
    detection_index: int


@dataclass(frozen=True)
class AlertResult:
    alerts: tuple[Alert, ...]
    suppressed: tuple[SuppressedEvent, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "alerts": [asdict(item) for item in self.alerts],
            "suppressed": [asdict(item) for item in self.suppressed],
        }


_UNSAFE_LABEL_PATTERNS = (
    r"\bsafe\b", r"\bno\s+fire\b", r"\bno\s+danger\b",
    r"\bconfirmed\s+fire\b", r"\bconfirmed\s+weapon\b",
    r"\bdiagnosis\b", r"\bthreat\s+exists\b",
)


def sanitize_zone_label(value: Any, fallback: str = "Marked area") -> str:
    """Normalize user-authored labels before using them in generated explanations."""
    label = " ".join(str(value or "").split())
    label = "".join(character for character in label if character.isprintable())
    for pattern in _UNSAFE_LABEL_PATTERNS:
        label = re.sub(pattern, "area", label, flags=re.IGNORECASE)
    return label[:40].strip() or fallback


def _matching_zone(
    detection: dict[str, Any], zones: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    bbox = detection.get("bbox_xyxy_normalized", [])
    if len(bbox) != 4:
        return None
    x1, y1, x2, y2 = map(float, bbox)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return next((
        zone for zone in zones
        if float(zone["x1"]) <= cx <= float(zone["x2"])
        and float(zone["y1"]) <= cy <= float(zone["y2"])
    ), None)


def _center_in_zone(bbox: Sequence[float], zones: Sequence[dict[str, Any]]) -> bool:
    x1, y1, x2, y2 = map(float, bbox)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return any(
        float(zone["x1"]) <= cx <= float(zone["x2"])
        and float(zone["y1"]) <= cy <= float(zone["y2"])
        for zone in zones
    )


def detection_center_in_ignore_zone(
    detection: dict[str, Any], zones: Sequence[dict[str, Any]] | None,
) -> bool:
    """Return whether a detection's box center falls inside any normalized ignore zone."""
    return bool(zones) and _matching_zone(detection, zones) is not None


def effective_threshold(
    detection: dict[str, Any], conf_thr: float, model_thresholds: dict[str, float] | None = None,
) -> float:
    """Apply a per-model review floor while preserving the user's stricter threshold."""
    model_key = str(detection.get("model_key", "fire"))
    per_model = float((model_thresholds or {}).get(model_key, conf_thr))
    return max(float(conf_thr), per_model)


def classify_detections(
    detections: list[dict[str, Any]],
    conf_thr: float,
    persistence_s: float,
    gap_s: float = 1.0,
    ignore_zones: Sequence[dict[str, Any]] | None = None,
    model_thresholds: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Return a status-enriched copy of every sampled detection for both review modes."""
    if not 0 <= conf_thr <= 1:
        raise ValueError("conf_thr must be between 0 and 1")
    if persistence_s < 0 or gap_s < 0:
        raise ValueError("persistence_s and gap_s must be non-negative")

    zones = ignore_zones or ()
    statuses: list[dict[str, Any]] = []
    qualifying_by_class: dict[tuple[str, str], list[int]] = {}
    for index, detection in enumerate(detections):
        score = float(detection["conf"])
        threshold = effective_threshold(detection, conf_thr, model_thresholds)
        raw_status = "alert" if score >= threshold else "below_threshold"
        row = {
            **detection,
            "detection_index": int(detection.get("detection_index", index)),
            "score": score,
            "threshold_used": threshold,
            "status_raw": raw_status,
            "status_filtered": "below_threshold",
            "reason_code": "threshold" if score < threshold else None,
            "zone_label": None,
        }
        if score >= threshold:
            matching_zone = _matching_zone(detection, zones)
            if matching_zone is not None:
                row["status_filtered"] = "suppressed_zone"
                row["reason_code"] = "zone"
                row["zone_label"] = sanitize_zone_label(matching_zone.get("label"))
            else:
                row["reason_code"] = None
                group_key = (str(detection.get("model_key", "fire")), str(detection["class_name"]))
                qualifying_by_class.setdefault(group_key, []).append(index)
        statuses.append(row)

    for indexes in qualifying_by_class.values():
        indexes.sort(key=lambda index: (float(detections[index]["t"]), index))
        episodes: list[list[int]] = []
        for index in indexes:
            if not episodes or float(detections[index]["t"]) - float(detections[episodes[-1][-1]]["t"]) > gap_s:
                episodes.append([index])
            else:
                episodes[-1].append(index)
        for episode in episodes:
            start_s = float(detections[episode[0]]["t"])
            end_s = float(detections[episode[-1]]["t"])
            status = "alert" if end_s - start_s >= persistence_s else "suppressed_brief"
            reason = None if status == "alert" else "brief"
            for index in episode:
                statuses[index]["status_filtered"] = status
                statuses[index]["reason_code"] = reason
                statuses[index]["episode_start_s"] = start_s
                statuses[index]["episode_end_s"] = end_s
                statuses[index]["alert_time_s"] = start_s + persistence_s if status == "alert" else None
    return statuses


def compute_alerts(
    detections: list[dict[str, Any]],
    conf_thr: float,
    persistence_s: float,
    gap_s: float = 1.0,
    ignore_zones: Sequence[dict[str, Any]] | None = None,
    model_thresholds: dict[str, float] | None = None,
) -> AlertResult:
    """Turn timestamped detections into persistent episodes and zone suppressions.

    Episodes are grouped by class name. A detector that has one configured fire
    class therefore produces a chronological series of fire episodes.
    """
    if not 0 <= conf_thr <= 1:
        raise ValueError("conf_thr must be between 0 and 1")
    if persistence_s < 0 or gap_s < 0:
        raise ValueError("persistence_s and gap_s must be non-negative")

    zones = ignore_zones or ()
    indexed = sorted(enumerate(detections), key=lambda pair: (float(pair[1]["t"]), pair[0]))
    qualifying: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    suppressed: list[SuppressedEvent] = []

    for index, detection in indexed:
        conf = float(detection["conf"])
        if conf < effective_threshold(detection, conf_thr, model_thresholds):
            continue
        if detection_center_in_ignore_zone(detection, zones):
            suppressed.append(SuppressedEvent(
                t=float(detection["t"]), class_name=str(detection["class_name"]),
                conf=conf, reason="in_ignore_zone", detection_index=index,
            ))
            continue
        group_key = (str(detection.get("model_key", "fire")), str(detection["class_name"]))
        qualifying.setdefault(group_key, []).append((index, detection))

    alerts: list[Alert] = []
    for (_, class_name), items in qualifying.items():
        episodes: list[list[tuple[int, dict[str, Any]]]] = []
        for indexed_detection in items:
            t = float(indexed_detection[1]["t"])
            if not episodes or t - float(episodes[-1][-1][1]["t"]) > gap_s:
                episodes.append([indexed_detection])
            else:
                episodes[-1].append(indexed_detection)

        for episode in episodes:
            first_t = float(episode[0][1]["t"])
            last_t = float(episode[-1][1]["t"])
            peak_index, peak_detection = max(episode, key=lambda item: float(item[1]["conf"]))
            if last_t - first_t >= persistence_s:
                alerts.append(Alert(
                    episode_start=first_t,
                    episode_end=last_t,
                    alert_time=first_t + persistence_s,
                    peak_conf=float(peak_detection["conf"]),
                    peak_time=float(peak_detection["t"]),
                    peak_detection_index=peak_index,
                    class_name=class_name,
                    detection_indexes=tuple(index for index, _ in episode),
                ))
            else:
                for index, detection in episode:
                    suppressed.append(SuppressedEvent(
                        t=float(detection["t"]), class_name=class_name,
                        conf=float(detection["conf"]), reason="below_persistence",
                        detection_index=index,
                    ))

    alerts.sort(key=lambda item: (item.alert_time, item.class_name))
    suppressed.sort(key=lambda item: (item.t, item.detection_index))
    return AlertResult(tuple(alerts), tuple(suppressed))
