from __future__ import annotations

import re

import pytest

from app.alert_engine import classify_detections
from app.review_summary import build_review_summary


def detection(t: float, conf: float = 0.8, box=(0.1, 0.1, 0.3, 0.3), sample: int = 0):
    return {
        "t": t,
        "class_name": "fire",
        "conf": conf,
        "sample_index": sample,
        "bbox_xyxy_normalized": list(box),
    }


@pytest.mark.parametrize(
    ("detections", "zones", "expected_raw", "expected_filtered", "expected_reason"),
    [
        ([detection(0, conf=0.2)], [], "below_threshold", "below_threshold", "threshold"),
        (
            [detection(0)],
            [{"label": "Diya shelf", "x1": 0, "y1": 0, "x2": 0.4, "y2": 0.4}],
            "alert", "suppressed_zone", "zone",
        ),
        ([detection(0)], [], "alert", "suppressed_brief", "brief"),
        ([detection(0), detection(1, sample=1)], [], "alert", "alert", None),
    ],
)
def test_status_precedence_and_persistence(
    detections, zones, expected_raw, expected_filtered, expected_reason,
):
    statuses = classify_detections(detections, 0.5, 1.0, 1.0, zones)
    assert statuses[0]["status_raw"] == expected_raw
    assert statuses[0]["status_filtered"] == expected_filtered
    assert statuses[0]["reason_code"] == expected_reason
    if expected_filtered == "suppressed_zone":
        assert statuses[0]["zone_label"] == "Diya shelf"


def test_zone_suppression_precedes_brief_episode_status():
    zones = [{"label": "Stove", "x1": 0, "y1": 0, "x2": 0.5, "y2": 0.5}]
    status = classify_detections([detection(0)], 0.5, 3.0, 1.0, zones)[0]
    assert status["status_filtered"] == "suppressed_zone"
    assert status["zone_label"] == "Stove"


def test_review_verdict_levels_follow_filtered_alerts_and_dismissals():
    empty = build_review_summary(
        [], module_key="fire", confidence_threshold=0.5, persistence_s=1,
        gap_s=1, ignore_zones=[], sample_fps=3, filename="clip.mp4",
    )
    assert empty["verdict"]["level"] == "nothing_found"

    dismissed = build_review_summary(
        [detection(0)], module_key="fire", confidence_threshold=0.5, persistence_s=1,
        gap_s=1, ignore_zones=[{"label": "Diya shelf", "x1": 0, "y1": 0, "x2": 0.4, "y2": 0.4}],
        sample_fps=3, filename="clip.mp4",
    )
    assert dismissed["verdict"]["level"] == "dismissed_only"
    assert dismissed["moments"][0]["reason_code"] == "zone"
    assert dismissed["moments"][0]["zone_label"] == "Diya shelf"

    attention = build_review_summary(
        [detection(0), detection(1, sample=1)], module_key="fire", confidence_threshold=0.5,
        persistence_s=1, gap_s=1, ignore_zones=[], sample_fps=3, filename="clip.mp4",
    )
    assert attention["verdict"]["level"] == "attention"
    assert attention["moments"][0]["alert_time_s"] == 1.0


def test_generated_review_text_avoids_prohibited_claims_for_input_grid():
    prohibited = re.compile(
        r"\bsafe\b|\bno\s+fire\b|\bno\s+danger\b|\bconfirmed\b|\breal\s+fire\b|"
        r"\bdiagnosis\b|\bthreat\s+exists\b",
        re.IGNORECASE,
    )
    for module in ("fire", "weapon", "injury", "number_plate", "currency", "objects"):
        for rows in ([], [detection(0, conf=0.2)], [detection(0)], [detection(0), detection(1, sample=1)]):
            summary = build_review_summary(
                rows,
                module_key=module,
                confidence_threshold=0.5,
                persistence_s=1.0,
                gap_s=1.0,
                ignore_zones=[{
                    "label": "No fire / safe / confirmed weapon",
                    "x1": 0, "y1": 0, "x2": 0.4, "y2": 0.4,
                }],
                sample_fps=3,
                filename="no fire - safe - confirmed weapon.mp4",
                job_id="test-job",
                evidence_files=["frame_000000.jpg", "frame_000001.jpg"],
            )
            assert len(summary["share_text"]) <= 600

            def strings(value):
                if isinstance(value, str):
                    yield value
                elif isinstance(value, dict):
                    for nested in value.values():
                        yield from strings(nested)
                elif isinstance(value, list):
                    for nested in value:
                        yield from strings(nested)

            assert not [text for text in strings(summary) if prohibited.search(text)]


def test_liveness_mode_keeps_measurements_only_or_demotes_only_calibrated_static_picture():
    rows = [detection(0), detection(1, sample=1)]
    static_measurement = {
        "verdict": "static_picture", "level": 1,
        "features": {"flicker_ratio": 0.1}, "testable": {"flicker_ratio": True},
        "diagnostic_urls": {}, "warnings": [], "reasons": [],
    }
    mapped = {"0": static_measurement, "1": static_measurement}
    measure_only = build_review_summary(
        rows, module_key="fire", confidence_threshold=0.5, persistence_s=1,
        gap_s=1, ignore_zones=[], sample_fps=24, filename="clip.mp4",
        live_flame_check="measure_only", liveness_by_detection_index=mapped,
    )
    assert measure_only["moments"][0]["state"] == "alert"
    assert measure_only["moments"][0]["liveness"]["verdict"] == "static_picture"
    assert "after_liveness" not in measure_only["funnel"]

    filtered = build_review_summary(
        rows, module_key="fire", confidence_threshold=0.5, persistence_s=1,
        gap_s=1, ignore_zones=[], sample_fps=24, filename="clip.mp4",
        live_flame_check="on", liveness_by_detection_index=mapped,
    )
    assert filtered["moments"][0]["state"] == "dismissed"
    assert filtered["moments"][0]["reason_code"] == "static_picture"
    assert filtered["funnel"]["after_liveness"] == 0
    assert "Looks like a static picture" in filtered["moments"][0]["reason_text"]
    assert all(row["status_filtered"] == "suppressed_liveness" for row in filtered["detections"])


def test_liveness_demotion_stays_in_visible_suppressed_events():
    from app.inference import _apply_static_picture_demotion

    raw = [
        {**detection(0, sample=0), "detection_index": 0},
        {**detection(1, sample=1), "detection_index": 1},
    ]
    configuration = {
        "alerts": [{
            "peak_detection_index": 1,
            "detection_indexes": [0, 1],
            "class_name": "fire", "alert_time": 1.0,
        }],
        "suppressed": [],
    }
    measurement = {"verdict": "static_picture"}
    assert _apply_static_picture_demotion(configuration, raw, {"0": measurement, "1": measurement}) == 1
    assert not configuration["alerts"]
    assert len(configuration["suppressed"]) == 2
    assert {event["reason"] for event in configuration["suppressed"]} == {"static_picture"}
    assert all("This check can be wrong" in event["reason_text"] for event in configuration["suppressed"])


def test_single_image_explains_liveness_is_not_testable():
    summary = build_review_summary(
        [detection(0)], module_key="fire", confidence_threshold=0.5, persistence_s=0,
        gap_s=1, ignore_zones=[], sample_fps=3, filename="still.jpg",
        live_flame_check="measure_only", media_kind="image",
    )
    assert summary["moments"][0]["liveness"]["verdict"] == "inconclusive"
    assert summary["moments"][0]["liveness"]["reasons"] == ["A single image can't show whether a flame is live."]

