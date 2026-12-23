import pytest

from app.alert_engine import compute_alerts


def det(t, conf=0.8, bbox=(0.1, 0.1, 0.3, 0.3), cls="fire"):
    return {"t": t, "class_name": cls, "conf": conf, "bbox_xyxy_normalized": bbox}


def test_baseline_alerts_every_episode():
    result = compute_alerts([det(0), det(0.3)], 0.5, 0)
    assert len(result.alerts) == 1
    assert result.alerts[0].alert_time == 0


def test_persistence_boundary_is_inclusive():
    result = compute_alerts([det(0), det(1), det(2)], 0.5, 2)
    assert len(result.alerts) == 1


def test_gap_bridges_detector_flicker():
    result = compute_alerts([det(0), det(1.5)], 0.5, 1.5, gap_s=1.5)
    assert len(result.alerts) == 1


def test_gap_breaks_episode():
    result = compute_alerts([det(0), det(2)], 0.5, 1, gap_s=1)
    assert not result.alerts
    assert len(result.suppressed) == 2
    assert all(item.reason == "below_persistence" for item in result.suppressed)


def test_ignore_zone_suppression_checks_bbox_center():
    zones = [{"x1": 0.15, "y1": 0.15, "x2": 0.25, "y2": 0.25}]
    result = compute_alerts([det(0, bbox=(0.1, 0.1, 0.3, 0.3))], 0.5, 0, ignore_zones=zones)
    assert not result.alerts
    assert result.suppressed[0].reason == "in_ignore_zone"


def test_multiple_episodes_are_separate():
    result = compute_alerts([det(0), det(0.5), det(3), det(3.5)], 0.5, 0, gap_s=1)
    assert len(result.alerts) == 2


def test_empty_input():
    assert compute_alerts([], 0.5, 0).to_dict() == {"alerts": [], "suppressed": []}


def test_alert_time_arithmetic_and_peak_time():
    result = compute_alerts([det(4, 0.7), det(5, 0.95), det(6, 0.8)], 0.5, 1.25)
    alert = result.alerts[0]
    assert alert.alert_time == pytest.approx(5.25)
    assert alert.peak_time == 5
    assert alert.peak_conf == pytest.approx(0.95)
