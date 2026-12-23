import sys
from pathlib import Path

from app.alert_engine import compute_alerts

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from evaluate import alerts_for_api_logic


def test_evaluation_and_api_share_the_same_alert_result():
    raw = [
        {"t": 0.0, "class_name": "fire", "conf": 0.73, "bbox_xyxy_normalized": [0.1, 0.1, 0.3, 0.3]},
        {"t": 0.5, "class_name": "fire", "conf": 0.88, "bbox_xyxy_normalized": [0.1, 0.1, 0.3, 0.3]},
        {"t": 1.5, "class_name": "fire", "conf": 0.65, "bbox_xyxy_normalized": [0.1, 0.1, 0.3, 0.3]},
    ]
    zones = [{"x1": 0.0, "y1": 0.0, "x2": 0.2, "y2": 0.2}]
    api_result = compute_alerts(raw, 0.6, 0.5, 1.0, zones).to_dict()
    eval_result = alerts_for_api_logic(raw, 0.6, 0.5, zones, 1.0)
    assert eval_result == api_result
