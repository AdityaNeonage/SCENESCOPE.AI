from __future__ import annotations

import time
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app import main as main_module
from app.main import create_app
from app.model import FireDetector


class StubDetector:
    """Test-only detector; never imported by application code."""

    class_names = ["fire"]

    def health(self):
        return {"model_file": "TEST_STUB_ONLY", "sha256_short": "test-only", "class_names": {"0": "fire"}, "chosen_fire_classes": ["fire"], "device": "cpu"}

    def predict(self, frame):
        height, width = frame.shape[:2]
        return [{
            "class_name": "fire", "conf": 0.9,
            "bbox_xyxy_normalized": [0.1, 0.1, 0.3, 0.3],
            "bbox_xyxy": [width * 0.1, height * 0.1, width * 0.3, height * 0.3],
        }]


def write_test_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 6, (96, 64))
    assert writer.isOpened()
    for index in range(12):
        frame = np.zeros((64, 96, 3), dtype=np.uint8)
        frame[:, :, 1] = index * 10
        writer.write(frame)
    writer.release()


def test_health_reports_injected_test_detector(tmp_path):
    with TestClient(create_app(StubDetector(), tmp_path)) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["chosen_fire_classes"] == ["fire"]
    assert response.json()["model_file"] == "TEST_STUB_ONLY"


def test_health_reports_ai_configuration_without_exposing_token(tmp_path):
    secret = "test-token-that-must-not-be-returned"
    config = replace(
        settings,
        ai_second_opinion_enabled=True,
        gemini_api_key=secret,
        gemini_model="gemini-3.5-flash-lite",
        data_dir=tmp_path,
    )
    with TestClient(create_app(StubDetector(), tmp_path, ai_config=config)) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    body = response.text
    assert secret not in body
    assert response.json()["ai_second_opinion"] == {
        "enabled": True,
        "ready": True,
        "state": "ready",
        "model_id": "gemini-3.5-flash-lite",
        "provider": "Google AI Studio",
        "injury_crosscheck_enabled": False,
    }


def test_default_model_catalog_health_reports_available_modules(tmp_path):
    with TestClient(create_app(data_dir=tmp_path)) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_file"] == "selected per analysis"
    assert {item["key"] for item in payload["available_models"]} == {
        "objects", "fire", "weapon", "injury", "number_plate", "currency",
    }


def test_backend_root_explains_frontend_url(tmp_path):
    with TestClient(create_app(StubDetector(), tmp_path)) as client:
        response = client.get("/", headers={"host": "127.0.0.1"})
    assert response.status_code == 200
    assert "http://127.0.0.1:5173" in response.text
    assert "/api/health" in response.text


def test_on_mode_requires_current_data_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(main_module, "CALIBRATION_PATH", tmp_path / "calibration.json")
    with TestClient(create_app(StubDetector(), tmp_path / "api-data")) as client:
        response = client.post(
            "/api/analyze",
            files={"file": ("still.jpg", b"not-used-before-calibration-check", "image/jpeg")},
            data={"models": '["fire"]', "live_flame_check": "on"},
        )
    assert response.status_code == 422
    assert "calibration.json" in response.json()["detail"]


def test_empty_evaluation_and_sample_catalog_are_honest(tmp_path, monkeypatch):
    monkeypatch.setattr(main_module, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(main_module, "SAMPLES_DIR", tmp_path / "samples")
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "manifest.csv").write_text(
        "clip_path,label,fire_onset_s,category,source,licence,in_training_set,zones_json,notes\n",
        encoding="utf-8",
    )
    with TestClient(create_app(StubDetector(), tmp_path / "api-data")) as client:
        evaluation = client.get("/api/evaluation").json()
        samples = client.get("/api/samples").json()
    assert evaluation["has_data"] is False
    assert evaluation["steps"]
    assert samples == {"samples": []}


def test_evaluation_returns_recorded_csv_rows_and_provenance_warning(tmp_path, monkeypatch):
    monkeypatch.setattr(main_module, "PROJECT_DIR", tmp_path)
    eval_dir = tmp_path / "eval"
    (eval_dir / "output").mkdir(parents=True)
    (eval_dir / "cache").mkdir()
    (eval_dir / "manifest.csv").write_text(
        "clip_path,label,fire_onset_s,category,source,licence,in_training_set,zones_json,notes\n"
        "clips/market.mp4,fire,12,market,owner,permission,yes,[],\n"
        "clips/warehouse.mp4,no_fire,,warehouse,owner,permission,no,[],\n",
        encoding="utf-8",
    )
    (eval_dir / "output" / "metrics.csv").write_text(
        "conf,persistence_s,zones,clip_count,false_alerts_per_10min\n0.5,1,True,2,0.75\n",
        encoding="utf-8",
    )
    (eval_dir / "output" / "breakdowns.csv").write_text(
        "dimension,group,conf,persistence_s,zones,clip_count\ncategory,market,0.5,1,True,1\n",
        encoding="utf-8",
    )
    cache_key = hashlib.sha256(b"clips/warehouse.mp4").hexdigest()[:20]
    (eval_dir / "cache" / f"{cache_key}.json").write_text(
        json.dumps({"video": {"duration_s": 120}}), encoding="utf-8",
    )
    payload = main_module._evaluation_payload()
    assert payload["has_data"] is True
    assert payload["clip_counts"]["by_label"] == {"fire": 1, "no_fire": 1}
    assert payload["total_no_fire_minutes"] == 2
    assert payload["metrics"][0]["false_alerts_per_10min"] == "0.75"
    assert any("NOT independent test results" in warning for warning in payload["warnings"])


def test_sample_catalog_analysis_uses_real_pipeline_and_preserves_source(tmp_path, monkeypatch):
    sample_dir = tmp_path / "samples"
    sample_dir.mkdir()
    clip_path = sample_dir / "market.mp4"
    write_test_video(clip_path)
    (sample_dir / "market.json").write_text(json.dumps({
        "title": "Market recording",
        "description": "A user-provided test clip.",
        "category": "market",
        "module": "fire",
        "source": "project team",
        "licence": "permission granted",
        "in_training_set": "unknown",
        "suggested_zones": [{"label": "Diya shelf", "x1": 0, "y1": 0, "x2": 0.4, "y2": 0.4}],
    }), encoding="utf-8")
    monkeypatch.setattr(main_module, "SAMPLES_DIR", sample_dir)
    with TestClient(create_app(StubDetector(), tmp_path / "api-data")) as client:
        listed = client.get("/api/samples").json()["samples"]
        assert listed[0]["title"] == "Market recording"
        assert client.get("/api/samples/market/media").status_code == 200
        accepted = client.post("/api/samples/market/analyze", data={"conf": "0.5", "persistence_s": "0", "gap_s": "1"})
        assert accepted.status_code == 202
        job_id = accepted.json()["job_id"]
        for _ in range(100):
            status = client.get(f"/api/jobs/{job_id}").json()
            if status["status"] in {"done", "error"}:
                break
            time.sleep(0.02)
        assert status["status"] == "done", status
        assert status["stage"] == "Complete"
        result = client.get(f"/api/jobs/{job_id}/result").json()
        share = client.get(f"/api/jobs/{job_id}/summary.txt")
    assert result["source_sample"]["id"] == "market"
    assert result["review_summary"]["verdict"]["level"] == "dismissed_only"
    assert result["detections"][0]["status_filtered"] == "suppressed_zone"
    assert result["detections"][0]["zone_label"] == "Diya shelf"
    assert "Market recording.mp4" in share.text
    assert clip_path.is_file()


def test_analyze_runs_job_and_returns_evidence_csv_and_result(tmp_path):
    video_path = tmp_path / "short.mp4"
    write_test_video(video_path)
    with TestClient(create_app(StubDetector(), tmp_path / "api-data")) as client:
        with video_path.open("rb") as stream:
            accepted = client.post("/api/analyze", files={"file": ("short.mp4", stream, "video/mp4")}, data={"conf": "0.3", "persistence_s": "0", "gap_s": "1", "ignore_zones": "[]"})
        assert accepted.status_code == 202
        job_id = accepted.json()["job_id"]
        for _ in range(100):
            status = client.get(f"/api/jobs/{job_id}").json()
            if status["status"] in {"done", "error"}:
                break
            time.sleep(0.02)
        assert status["status"] == "done", status
        result = client.get(f"/api/jobs/{job_id}/result").json()
        assert result["raw_detections"]
        assert result["configurations"]["baseline"]["alerts"]
        assert result["settings"]["live_flame_check"] == "measure_only"
        assert result["liveness"]["mode"] == "measure_only"
        assert result["review_summary"]["moments"][0]["liveness"]["verdict"] in {"not_calibrated", "inconclusive"}
        image_name = result["configurations"]["baseline"]["alerts"][0]["evidence_file"]
        assert client.get(f"/api/jobs/{job_id}/evidence/{image_name}").status_code == 200
        assert client.get(f"/api/jobs/{job_id}/events.csv").status_code == 200
        assert client.get(f"/api/jobs/{job_id}/report.html").status_code == 200


@pytest.mark.skipif(not settings.model_path.is_file(), reason="real fire weights are absent")
def test_health_reports_real_model_class_names():
    real_detector = FireDetector()
    with TestClient(create_app(real_detector, settings.data_dir / "test-health")) as client:
        payload = client.get("/api/health").json()
    assert payload["class_names"] == {str(k): v for k, v in real_detector.names.items()}
