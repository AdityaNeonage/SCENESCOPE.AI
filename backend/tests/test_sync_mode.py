from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app


class StubCatalog:
    device = "cpu"
    model_paths = {"fire": Path(__file__), "weapon": Path(__file__), "injury": Path(__file__)}

    def available_models(self):
        return [
            {"key": "fire", "label": "Fire", "description": "Fire test", "available": True, "filename": "fire_best.pt", "recommended_confidence": 0.35, "experimental": False},
            {"key": "weapon", "label": "Weapon", "description": "Weapon test", "available": True, "filename": "gun_best.pt", "recommended_confidence": 0.70, "experimental": True},
            {"key": "injury", "label": "Injury", "description": "Injury test", "available": True, "filename": "injury_best.pt", "recommended_confidence": 0.35, "experimental": False},
        ]

    def predict_many(self, frame, model_keys, *, low_light_weapon_assist=False):
        h, w = frame.shape[:2]
        return [{
            "model_key": model_keys[0],
            "model_label": "Fire",
            "inference_view": "original",
            "class_name": "fire",
            "conf": 0.85,
            "bbox_xyxy_normalized": [0.2, 0.2, 0.6, 0.6],
            "bbox_xyxy": [w * 0.2, h * 0.2, w * 0.6, h * 0.6],
        }]

    def health_for(self, model_keys):
        return [{"key": key, "label": key, "model_file": f"{key}.pt", "sha256_short": "stub", "class_names": {"0": key}, "device": "cpu"} for key in model_keys]

    def health(self):
        return {
            "model_file": "selected per analysis",
            "sha256_short": "per model",
            "task": "detect",
            "imgsz": 640,
            "class_names": {},
            "chosen_fire_classes": [],
            "device": "cpu",
            "available_models": self.available_models(),
        }


def _make_test_image(path: Path) -> bytes:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[30:90, 40:120] = (0, 120, 255)
    ok, buf = cv2.imencode(".jpg", image)
    assert ok
    data = buf.tobytes()
    path.write_bytes(data)
    return data


def _make_test_video(path: Path) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 6, (96, 64))
    assert writer.isOpened()
    for index in range(12):
        frame = np.zeros((64, 96, 3), dtype=np.uint8)
        frame[:, :, 1] = index * 15
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def test_sync_mode_image_returns_inline_result_and_cleans_up(tmp_path):
    img_bytes = _make_test_image(tmp_path / "sample.jpg")
    with TestClient(create_app(StubCatalog(), tmp_path / "data", sync_analysis=True)) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["sync_analysis"] is True

        resp = client.post(
            "/api/analyze",
            files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
            data={"conf": "0.35", "persistence_s": "0", "gap_s": "1.0", "ignore_zones": "[]", "models": '["fire"]', "live_flame_check": "off"},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["sync_complete"] is True
        assert payload["events_csv"]
        assert payload["report_html"]
        assert payload["summary_txt"]
        assert payload["evidence_data_urls"]
        for data_url in payload["evidence_data_urls"].values():
            assert data_url.startswith("data:image/jpeg;base64,")
        moments = payload["review_summary"]["moments"]
        assert moments
        assert moments[0]["evidence_url"].startswith("data:image/jpeg;base64,")
        assert list((tmp_path / "data" / "jobs").iterdir()) == []

        # Stateless realert works without any server-side job state.
        compact = {k: v for k, v in payload.items() if k not in {"evidence_data_urls", "events_csv", "report_html", "summary_txt"}}
        realert = client.post(
            "/api/realert",
            json={
                "result": compact,
                "evidence_data_urls": payload["evidence_data_urls"],
                "conf": 0.95,
                "persistence_s": 0.0,
                "gap_s": 1.0,
                "ignore_zones": [],
            },
        )
        assert realert.status_code == 200
        custom = realert.json()
        assert custom["events_csv"]
        assert custom["report_html"]
        assert custom["review_summary"]["moments"] == []


def test_sync_mode_video_returns_inline_result(tmp_path):
    vid_bytes = _make_test_video(tmp_path / "sample.mp4")
    with TestClient(create_app(StubCatalog(), tmp_path / "data", sync_analysis=True)) as client:
        resp = client.post(
            "/api/analyze",
            files={"file": ("sample.mp4", vid_bytes, "video/mp4")},
            data={"conf": "0.35", "persistence_s": "0.5", "gap_s": "1.0", "ignore_zones": "[]", "models": '["fire"]', "live_flame_check": "off"},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["sync_complete"] is True
        assert payload["media_type"] == "video"
        assert payload["evidence_data_urls"]
        assert list((tmp_path / "data" / "jobs").iterdir()) == []
