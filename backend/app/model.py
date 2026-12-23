from __future__ import annotations

import hashlib
import logging
import os
import threading
import urllib.request
from pathlib import Path
from typing import Any

import cv2

from app.config import settings


LOGGER = logging.getLogger(__name__)


class FireDetector:
    """Real YOLO fire detector; errors are surfaced and never become fake output."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.path = (model_path or settings.model_path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        ultralytics_dir = settings.data_dir / "ultralytics"
        ultralytics_dir.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(ultralytics_dir)
        os.environ["ULTRALYTICS_SETTINGS_DIR"] = str(ultralytics_dir)
        if not self.path.is_file() and settings.model_url:
            self._download_model()
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Fire model not found at {self.path}. Set MODEL_PATH or MODEL_URL."
            )

        try:
            import torch
            from ultralytics import YOLO
        except Exception as exc:
            raise RuntimeError(f"Unable to import PyTorch/Ultralytics: {exc}") from exc

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        try:
            self.model = YOLO(str(self.path))
        except Exception as exc:
            raise RuntimeError(f"Unable to load fire weights {self.path.name}: {exc}") from exc

        raw_names = self.model.names
        self.names = {int(index): str(name) for index, name in raw_names.items()} if isinstance(raw_names, dict) else dict(enumerate(map(str, raw_names)))
        configured = {name.casefold() for name in settings.fire_class_names}
        if configured:
            chosen = {index: name for index, name in self.names.items() if name.casefold() in configured}
        else:
            chosen = {
                index: name for index, name in self.names.items()
                if "fire" in name.casefold() or "smoke" in name.casefold()
            }
        if not chosen:
            raise RuntimeError(
                f"No fire/smoke classes selected from model classes {self.names}; check FIRE_CLASS_NAMES."
            )
        self.chosen_classes = chosen
        self.class_names = list(chosen.values())
        self.sha256 = self._sha256(self.path)
        if settings.model_sha256 and self.sha256.casefold() != settings.model_sha256.casefold():
            raise RuntimeError("Fire model SHA-256 does not match MODEL_SHA256")
        LOGGER.info("Using fire classes at startup: %s", self.chosen_classes)

    def _download_model(self) -> None:
        temp_path = self.path.with_suffix(self.path.suffix + ".download")
        try:
            LOGGER.info("Downloading fire model from MODEL_URL")
            urllib.request.urlretrieve(settings.model_url, temp_path)
            if settings.model_sha256:
                actual = self._sha256(temp_path)
                if actual.casefold() != settings.model_sha256.casefold():
                    raise RuntimeError("Downloaded model sha256 does not match MODEL_SHA256")
            temp_path.replace(self.path)
        finally:
            temp_path.unlink(missing_ok=True)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def predict(self, frame: Any) -> list[dict[str, Any]]:
        result = self.model.predict(
            frame,
            conf=settings.raw_conf_floor,
            imgsz=settings.imgsz,
            device=self.device,
            classes=list(self.chosen_classes),
            verbose=False,
        )[0]
        height, width = frame.shape[:2]
        items: list[dict[str, Any]] = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
            class_index = int(box.cls[0]) if box.cls is not None else next(iter(self.chosen_classes))
            items.append({
                "class_name": self.names[class_index],
                "conf": float(box.conf[0]),
                "bbox_xyxy_normalized": [
                    max(0.0, min(1.0, x1 / width)),
                    max(0.0, min(1.0, y1 / height)),
                    max(0.0, min(1.0, x2 / width)),
                    max(0.0, min(1.0, y2 / height)),
                ],
                "bbox_xyxy": [x1, y1, x2, y2],
            })
        return items

    def health(self) -> dict[str, Any]:
        """Return metadata for the configured single-model detector."""
        return {
            "model_file": self.path.name,
            "sha256_short": self.sha256[:12],
            "task": str(self.model.task),
            "imgsz": settings.imgsz,
            "class_names": {str(key): value for key, value in self.names.items()},
            "chosen_fire_classes": list(self.chosen_classes.values()),
            "device": self.device,
        }


MODEL_CATALOG = {
    "objects": {
        "file": "yolov8n.pt",
        "label": "Common objects",
        "description": "General objects such as people, vehicles, bags, and furniture.",
        "recommended_confidence": 0.35,
    },
    "fire": {
        "file": "fire_best.pt",
        "label": "Fire",
        "description": "Fire-like visual detections; not a fire alarm.",
        "recommended_confidence": 0.35,
    },
    "weapon": {
        "file": "gun_best.pt",
        "label": "Possible firearm-like object (experimental)",
        "description": "Experimental. Can mistake furniture, smoke, or background patterns for a firearm.",
        "recommended_confidence": 0.70,
        "experimental": True,
        "max_box_area_fraction": 0.08,
    },
    "injury": {
        "file": "injury_best.pt",
        "label": "Injury appearance",
        "description": "Appearance-based labels only; seek qualified clinical advice for health concerns.",
        "recommended_confidence": 0.35,
    },
    "number_plate": {
        "file": "numberplate_best.pt",
        "label": "Number plate",
        "description": "Locates number plates; does not read plate text.",
        "recommended_confidence": 0.35,
    },
    "currency": {
        "file": "currency_best.pt",
        "label": "Currency",
        "description": "Locates currency-like objects; does not identify value or authenticity.",
        "recommended_confidence": 0.35,
    },
}


def recommended_confidence(model_keys: list[str]) -> float:
    """Return the strictest recommended minimum for the selected analysis modules."""
    return max(
        (float(MODEL_CATALOG.get(key, {}).get("recommended_confidence", 0.35)) for key in model_keys),
        default=0.35,
    )


def model_confidence_thresholds(model_keys: list[str], requested: float) -> dict[str, float]:
    """Keep each detector at its own review floor when more than one model is selected."""
    return {
        key: max(float(requested), float(MODEL_CATALOG.get(key, {}).get("recommended_confidence", 0.35)))
        for key in model_keys
    }


def enhance_low_light_weapon(frame):
    """Experimental brightness and local-contrast pass used only by the weapon model."""
    import numpy as np

    values = np.arange(256, dtype=np.float32) / 255.0
    gamma_lut = np.clip(np.power(values, 0.68) * 255.0, 0, 255).astype(np.uint8)
    brightened = cv2.LUT(frame, gamma_lut)
    lab = cv2.cvtColor(brightened, cv2.COLOR_BGR2LAB)
    luminance, channel_a, channel_b = cv2.split(lab)
    luminance = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(luminance)
    return cv2.cvtColor(cv2.merge((luminance, channel_a, channel_b)), cv2.COLOR_LAB2BGR)


class ModelCatalog:
    """Lazily load the project's existing YOLO weights for selected analysis modules."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = (model_dir or settings.model_dir).resolve()
        self.model_paths = {key: self.model_dir / spec["file"] for key, spec in MODEL_CATALOG.items()}
        # Preserve MODEL_PATH as the established override for the fire model.
        self.model_paths["fire"] = settings.model_path.resolve()
        self.model_paths["objects"] = settings.objects_model_path.resolve()
        self._models: dict[str, Any] = {}
        self._lock = threading.RLock()
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        ultralytics_dir = settings.data_dir / "ultralytics"
        ultralytics_dir.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(ultralytics_dir)
        os.environ["ULTRALYTICS_SETTINGS_DIR"] = str(ultralytics_dir)
        try:
            import torch
        except Exception as exc:
            raise RuntimeError(f"Unable to import PyTorch: {exc}") from exc
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    def available_models(self) -> list[dict[str, Any]]:
        return [
            {
                "key": key,
                "label": spec["label"],
                "description": spec["description"],
                "available": self.model_paths[key].is_file(),
                "filename": self.model_paths[key].name,
                "recommended_confidence": float(spec.get("recommended_confidence", 0.35)),
                "experimental": bool(spec.get("experimental", False)),
            }
            for key, spec in MODEL_CATALOG.items()
        ]

    def _load(self, key: str) -> Any:
        if key not in MODEL_CATALOG:
            raise ValueError(f"Unknown analysis module: {key}.")
        with self._lock:
            if key in self._models:
                return self._models[key]
            path = self.model_paths[key]
            if not path.is_file():
                raise FileNotFoundError(f"Model for {MODEL_CATALOG[key]['label']} is missing: {path}")
            try:
                from ultralytics import YOLO
                model = YOLO(str(path))
            except Exception as exc:
                raise RuntimeError(f"Could not load the {MODEL_CATALOG[key]['label']} model: {exc}") from exc
            self._models[key] = model
            return model

    def predict_many(
        self, frame: Any, model_keys: list[str], *, low_light_weapon_assist: bool = False,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        height, width = frame.shape[:2]
        for key in model_keys:
            model = self._load(key)
            prediction_frame = (
                enhance_low_light_weapon(frame)
                if key == "weapon" and low_light_weapon_assist else frame
            )
            try:
                result = model.predict(
                    prediction_frame,
                    conf=settings.raw_conf_floor,
                    imgsz=settings.imgsz,
                    device=self.device,
                    verbose=False,
                )[0]
            except Exception as exc:
                raise RuntimeError(f"Inference failed for {MODEL_CATALOG[key]['label']}: {exc}") from exc
            raw_names = model.names
            names = {int(index): str(name) for index, name in raw_names.items()} if isinstance(raw_names, dict) else dict(enumerate(map(str, raw_names)))
            for box in result.boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                class_index = int(box.cls[0]) if box.cls is not None else 0
                items.append({
                    "model_key": key,
                    "model_label": MODEL_CATALOG[key]["label"],
                    "inference_view": "low_light_enhanced" if key == "weapon" and low_light_weapon_assist else "original",
                    "class_name": names.get(class_index, str(class_index)),
                    "conf": float(box.conf[0]),
                    "bbox_xyxy_normalized": [
                        max(0.0, min(1.0, x1 / width)),
                        max(0.0, min(1.0, y1 / height)),
                        max(0.0, min(1.0, x2 / width)),
                        max(0.0, min(1.0, y2 / height)),
                    ],
                    "bbox_xyxy": [x1, y1, x2, y2],
                })
        return items

    def health_for(self, model_keys: list[str]) -> list[dict[str, Any]]:
        rows = []
        for key in model_keys:
            model = self._load(key)
            path = self.model_paths[key]
            raw_names = model.names
            names = {str(index): str(name) for index, name in raw_names.items()} if isinstance(raw_names, dict) else {str(index): str(name) for index, name in enumerate(raw_names)}
            rows.append({
                "key": key,
                "label": MODEL_CATALOG[key]["label"],
                "model_file": path.name,
                "sha256_short": FireDetector._sha256(path)[:12],
                "class_names": names,
                "device": self.device,
            })
        return rows

    def health(self) -> dict[str, Any]:
        return {
            "model_file": "selected per analysis",
            "sha256_short": "per model",
            "task": "detect",
            "imgsz": settings.imgsz,
            "class_names": {},
            "chosen_fire_classes": [],
            "device": self.device,
            "available_models": self.available_models(),
        }


def annotate_frame(frame, detections: list[dict[str, Any]], title: str):
    annotated = frame.copy()
    for item in detections:
        x1, y1, x2, y2 = map(int, item["bbox_xyxy"])
        if item.get("model_key") == "weapon":
            label = f'POSSIBLE FIREARM-LIKE MATCH {item["conf"]:.2f}'
            color = (0, 145, 230)
        else:
            prefix = f'{item["model_label"]}: ' if item.get("model_label") else ""
            label = f'{prefix}{item["class_name"]} {item["conf"]:.2f}'
            color = (36, 132, 83)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 38), (18, 24, 36), -1)
    cv2.putText(annotated, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (245, 245, 245), 2)
    return annotated
