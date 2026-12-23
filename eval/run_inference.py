from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import settings
from app.inference import analyze_video
from app.model import FireDetector


def file_key(clip_path: str) -> str:
    return hashlib.sha256(clip_path.encode("utf-8")).hexdigest()[:20]


def content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the real FireWatch model once on each manifest clip.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "eval" / "manifest.csv")
    parser.add_argument("--cache", type=Path, default=ROOT / "eval" / "cache")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    with args.manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        print("Manifest is empty. No inference was run; no data was generated.")
        return

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    detector = FireDetector()
    for row_number, row in enumerate(rows, start=2):
        clip_text = (row.get("clip_path") or "").strip()
        if not clip_text:
            raise SystemExit(f"Manifest row {row_number} has an empty clip_path.")
        clip = Path(clip_text)
        if not clip.is_absolute():
            clip = args.manifest.resolve().parent / clip
        if not clip.is_file():
            raise SystemExit(f"Manifest row {row_number}: clip not found: {clip}")
        label = (row.get("label") or "").strip()
        if label not in {"fire", "no_fire"}:
            raise SystemExit(f"Manifest row {row_number}: label must be fire or no_fire.")

        key = file_key(clip_text)
        cache_path = args.cache / f"{key}.json"
        clip_sha256 = content_hash(clip)
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("model_sha256") == detector.sha256 and cached.get("clip_sha256") == clip_sha256:
                print(f"[{row_number - 1}/{len(rows)}] Cache hit: {clip.name}")
                continue

        temp_job = Path(tempfile.mkdtemp(prefix="firewatch-eval-", dir=settings.data_dir))
        try:
            result = analyze_video(
                clip, temp_job, detector,
                {"conf": 0.5, "persistence_s": 0.0, "gap_s": 1.0, "ignore_zones": []},
            )
            payload = {
                "clip_path": clip_text,
                "label": label,
                "fire_onset_s": (row.get("fire_onset_s") or "").strip(),
                "category": (row.get("category") or "").strip(),
                "source": (row.get("source") or "").strip(),
                "licence": (row.get("licence") or "").strip(),
                "in_training_set": (row.get("in_training_set") or "unknown").strip().lower(),
                "zones_json": (row.get("zones_json") or "").strip(),
                "notes": (row.get("notes") or "").strip(),
                "model_sha256": detector.sha256,
                "clip_sha256": clip_sha256,
                "video": result["video"],
                "raw_detections": result["raw_detections"],
            }
            cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[{row_number - 1}/{len(rows)}] Inferred {clip.name}: {len(payload['raw_detections'])} raw detections")
        finally:
            shutil.rmtree(temp_job, ignore_errors=True)


if __name__ == "__main__":
    main()
