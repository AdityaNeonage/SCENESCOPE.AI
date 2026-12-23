from __future__ import annotations

import json
import importlib.metadata
import csv
import hashlib
import html
import logging
import re
import shutil
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import fastapi
import pydantic
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse

from app.config import settings
from app.alert_engine import sanitize_zone_label
from app.ai_second_opinion import AICache, ai_backend_status, run_ai_second_opinion
from app.inference import SUPPORTED_EXTENSIONS, SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS, VideoRejected, analyze_image, analyze_video, reconfigure_result, write_events_csv, write_report
from app.liveness import load_calibration
from app.model import MODEL_CATALOG, ModelCatalog, model_confidence_thresholds
from app.review_summary import build_review_summary
from app.sync_bundle import hydrate_sync_result


LOGGER = logging.getLogger("scenescope")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
PROJECT_DIR = Path(__file__).resolve().parents[2]
SAMPLES_DIR = PROJECT_DIR / "samples"
CALIBRATION_PATH = PROJECT_DIR / "eval" / "calibration.json"


def _validate_live_flame_check(mode: str) -> str:
    if mode not in {"off", "measure_only", "on"}:
        raise HTTPException(422, "live_flame_check must be off, measure_only, or on.")
    if mode == "on" and load_calibration(CALIBRATION_PATH, PROJECT_DIR / "eval" / "manifest.csv") is None:
        raise HTTPException(422, "Live-flame alert filtering requires eval/calibration.json with data-derived demotion thresholds.")
    return mode


def _valid_zones(raw: str) -> list[dict[str, Any]]:
    try:
        zones = json.loads(raw or "[]")
    except json.JSONDecodeError as exc:
        raise HTTPException(422, "ignore_zones must be a JSON array of normalized rectangles.") from exc
    if not isinstance(zones, list):
        raise HTTPException(422, "ignore_zones must be a JSON array.")
    checked = []
    for zone in zones:
        if not isinstance(zone, dict):
            raise HTTPException(422, "Each ignore zone must be a rectangle object.")
        try:
            rect = {key: float(zone[key]) for key in ("x1", "y1", "x2", "y2")}
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(422, "Each zone needs x1, y1, x2, y2 coordinates.") from exc
        if any(value < 0 or value > 1 for value in rect.values()) or rect["x1"] > rect["x2"] or rect["y1"] > rect["y2"]:
            raise HTTPException(422, "Ignore-zone coordinates must be ordered and between 0 and 1.")
        if zone.get("label") is not None:
            rect["label"] = sanitize_zone_label(zone.get("label"))
        checked.append(rect)
    return checked


def _safe_sample_id(sample_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", sample_id):
        raise HTTPException(404, "Sample clip not found.")
    return sample_id


def _sample_record(sample_id: str) -> tuple[Path, dict[str, Any]]:
    sample_id = _safe_sample_id(sample_id)
    root = SAMPLES_DIR.resolve()
    clip_path = (root / f"{sample_id}.mp4").resolve()
    sidecar_path = (root / f"{sample_id}.json").resolve()
    if clip_path.parent != root or sidecar_path.parent != root or not clip_path.is_file() or not sidecar_path.is_file():
        raise HTTPException(404, "Sample clip not found.")
    try:
        metadata = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(422, "Sample metadata could not be read.") from exc
    if not isinstance(metadata, dict):
        raise HTTPException(422, "Sample metadata must be a JSON object.")
    module = str(metadata.get("module", "fire"))
    if module not in MODEL_CATALOG:
        raise HTTPException(422, "Sample metadata has an unknown module.")
    source_zones = metadata.get("suggested_zones", [])
    if not isinstance(source_zones, list):
        raise HTTPException(422, "suggested_zones must be a list.")
    checked_zones = _valid_zones(json.dumps(source_zones))
    in_training_set = str(metadata.get("in_training_set", "unknown")).lower()
    if in_training_set not in {"yes", "no", "unknown"}:
        in_training_set = "unknown"
    public_metadata = {
        "id": sample_id,
        "title": str(metadata.get("title", sample_id))[:120],
        "description": str(metadata.get("description", ""))[:500],
        "category": str(metadata.get("category", "Unspecified"))[:80],
        "module": module,
        "source": str(metadata.get("source", "Unspecified"))[:200],
        "licence": str(metadata.get("licence", "Unspecified"))[:160],
        "in_training_set": in_training_set,
        "suggested_zones": checked_zones,
    }
    return clip_path, public_metadata


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))
    except OSError:
        return []


def _evaluation_payload() -> dict[str, Any]:
    eval_dir = PROJECT_DIR / "eval"
    manifest_rows = _read_csv_rows(eval_dir / "manifest.csv")
    if not manifest_rows:
        return {
            "has_data": False,
            "steps": [
                "Add real clips you have permission to use to eval/manifest.csv.",
                "Record each clip's label, category, source, licence, and training-set provenance.",
                "Run eval/run_inference.py, then eval/evaluate.py to generate metrics.",
            ],
        }

    def counts_for(field: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in manifest_rows:
            key = (row.get(field) or "unknown").strip() or "unknown"
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    no_fire_seconds = 0.0
    all_no_fire_durations_known = True
    cache_dir = eval_dir / "cache"
    for row in manifest_rows:
        if (row.get("label") or "").strip() != "no_fire":
            continue
        clip_text = (row.get("clip_path") or "").strip()
        cache_key = hashlib.sha256(clip_text.encode("utf-8")).hexdigest()[:20]
        cache_path = cache_dir / f"{cache_key}.json"
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            no_fire_seconds += float(cached["video"]["duration_s"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            all_no_fire_durations_known = False

    fire_clips = [row for row in manifest_rows if (row.get("label") or "").strip() == "fire"]
    warnings = []
    if any((row.get("in_training_set") or "unknown").strip().lower() != "no" for row in fire_clips):
        warnings.append("NOT independent test results: at least one fire clip is not verified as separate from training data.")
    metrics = _read_csv_rows(eval_dir / "output" / "metrics.csv")
    breakdowns = _read_csv_rows(eval_dir / "output" / "breakdowns.csv")
    if not metrics:
        warnings.append("Computed metric rows are not available yet; run the evaluation command after inference.")
    if not all_no_fire_durations_known:
        warnings.append("Total no-fire duration is incomplete until every no-fire clip has an inference cache entry.")
    return {
        "has_data": True,
        "clip_counts": {
            "total": len(manifest_rows),
            "by_label": counts_for("label"),
            "by_category": counts_for("category"),
            "by_training_set": counts_for("in_training_set"),
        },
        "total_no_fire_minutes": round(no_fire_seconds / 60, 4) if all_no_fire_durations_known else None,
        "metrics": metrics,
        "breakdowns": breakdowns,
        "warnings": warnings,
    }


def _valid_models(raw: str, detector: Any) -> list[str]:
    try:
        selected = json.loads(raw or '["fire"]')
    except json.JSONDecodeError as exc:
        raise HTTPException(422, "models must be a JSON array of model keys.") from exc
    if not isinstance(selected, list) or not selected or any(not isinstance(key, str) for key in selected):
        raise HTTPException(422, "Select at least one analysis module.")
    selected = list(dict.fromkeys(selected))
    unknown = [key for key in selected if key not in MODEL_CATALOG]
    if unknown:
        raise HTTPException(422, f"Unknown analysis module(s): {', '.join(unknown)}.")
    if not hasattr(detector, "available_models"):
        selected = [key for key in selected if key == "fire"]
        if not selected:
            raise HTTPException(422, "This analysis backend supports the fire module only.")
    else:
        unavailable = [
            MODEL_CATALOG[key]["label"]
            for key in selected
            if not detector.model_paths[key].is_file()
        ]
        if unavailable:
            raise HTTPException(422, f"Selected model weights are unavailable: {', '.join(unavailable)}.")
    return selected


def _validate_media_file(input_path: Path, suffix: str) -> bool:
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(415, "Supported formats are JPG, PNG, WEBP, MP4, MOV, AVI, and WEBM.")
    is_image = suffix in SUPPORTED_IMAGE_EXTENSIONS
    if is_image:
        image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise HTTPException(400, "The uploaded file could not be decoded as an image.")
        return True

    probe = cv2.VideoCapture(str(input_path))
    if not probe.isOpened():
        probe.release()
        raise HTTPException(400, "The uploaded file could not be opened as a video.")
    probe_fps = float(probe.get(cv2.CAP_PROP_FPS) or 0)
    probe_frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    probe.release()
    if probe_fps <= 0 or probe_frames <= 0:
        raise HTTPException(400, "Video metadata is incomplete; provide a playable video with a valid frame rate.")
    if probe_frames / probe_fps > settings.max_duration_s:
        raise HTTPException(413, f"Video duration exceeds the {settings.max_duration_s} second limit.")
    return False


def create_app(
    detector: Any | None = None,
    data_dir: Path | None = None,
    vision_describer: Any | None = None,
    ai_config: Any = settings,
    sync_analysis: bool | None = None,
) -> FastAPI:
    root_dir = Path(data_dir or settings.data_dir)
    root_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir = root_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    sync_mode = bool(settings.sync_analysis if sync_analysis is None else sync_analysis)
    app_detector = detector
    stop_janitor = threading.Event()
    janitor: threading.Thread | None = None

    def clean_expired() -> None:
        retention_minutes = getattr(getattr(app.state, "ai_config", settings), "job_ttl_minutes", settings.job_ttl_minutes)
        cutoff = time.time() - retention_minutes * 60
        try:
            AICache(root_dir, retention_minutes)
        except OSError:
            LOGGER.warning("Could not remove expired AI cache entries")
        for folder in jobs_dir.iterdir():
            try:
                if folder.is_dir() and folder.stat().st_mtime < cutoff:
                    shutil.rmtree(folder, ignore_errors=True)
                    app.state.jobs.pop(folder.name, None)
            except OSError:
                LOGGER.warning("Could not remove expired job data")

    def janitor_loop() -> None:
        while not stop_janitor.wait(60):
            clean_expired()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        nonlocal app_detector, janitor
        if app_detector is None:
            # Model weights are loaded on demand when a user selects an analysis module.
            app_detector = ModelCatalog()
        application.state.detector = app_detector
        clean_expired()
        if not sync_mode:
            janitor = threading.Thread(target=janitor_loop, name="firewatch-ttl-cleaner", daemon=True)
            janitor.start()
        available = app_detector.available_models() if hasattr(app_detector, "available_models") else [{"key": "fire", "available": True}]
        LOGGER.info("SceneScope available analysis modules (sync=%s): %s", sync_mode, [item["key"] for item in available if item["available"]])
        try:
            yield
        finally:
            stop_janitor.set()
            if janitor:
                janitor.join(timeout=2)
            application.state.pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="SceneScope Threat Review API", version="0.3.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Accept", "Content-Type"],
    )
    app.state.jobs = {}
    app.state.lock = threading.RLock()
    app.state.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scenescope-media")
    app.state.detector = app_detector
    app.state.vision_describer = vision_describer
    app.state.ai_config = ai_config

    def enqueue_analysis(
        job_id: str,
        job_dir: Path,
        input_path: Path,
        is_image: bool,
        run_settings: dict[str, Any],
        source_sample: dict[str, Any] | None = None,
    ) -> None:
        with app.state.lock:
            app.state.jobs[job_id] = {
                "status": "queued", "progress": 0.0, "error": None, "updated_at": time.time(),
                "ai_progress": {"status": "off", "completed": 0, "total": 0},
            }

        def set_progress(value: float, stage: str = "Analyzing media") -> None:
            with app.state.lock:
                job = app.state.jobs.get(job_id)
                if job:
                    job.update(status="running", progress=max(0.0, min(0.99, value)), stage=stage, updated_at=time.time())

        def work() -> None:
            with app.state.lock:
                app.state.jobs[job_id].update(status="running", progress=0.01, stage="Starting analysis", updated_at=time.time())
            try:
                if is_image:
                    output = analyze_image(input_path, job_dir, app.state.detector, run_settings)
                else:
                    output = analyze_video(input_path, job_dir, app.state.detector, run_settings, set_progress)
                output["job_id"] = job_id
                if source_sample:
                    output["source_sample"] = source_sample
                result_path = job_dir / "result.json"
                temporary_result = result_path.with_suffix(".tmp")
                temporary_result.write_text(json.dumps(output, indent=2), encoding="utf-8")
                temporary_result.replace(result_path)
                write_report(job_dir / "report.html", output)
                if run_settings.get("ai_assist"):
                    active_ai_config = getattr(app.state, "ai_config", settings)
                    candidate_count = min(
                        active_ai_config.ai_max_moments,
                        len(output.get("review_summary", {}).get("moments", [])),
                    )
                    if candidate_count == 0 and "fire" in run_settings.get("selected_models", []):
                        candidate_count = 1
                    with app.state.lock:
                        app.state.jobs[job_id].update(
                            status="running",
                            progress=0.99,
                            stage="Preparing AI re-check",
                            ai_progress={"status": "running", "completed": 0, "total": candidate_count},
                            updated_at=time.time(),
                        )

                    def persist_ai_progress(ai_value: dict[str, Any], completed: int, total: int) -> None:
                        output["ai_second_opinion"] = ai_value
                        temp_path = result_path.with_suffix(".tmp")
                        temp_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
                        temp_path.replace(result_path)
                        with app.state.lock:
                            app.state.jobs[job_id].update(
                                status="running",
                                progress=0.99,
                                stage=f"AI re-checking moment {completed} of {total}",
                                ai_progress={"status": "running", "completed": completed, "total": total},
                                updated_at=time.time(),
                            )

                    try:
                        output["ai_second_opinion"] = run_ai_second_opinion(
                            output,
                            input_path,
                            job_dir,
                            user_enabled=True,
                            provider=getattr(app.state, "vision_describer", None),
                            config=active_ai_config,
                            on_update=persist_ai_progress,
                        )
                    except Exception as exc:
                        # Optional AI failures must never replace a completed detector result.
                        LOGGER.warning("Optional AI review failed (%s)", type(exc).__name__)
                        output["ai_second_opinion"] = {
                            "status": "unavailable",
                            "model_id": ai_backend_status(active_ai_config).get("model_id", ""),
                            "moments": [],
                            "headline": "",
                            "error": "The optional image review could not be completed.",
                        }
                    temp_path = result_path.with_suffix(".tmp")
                    temp_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
                    temp_path.replace(result_path)
                    ai_value = output["ai_second_opinion"]
                    with app.state.lock:
                        app.state.jobs[job_id].update(
                            ai_progress={
                                "status": ai_value.get("status", "unavailable"),
                                "completed": len(ai_value.get("moments", [])),
                                "total": candidate_count,
                            },
                            updated_at=time.time(),
                        )
                else:
                    output["ai_second_opinion"] = {
                        "status": "off", "model_id": "", "moments": [], "headline": "", "error": "",
                    }
                    temp_path = result_path.with_suffix(".tmp")
                    temp_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
                    temp_path.replace(result_path)
                set_progress(0.99, "Finalizing results")
                with app.state.lock:
                    app.state.jobs[job_id].update(status="done", progress=1.0, stage="Complete", updated_at=time.time())
            except VideoRejected as exc:
                with app.state.lock:
                    app.state.jobs[job_id].update(status="error", error=str(exc), http_status=exc.status_code, updated_at=time.time())
            except Exception as exc:  # Keep failure visible without inventing output.
                LOGGER.exception("SceneScope analysis job failed")
                with app.state.lock:
                    app.state.jobs[job_id].update(status="error", error=f"Media analysis failed: {exc}", updated_at=time.time())
            finally:
                input_path.unlink(missing_ok=True)
                try:
                    job_dir.touch()
                except OSError:
                    pass

        app.state.pool.submit(work)

    def run_analysis_sync(
        job_id: str,
        job_dir: Path,
        input_path: Path,
        is_image: bool,
        run_settings: dict[str, Any],
        source_sample: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            if is_image:
                output = analyze_image(input_path, job_dir, app.state.detector, run_settings)
            else:
                output = analyze_video(input_path, job_dir, app.state.detector, run_settings, lambda _v, _s="": None)
            output["job_id"] = job_id
            if source_sample:
                output["source_sample"] = source_sample
            write_events_csv(job_dir / "events.csv", output["configurations"])
            write_report(job_dir / "report.html", output)
            if run_settings.get("ai_assist"):
                active_ai_config = getattr(app.state, "ai_config", settings)
                try:
                    output["ai_second_opinion"] = run_ai_second_opinion(
                        output,
                        input_path,
                        job_dir,
                        user_enabled=True,
                        provider=getattr(app.state, "vision_describer", None),
                        config=active_ai_config,
                    )
                except Exception as exc:
                    LOGGER.warning("Optional AI review failed (%s)", type(exc).__name__)
                    output["ai_second_opinion"] = {
                        "status": "unavailable",
                        "model_id": ai_backend_status(active_ai_config).get("model_id", ""),
                        "moments": [],
                        "headline": "",
                        "error": "The optional image review could not be completed.",
                    }
            else:
                output["ai_second_opinion"] = {
                    "status": "off", "model_id": "", "moments": [], "headline": "", "error": "",
                }
            return hydrate_sync_result(output, job_dir, job_id)
        except VideoRejected as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            LOGGER.exception("SceneScope synchronous analysis failed")
            raise HTTPException(500, f"Media analysis failed: {exc}") from exc
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def backend_landing(request: Request):
        host = request.url.hostname or ""
        local_frontend_url = f"{request.url.scheme}://{host}:5173" if host in {"localhost", "127.0.0.1"} else None
        frontend_action = (
            f'<a class="button" href="{html.escape(local_frontend_url, quote=True)}">Open the SceneScope frontend</a>'
            if local_frontend_url else
            "<p>The web frontend is hosted separately. Open your SceneScope frontend URL to use the analyzer.</p>"
        )
        detector = app.state.detector
        device = html.escape(str(getattr(detector, "device", "loading")))
        return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SceneScope API</title>
<style>body{{font:16px Arial,sans-serif;background:#f5f4ef;color:#173e36;max-width:720px;margin:10vh auto;padding:24px}}main{{background:white;padding:32px;border:1px solid #e2e5de;border-radius:16px}}h1{{margin-top:0}}p{{color:#66746e;line-height:1.6}}.button{{display:inline-block;background:#1e5147;color:#fff;padding:12px 16px;border-radius:8px;text-decoration:none}}.links{{display:flex;gap:18px;margin-top:24px;font-size:14px}}a{{color:#27604f}}</style></head>
<body><main><h1>SceneScope Threat Review</h1><p>This address is the Python API. The user interface runs separately.</p>{frontend_action}
<p>Model service: ready · device: {device}</p><div class="links"><a href="/api/health">API health</a><a href="/docs">API documentation</a></div></main></body></html>"""

    @app.get("/api/health")
    def health():
        active_detector = app.state.detector
        if active_detector is None:
            raise HTTPException(503, "Analysis modules are not ready.")
        calibration = load_calibration(CALIBRATION_PATH, PROJECT_DIR / "eval" / "manifest.csv")
        return {
            "status": "ready",
            "sync_analysis": sync_mode,
            **active_detector.health(),
            "ai_second_opinion": ai_backend_status(getattr(app.state, "ai_config", settings)),
            "live_flame_check": {
                "calibration_available": calibration is not None,
                "can_enable": calibration is not None,
                "default_mode": "measure_only",
            },
            "limits": {"max_upload_mb": settings.max_upload_mb, "max_duration_s": settings.max_duration_s, "sample_fps": settings.sample_fps},
            "versions": {
                "python": sys.version.split()[0], "fastapi": fastapi.__version__,
                "pydantic": pydantic.__version__, "torch": importlib.metadata.version("torch"),
                "ultralytics": importlib.metadata.version("ultralytics"), "opencv": cv2.__version__,
            },
        }

    @app.get("/api/samples")
    def sample_clips():
        if not SAMPLES_DIR.is_dir():
            return {"samples": []}
        samples = []
        for clip_path in sorted(SAMPLES_DIR.glob("*.mp4")):
            sample_id = clip_path.stem
            try:
                _, metadata = _sample_record(sample_id)
            except HTTPException:
                LOGGER.warning("Skipping sample without valid sidecar metadata: %s", sample_id)
                continue
            samples.append(metadata)
        return {"samples": samples}

    @app.get("/api/samples/{sample_id}/media")
    def sample_media(sample_id: str):
        clip_path, metadata = _sample_record(sample_id)
        return FileResponse(clip_path, media_type="video/mp4", filename=f"{metadata['id']}.mp4")

    @app.get("/api/evaluation")
    def evaluation():
        return _evaluation_payload()

    @app.post("/api/analyze", status_code=202)
    async def analyze(
        file: UploadFile = File(...),
        conf: float = Form(0.35),
        persistence_s: float = Form(1.0),
        gap_s: float = Form(1.0),
        ignore_zones: str = Form("[]"),
        models: str = Form('["fire"]'),
        live_flame_check: str = Form("measure_only"),
        low_light_weapon_assist: bool = Form(False),
        ai_assist: bool = Form(False),
    ):
        if not 0 <= conf <= 1 or persistence_s < 0 or gap_s < 0:
            raise HTTPException(422, "Confidence must be 0–1 and persistence/gap must be non-negative.")
        zones = _valid_zones(ignore_zones)
        suffix = Path(file.filename or "").suffix.lower()
        selected_models = _valid_models(models, app.state.detector)
        mode = _validate_live_flame_check(live_flame_check) if "fire" in selected_models else "off"
        job_id = uuid.uuid4().hex
        job_dir = jobs_dir / job_id
        job_dir.mkdir(parents=True)
        input_path = job_dir / f"input{suffix}"
        max_bytes = settings.max_upload_mb * 1024 * 1024
        written = 0
        try:
            with input_path.open("wb") as stream:
                while chunk := await file.read(1024 * 1024):
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(413, f"File exceeds the {settings.max_upload_mb} MB upload limit.")
                    stream.write(chunk)
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        finally:
            await file.close()
        if written == 0:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(400, "Uploaded file is empty.")

        try:
            is_image = _validate_media_file(input_path, suffix)
        except HTTPException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        model_thresholds = model_confidence_thresholds(selected_models, conf)
        run_settings = {"conf": conf, "requested_conf": conf, "model_thresholds": model_thresholds, "low_light_weapon_assist": bool(low_light_weapon_assist and "weapon" in selected_models), "ai_assist": bool(ai_assist), "persistence_s": 0.0 if is_image else persistence_s, "gap_s": gap_s, "ignore_zones": zones, "sample_fps": settings.sample_fps, "raw_conf_floor": settings.raw_conf_floor, "selected_models": selected_models, "live_flame_check": mode, "filename": Path(file.filename or "uploaded media").name}
        if sync_mode:
            return JSONResponse(status_code=200, content=run_analysis_sync(job_id, job_dir, input_path, is_image, run_settings))
        enqueue_analysis(job_id, job_dir, input_path, is_image, run_settings)
        return {"job_id": job_id}

    @app.post("/api/samples/{sample_id}/analyze", status_code=202)
    def analyze_sample(
        sample_id: str,
        conf: float = Form(0.35),
        persistence_s: float = Form(1.0),
        gap_s: float = Form(1.0),
        ignore_zones: str | None = Form(None),
        live_flame_check: str = Form("measure_only"),
        low_light_weapon_assist: bool = Form(False),
        ai_assist: bool = Form(False),
    ):
        if not 0 <= conf <= 1 or persistence_s < 0 or gap_s < 0:
            raise HTTPException(422, "Confidence must be 0–1 and persistence/gap must be non-negative.")
        clip_path, metadata = _sample_record(sample_id)
        selected_models = _valid_models(json.dumps([metadata["module"]]), app.state.detector)
        mode = _validate_live_flame_check(live_flame_check) if "fire" in selected_models else "off"
        zones = _valid_zones(ignore_zones) if ignore_zones is not None else metadata["suggested_zones"]
        job_id = uuid.uuid4().hex
        job_dir = jobs_dir / job_id
        job_dir.mkdir(parents=True)
        input_path = job_dir / "input.mp4"
        if clip_path.stat().st_size > settings.max_upload_mb * 1024 * 1024:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(413, f"Sample exceeds the {settings.max_upload_mb} MB upload limit.")
        shutil.copyfile(clip_path, input_path)
        try:
            is_image = _validate_media_file(input_path, ".mp4")
        except HTTPException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        model_thresholds = model_confidence_thresholds(selected_models, conf)
        run_settings = {
            "conf": conf, "requested_conf": conf, "model_thresholds": model_thresholds,
            "low_light_weapon_assist": bool(low_light_weapon_assist and "weapon" in selected_models), "persistence_s": persistence_s,
            "ai_assist": bool(ai_assist),
            "gap_s": gap_s, "ignore_zones": zones, "sample_fps": settings.sample_fps,
            "raw_conf_floor": settings.raw_conf_floor, "selected_models": selected_models,
            "live_flame_check": mode,
            "filename": f"{metadata['title']}.mp4",
        }
        if sync_mode:
            return JSONResponse(status_code=200, content=run_analysis_sync(job_id, job_dir, input_path, is_image, run_settings, metadata))
        enqueue_analysis(job_id, job_dir, input_path, is_image, run_settings, metadata)
        return {"job_id": job_id}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        with app.state.lock:
            job = app.state.jobs.get(job_id)
            if not job:
                raise HTTPException(404, "Job not found or expired.")
            return {key: job.get(key) for key in ("status", "progress", "stage", "error", "ai_progress")}

    def load_result(job_id: str, allow_ai_partial: bool = False) -> dict[str, Any]:
        with app.state.lock:
            job = app.state.jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found or expired.")
        if job["status"] == "error":
            raise HTTPException(job.get("http_status", 422), job.get("error") or "Job failed.")
        path = jobs_dir / job_id / "result.json"
        if job["status"] != "done":
            partial_ready = (
                allow_ai_partial
                and job["status"] == "running"
                and (job.get("ai_progress") or {}).get("status") == "running"
                and path.is_file()
            )
            if not partial_ready:
                raise HTTPException(409, "Analysis is still running.")
        if not path.is_file():
            raise HTTPException(404, "Result files expired.")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/api/jobs/{job_id}/result")
    def job_result(job_id: str, partial: bool = Query(False)):
        return load_result(job_id, allow_ai_partial=partial)

    @app.get("/api/jobs/{job_id}/summary.txt", response_class=PlainTextResponse)
    def job_summary_text(job_id: str):
        result = load_result(job_id)
        summary = result.get("review_summary")
        if not summary:
            run_settings = result.get("settings", {})
            summary = build_review_summary(
                result.get("raw_detections", []),
                module_key="threats" if len(run_settings.get("selected_models") or []) > 1 else (run_settings.get("selected_models") or ["objects"])[0],
                confidence_threshold=float(run_settings.get("conf", 0.35)),
                model_thresholds=run_settings.get("model_thresholds"),
                persistence_s=float(run_settings.get("persistence_s", 0.0)),
                gap_s=float(run_settings.get("gap_s", 1.0)),
                ignore_zones=run_settings.get("ignore_zones", []),
                sample_fps=float(result.get("sample_fps", settings.sample_fps)),
                filename=str(run_settings.get("filename", "uploaded media")),
                job_id=job_id,
                evidence_files=result.get("evidence_files", []),
            )
        return PlainTextResponse(summary["share_text"], headers={"Content-Disposition": f'attachment; filename="scenescope-{job_id}-summary.txt"'})

    @app.post("/api/realert")
    def realert_stateless(payload: dict[str, Any] = Body(...)):
        """Stateless filter recomputation for serverless deployments without persistent job storage."""
        try:
            conf = float(payload["conf"])
            persistence_s = float(payload["persistence_s"])
            gap_s = float(payload.get("gap_s", 1.0))
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(422, "conf, persistence_s, and gap_s must be numbers.") from exc
        if not 0 <= conf <= 1 or persistence_s < 0 or gap_s < 0:
            raise HTTPException(422, "Confidence must be 0–1 and persistence/gap must be non-negative.")
        zones = _valid_zones(json.dumps(payload.get("ignore_zones", [])))
        result = payload.get("result")
        if not isinstance(result, dict):
            raise HTTPException(422, "result object is required.")
        custom = reconfigure_result(result, conf, persistence_s, gap_s, zones)
        merged = dict(result)
        merged["configurations"] = dict(result.get("configurations") or {})
        merged["configurations"]["custom"] = custom
        merged["current_settings"] = {
            "conf": conf,
            "model_thresholds": custom.get("model_thresholds", {}),
            "persistence_s": persistence_s,
            "gap_s": gap_s,
            "ignore_zones": zones,
        }
        merged["review_summary"] = custom["review_summary"]
        merged["detections"] = custom["detections"]
        job_id = str(result.get("job_id") or uuid.uuid4().hex)
        scratch_dir = jobs_dir / f"realert-{uuid.uuid4().hex}"
        try:
            scratch_dir.mkdir(parents=True, exist_ok=True)
            write_events_csv(scratch_dir / "events.csv", merged["configurations"])
            write_report(scratch_dir / "report.html", merged)
            events_csv = (scratch_dir / "events.csv").read_text(encoding="utf-8")
            report_html = (scratch_dir / "report.html").read_text(encoding="utf-8")
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)
        for name, data_url in (payload.get("evidence_data_urls") or {}).items():
            if isinstance(name, str) and isinstance(data_url, str) and data_url.startswith("data:"):
                report_html = report_html.replace(f"/api/jobs/{scratch_dir.name}/evidence/{name}", data_url)
                report_html = report_html.replace(f"/api/jobs/{job_id}/evidence/{name}", data_url)
                for moment in (custom.get("review_summary") or {}).get("moments") or []:
                    if str(moment.get("evidence_url") or "").endswith(f"/evidence/{name}"):
                        moment["evidence_url"] = data_url
        custom["events_csv"] = events_csv
        custom["report_html"] = report_html
        custom["summary_txt"] = str((custom.get("review_summary") or {}).get("share_text") or "")
        return custom

    @app.post("/api/jobs/{job_id}/realert")
    def realert(job_id: str, conf: float = Form(...), persistence_s: float = Form(...), gap_s: float = Form(1.0), ignore_zones: str = Form("[]")):
        if not 0 <= conf <= 1 or persistence_s < 0 or gap_s < 0:
            raise HTTPException(422, "Confidence must be 0–1 and persistence/gap must be non-negative.")
        zones = _valid_zones(ignore_zones)
        result = load_result(job_id)
        custom = reconfigure_result(result, conf, persistence_s, gap_s, zones)
        result["configurations"]["custom"] = custom
        result["current_settings"] = {"conf": conf, "model_thresholds": custom.get("model_thresholds", {}), "persistence_s": persistence_s, "gap_s": gap_s, "ignore_zones": zones}
        result["review_summary"] = custom["review_summary"]
        result["detections"] = custom["detections"]
        result["job_id"] = job_id
        job_dir = jobs_dir / job_id
        (job_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        write_events_csv(job_dir / "events.csv", result["configurations"])
        write_report(job_dir / "report.html", result)
        return custom

    @app.get("/api/jobs/{job_id}/evidence/{filename}")
    def evidence(job_id: str, filename: str):
        if Path(filename).name != filename or not filename.endswith(".jpg"):
            raise HTTPException(404, "Evidence image not found.")
        path = jobs_dir / job_id / "evidence" / filename
        if not path.is_file():
            raise HTTPException(404, "Evidence image not found or expired.")
        return FileResponse(path, media_type="image/jpeg", filename=filename)

    @app.get("/api/jobs/{job_id}/ai-evidence/{filename}")
    def ai_evidence(job_id: str, filename: str):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id) or Path(filename).name != filename or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}\.jpg", filename):
            raise HTTPException(404, "AI review frame not found.")
        directory = (jobs_dir / job_id / "ai_evidence").resolve()
        path = (directory / filename).resolve()
        if path.parent != directory or not path.is_file():
            raise HTTPException(404, "AI review frame not found or expired.")
        return FileResponse(path, media_type="image/jpeg", filename=filename)

    @app.get("/api/jobs/{job_id}/liveness/{filename}")
    def liveness_diagnostic(job_id: str, filename: str):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id) or Path(filename).name != filename or not filename.endswith(".png"):
            raise HTTPException(404, "Liveness diagnostic image not found.")
        directory = (jobs_dir / job_id / "liveness").resolve()
        path = (directory / filename).resolve()
        if path.parent != directory or not path.is_file():
            raise HTTPException(404, "Liveness diagnostic image not found or expired.")
        return FileResponse(path, media_type="image/png", filename=filename)

    @app.get("/api/jobs/{job_id}/events.csv")
    def csv_download(job_id: str):
        load_result(job_id)
        path = jobs_dir / job_id / "events.csv"
        return FileResponse(path, media_type="text/csv", filename=f"scenescope-{job_id}.csv")

    @app.get("/api/jobs/{job_id}/report.html")
    def report_download(job_id: str):
        load_result(job_id)
        path = jobs_dir / job_id / "report.html"
        return FileResponse(path, media_type="text/html", filename=f"scenescope-{job_id}-report.html")

    return app


app = create_app()
