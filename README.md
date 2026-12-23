# SceneScope AI

SceneScope AI is a visual review web app. Upload a still image or a short recorded clip, choose Fire, Weapon, or both, inspect marked evidence and a plain-language summary, and export a CSV or printable HTML report. When both detectors run, their labels remain separate in the review feed.

The project uses six model modules already in this workspace:

- **Common objects:** the general YOLOv8n COCO model (`yolov8n.pt`).
- **Fire:** the project's fire detector (`fire_best.pt`).
- **Weapon:** the project's gun detector (`gun_best.pt`).
- **Injury appearance:** trained labels `injured` and `notinjured` (`injury_best.pt`).
- **Number plate:** plate localization only (`numberplate_best.pt`); it does not read plate text.
- **Currency:** currency-like object localization (`currency_best.pt`); it does not identify denomination or authenticity.

The app reports detected labels, model scores, sample times, candidate episodes, annotated evidence frames, per-label visualizations, and media-level metadata. For video, detections are sampled over time; still images are analyzed as one frame. An optional, separately labelled vision-language second opinion can describe selected detector evidence after the reviewer enables it; it never changes detector alerts.

## Review Desk workflow

The default Review Desk is designed for a short, guided demonstration. A reviewer uploads one image or clip, chooses one or both available threat models, and examines the synchronized playback overlay, candidate moments, filter funnel, and downloadable summary/CSV/HTML report. The overlay can show raw model matches or the matches that remain after the selected filters. Dashed boxes identify matches that were filtered; a box is a visual model suggestion, not a verified event.

Before analysis, the reviewer may draw normalized ignore zones and give each zone a label. A detection is filtered by a zone only when its box centre falls inside that zone. The threshold and persistence controls affect the review output; changing them reuses stored detections rather than running the model again. The uploaded source file is removed after processing, while generated evidence frames and reports remain under the configured job retention period.

The Samples panel is optional. It lists only MP4 clips accompanied by a valid JSON sidecar under `samples/`; a sample is sent through the same inference path as an upload, and the original sample file is preserved. See [`samples/README.md`](samples/README.md) for the metadata format. The repository contains no sample clips.

## Evaluation and research question

The Evaluation page reads the real manifest, inference cache, and CSV outputs in `eval/`. Its comparison at confidence 0.50 shows the baseline, persistence-only, and persistence-plus-zones configurations. Category and training-provenance counts come from manifest entries. Metric values appear only after real clips have been labeled, inferred, and evaluated. The current manifest and metric tables are header-only, so the current project has no measured evaluation results to report.

The focused research question is: **On a documented set of recorded clips, how do temporal persistence and reviewer-drawn ignore zones change the fire detector's false-alert rate, fire-clip recall, and detection delay?** Results are meaningful only if clip provenance is recorded and test clips are independent of model training material. Unknown overlap must be disclosed; the interface warns when the manifest does not mark every fire clip as independent.

### Experimental live-flame evidence

The Fire module also has an experiment-first check for a possible flame shown as a printed image, poster, or still picture on a phone or monitor. It measures motion after frame alignment, temporal flicker, and correlation between the flame region and nearby scene brightness. It is a review cue, not proof; a video replay on a screen is a known difficult case. A single image cannot show whether a flame is live.

The setting defaults to **measure only**. In that mode the app displays measurements and diagnostic plots but does not change alert states. **On** is available only when `eval/calibration.json` contains valid thresholds derived by `eval/calibrate_liveness.py` from calibration-split clips in the current manifest. Only a clear calibrated static-picture result can move an alert to the dismissed list; low-quality or uncertain measurements leave it visible. The feature reads at most 150 native-rate frames from a six-second window and analyzes at most three strongest fire alert episodes per job. It uses the temporary upload before the normal cleanup step and adds no external service.

The paired recording and split protocol is in [`docs/LIVENESS_PROTOCOL.md`](docs/LIVENESS_PROTOCOL.md). The feature evaluation is performed only on `split=test` clips and reports screen-replay results separately. The current manifest has no clips, so there are no calibration thresholds or live-flame evaluation results.

A short presentation walkthrough is in [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md). It intentionally uses the results visible in the running app instead of assuming sample detections or accuracy values.

The weapon module is opt-in and marked experimental. It uses a minimum score threshold of 0.70 and hides weapon-model boxes covering more than 8% of an image. This conservative geometry rule removes broad background matches seen in saved false-positive examples; it can also hide a close-up firearm. Neither the threshold nor the box-size rule proves a correct detection, and the original `gun_best.pt` model has not been retrained.

**Scope:** the trained modules are object detectors, not a general scene-captioning model. The optional Gemini note is a separate appearance description and may also be wrong. Neither system can establish cause, intent, identity, medical diagnosis, or whether an object is a real-world threat. Confidence scores are not calibrated probabilities, and results must be reviewed by a person. This is not an emergency, medical, or law-enforcement decision system.

## Optional AI second opinion

The opt-in Google AI Studio integration uses Gemini for short structured descriptions of selected Fire/Weapon evidence crops. It is off by default and requires a backend API key and explicit per-review consent. The browser never receives the key. With AI assist on, selected crops are sent to Google; face blurring is best-effort. Review the privacy, limits, and evaluation process in [`docs/AI_SECOND_OPINION.md`](docs/AI_SECOND_OPINION.md). The integration does not fine-tune the detectors or promise better accuracy.

## Research focus

The evaluation component studies the fire detector's false-alert trade-off: how temporal persistence and user-drawn ignore zones affect candidate alerts and delay in recorded clips. The other modules broaden the software demonstration; they do not yet have independent accuracy claims in the paper. No accuracy number should be reported until clips are labeled and evaluated. The original fire model's training-data provenance is unknown, so test-set independence must be reported as unknown unless verified.

## Architecture

- `frontend/` is a React + Vite single-page app and can be deployed to Vercel.
- `backend/` is a Python FastAPI service using Ultralytics YOLO and OpenCV. It lazily loads only the modules selected for an analysis, then caches them in memory.
- The browser uploads images or clips directly to the backend. Vercel hosts the interface; it does not host these PyTorch model weights or run this inference service. Vercel Functions have a 4.5 MB request limit by default; a 20 MiB request-body option is currently documented as a public beta. This app's backend upload limit is 50 MB, so media should go directly to the backend. See [Vercel Function limits](https://vercel.com/docs/functions/limitations) and [the 20 MiB beta announcement](https://vercel.com/changelog/vercel-functions-now-support-request-bodies-up-to-20mib).
- The backend stores job state in memory and result/evidence files under `DATA_DIR` for the configured TTL. It deletes the uploaded source media after processing. This is a small demonstration architecture, not a multi-replica production queue.
- Missing model weights or inference failures are surfaced. There is no simulated-detection fallback.

## Model files and limitations

Local model paths default to the workspace's `models/` directory, except the general `yolov8n.pt` weight which defaults to the workspace root. The injury detector includes both `injured` and `notinjured`. The number-plate and currency modules only detect boxes; neither performs OCR or authenticity/value checks.

A model can miss objects or produce false detections. Lighting, camera angle, distance, compression, occlusion, and domain differences affect results. Only the fire detector currently has an evaluation harness in `eval/`; its manifest starts empty. Training/validation plots are not independent test results.

## Local run on Windows PowerShell

Use Python 3.11. The local model files are in the workspace `models/` directory plus the root `yolov8n.pt` general-object weight.

### Backend

```powershell
cd .\firewatch\backend
& ".\.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8010 --no-access-log
```

Use the project's `.venv` interpreter explicitly; do not rely on whichever environment happens to be active in the shell. This workspace's `.venv` reuses the existing Python 3.11 packages. In a clean checkout, create `.venv`, install `requirements-dev.txt` there, then use the same explicit interpreter path. The backend automatically chooses CUDA if available and otherwise CPU. It reports available model files in `/api/health` and loads selected weights on demand.

To expose the optional second-opinion switch, set the backend variables in that same PowerShell session before starting Uvicorn. The key prompt is hidden; enter a rotated Google AI Studio key. The app sends no frames to Google until AI assist is enabled in the browser and a review is submitted.

```powershell
$env:AI_SECOND_OPINION_ENABLED = "true"
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
$geminiKeySecure = Read-Host "Enter rotated Google AI Studio key" -AsSecureString
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $geminiKeySecure).Password
Remove-Variable geminiKeySecure
```

### Frontend

Open a second PowerShell window:

```powershell
cd .\firewatch\frontend
& "..\backend\.venv\Scripts\python.exe" .\serve_dist.py --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`. Upload a JPG, PNG, WEBP, or short video (up to 50 MB; video duration up to 90 seconds), choose available analysis modules, then review the detections, charts, evidence frames, and exported report. This command serves the built frontend and does not require npm packages.

To rebuild after changing frontend source, set the API origin and build before starting the static server:

```powershell
$env:VITE_API_BASE = "http://127.0.0.1:8010"
npm run build
```

To test filters without running inference again, change confidence, persistence, gap, or the ignore zones after analysis. The app calls `/realert` using the stored detections. Download the event CSV and open the HTML report to inspect exports.

### Tests and evaluation

Backend unit/API tests:

```powershell
cd .\firewatch\backend
pytest -q
```

Frontend production build:

```powershell
cd .\firewatch\frontend
npm run build
```

Evaluation instructions are in [`eval/README.md`](eval/README.md). The manifest begins empty by design. Add only real clips you can lawfully use, label their onset, category, provenance, and training-set overlap, then run inference and evaluation. Evaluation creates CSV tables and PNG plots; when there are no rows it prints an empty-state message and generates no metric data.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_DIR` | workspace `models/` | Project-trained module weights: gun, injury, number plate, and currency |
| `OBJECTS_MODEL_PATH` | workspace `yolov8n.pt` | General COCO object model |
| `MODEL_PATH` | workspace `models/fire_best.pt` | Fire model path |
| `MODEL_URL` | empty | Optional fire-model download URL when `MODEL_PATH` is absent |
| `MODEL_SHA256` | empty | Optional expected SHA-256 for the fire model |
| `FIRE_CLASS_NAMES` | auto-select fire/smoke | Optional fire class filter |
| `ALLOWED_ORIGINS` | localhost:5173 origins | Comma-separated browser origins allowed by CORS |
| `MAX_UPLOAD_MB` | `50` | Maximum media size |
| `MAX_DURATION_S` | `90` | Maximum video duration; still images are not duration-limited |
| `SAMPLE_FPS` | `3` | Video frame sampling rate, allowed 1?5 |
| `RAW_CONF_FLOOR` | `0.10` | Minimum model score retained for review/filter changes |
| `JOB_TTL_MINUTES` | `60` | Result and evidence retention |
| `DATA_DIR` | `firewatch/data` | Job output and Ultralytics settings |
| `IMGSZ` | `640` | YOLO inference image size |
| `AI_SECOND_OPINION_ENABLED` | `false` | Backend capability switch for the optional external VLM path |
| `GEMINI_API_KEY` | empty | Backend-only Google AI Studio key; never place in frontend variables |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini vision model for the optional second opinion. This is the current replacement for Gemini 2.5 Flash. |
| `AI_MAX_MOMENTS` | `2` | Maximum candidate moments reviewed by the VLM per job |
| `AI_MAX_IMAGES_PER_JOB` | `6` | Maximum cropped/downscaled images sent to the VLM per job |
| `AI_MAX_CALLS_PER_DAY` | `50` | Backend daily request cap, including schema-repair calls |
| `AI_TIMEOUT_S` | `30` | Request timeout per VLM call |
| `AI_INJURY_CROSSCHECK_ENABLED` | `false` | Explicitly enable the sensitive injury appearance cross-check |
| `KNOWLEDGE_DIR` | `firewatch/knowledge` | Neutral reference definitions supplied to the VLM prompt |
| `VITE_API_BASE` | `http://127.0.0.1:8010` | Frontend's direct API origin; use the deployed backend HTTPS origin in Vercel |

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Backend/device status and available model modules |
| `GET` | `/api/samples` | List sidecar-validated sample clips |
| `GET` | `/api/samples/{id}/media` | Stream a sample clip to the browser |
| `POST` | `/api/samples/{id}/analyze` | Analyze a sample using the normal analysis pipeline |
| `GET` | `/api/evaluation` | Return manifest counts, warnings, and computed evaluation rows |
| `POST` | `/api/analyze` | Upload one supported image or video and start an analysis job |
| `GET` | `/api/jobs/{id}` | Job status and progress |
| `GET` | `/api/jobs/{id}/result` | Media metadata, detections, summaries, configurations, and timings |
| `POST` | `/api/jobs/{id}/realert` | Recompute confidence, persistence, and zone filters from stored detections |
| `GET` | `/api/jobs/{id}/evidence/{filename}` | Annotated detection image |
| `GET` | `/api/jobs/{id}/ai-evidence/{filename}` | Cropped/downscaled images sent for the optional VLM second opinion |
| `GET` | `/api/jobs/{id}/liveness/{filename}` | Liveness diagnostic plot or map |
| `GET` | `/api/jobs/{id}/events.csv` | Candidate and filtered event rows |
| `GET` | `/api/jobs/{id}/report.html` | Printable visual report |
| `GET` | `/api/jobs/{id}/summary.txt` | Download the concise review summary |

## Deployment

The browser interface and model backend are separate deployables. Vercel hosts the React/Vite frontend. A Docker-capable Python host must run the FastAPI service and hold the model files. The current analysis API accepts uploads up to 50 MB; Vercel Function request bodies have a 4.5 MB default limit and the documented 20 MiB option is a public beta, so the browser sends media directly to the backend HTTPS origin.

1. Deploy `firewatch/frontend/` as the Vercel project root. Set the Vercel build environment variable `VITE_API_BASE` to the public HTTPS backend origin, then deploy the frontend. The API base is compiled into the static frontend.
2. Run the backend container on a host reachable from public browsers. Mount all six weights at `/app/models/` and set `MODEL_DIR=/app/models`, `OBJECTS_MODEL_PATH=/app/models/yolov8n.pt`, and `MODEL_PATH=/app/models/fire_best.pt`. Set `ALLOWED_ORIGINS` to the exact Vercel site origin.
3. Configure persistent `DATA_DIR` storage if evidence/report files must survive restarts. The job queue itself is in memory and intended for a small single-instance demonstration.
4. Check `/api/health` and confirm the expected modules report `available: true` before using the site.

A public Vercel page without a reachable backend can display the UI but cannot run these models. Vercel deployment also requires an authenticated Vercel account. Do not publish a frontend with a localhost API URL and expect other visitors to analyze media.

## Research reproducibility

The fire-alert evaluation harness is in [`eval/README.md`](eval/README.md). Its manifest starts empty by design. Add clips only when you have permission to use them; record labels, source, onset times, and whether the clips overlap model training material. Run the evaluation on the same fire weights and documented settings. Report actual measured results and dataset limitations; do not treat a demonstration clip or the model's training plots as an independent accuracy evaluation.
# SCENESCOPE.AI
