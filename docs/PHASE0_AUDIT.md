# Phase 0 — read-only project audit

Audit performed before creating the FireWatch files. The audit read existing project files and ran one CPU model inference on an existing image. It did not alter the original project files.

## Fire weights and model metadata

| Item | Finding |
| --- | --- |
| Fire weights | `models/fire_best.pt`, 6,245,859 bytes |
| Duplicate training output | `detect/train2/weights/best.pt`, same SHA-256 as `models/fire_best.pt` |
| Full SHA-256 | `314befdb2a36897df18b46449d3a3b81c05706715b19efbce2bd6fa007599d9c` |
| Task | `detect` |
| Class names, verbatim | `{0: "fire"}` |
| Training image size recorded | 640 (`detect/train2/args.yaml:9`) |
| Existing training-IoU setting | 0.7 (`detect/train2/args.yaml:41`); inference code does not explicitly pass an IoU value |
| Existing project loader | `trial5.py:521` loads `detect/train2/weights/best.pt`; the older backend defines its fire handle at `backend/app/services/detection.py:48` and loads model handles at line 82 |

The custom weights were loadable in Python 3.11 with Ultralytics 8.3.203. A CPU run on `detect/train2/val_batch0_pred.jpg` (1920×1920 input image, inference image size 640) took 431.39 ms on first invocation and 79.01, 120.07, and 102.29 ms on the next three invocations; the mean of those three warmed measurements was 100.46 ms. The warm runs returned six boxes at confidence floor 0.10. This is an inference timing and a single-image model output, **not an accuracy measurement**.

## Existing inference pipeline

- `trial5.py:368` and `trial5.py:386` open camera indexes with `cv2.VideoCapture`; this is a live-camera loop. Its fire model is loaded at line 521 and predicts at a default confidence of 0.5 through lines 572–576. No video-file upload/decoder path was found there.
- `trial5.py:941` creates a three-sample fire confirmation buffer; lines 1182–1183 require two positive samples. This is an existing temporal confirmation rule, not an evaluated false-alert result.
- Evidence capture is called for fire, weapon, currency, and injury at `trial5.py:1156–1159`; the capture helper begins at line 244. The fire buffer and zone values are written to CSV at line 1190. The dashboard zone drawing/count logic is around lines 905 and 1169–1184.
- The older API inference service accepts an image frame and runs all configured models at `backend/app/services/detection.py:100–117`; its fire handle confidence is 0.40 at line 48. That service is not a recorded-video upload processor.
- The older service can silently use simulated detections if the models are unavailable or inference errors occur (`backend/app/services/detection.py:70–75`, `120–124`, and `146–218`). FireWatch is isolated and does not copy or use that fallback.

## Existing app and startup

- FastAPI app: `backend/app/main.py:31–43`; the current API mounts its existing dashboard as static files.
- Backend startup: `backend/run_backend.py:105–125` launches Uvicorn. The project README describes the local backend plus static website and Cloudflare Tunnel at `README.md:3–15`.
- React entry/routes: `frontend/src/App.jsx:1–20`; existing routes include home, dashboard, detection, map, and analytics.
- Existing charts: Recharts is declared in `frontend/package.json` and used in `frontend/src/components/ChartsPanel.jsx:1–41`.
- Existing deployment notes host the current static site from `WEBSITE/` on Vercel and keep inference on the local computer (`README.md:5–15`). FireWatch has a separate Vercel-ready frontend and Python API configuration.

## Training data provenance

`detect/train2/args.yaml:4` references `data_fire.yaml`, but no `data_fire.yaml` or other dataset YAML is present in the repository. The training-data source and whether any proposed evaluation clip overlaps training or validation are therefore **UNKNOWN**. Existing `detect/train2/results.csv` is a training/validation log, not independent test evidence.

## Runtime check

Python 3.11.9 environment:

| Package | Version | Import |
| --- | --- | --- |
| PyTorch | 2.8.0+cu128 | passed |
| Ultralytics | 8.3.203 | passed |
| OpenCV | 4.11.0.86 | passed |
| FastAPI | 0.135.3 | passed |
| Pydantic | 2.11.7 | passed |
| pytest | 9.1.1 | passed |

Python 3.13 also has PyTorch, Ultralytics, and OpenCV installed, but FastAPI and pytest are absent there. The FireWatch backend should use Python 3.11 in this workspace.

No recorded video files were found in the repository. The project therefore cannot provide a real-model video result until a real clip is supplied. The empty evaluation manifest is intentional; it produces no fabricated metrics.
