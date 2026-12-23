# Recorded-clip evaluation

The evaluation harness uses only real clips that the team has permission to use. The manifest template is intentionally empty. Do not use model training previews as independent evaluation clips and do not invent detections or results.

## Manifest and split design

The CSV columns are:

| Field | Meaning |
| --- | --- |
| `clip_path` | Video path relative to `eval/manifest.csv`, or an absolute path |
| `label` | Existing detector label: `fire` or `no_fire`; fire clips need `fire_onset_s` |
| `fire_onset_s` | Annotated onset time in seconds for `fire` clips |
| `category` | Scene context such as shop, kitchen, or warehouse |
| `source`, `licence` | Clip provenance and permission details |
| `in_training_set` | `no` only if independence from training/validation material is verified; otherwise `unknown` |
| `zones_json` | Optional normalized ignore zones used by the existing alert engine |
| `scene_type` | `real_flame`, `static_picture`, `printed_photo`, `screen_replay`, `lookalike_nonfire`, or `public_real_fire` |
| `pair_id` | Shared ID for related recordings of the same scene/flame |
| `split` | `calibration` or `test`; every `pair_id` must stay in one split |
| `roi_json` | Optional normalized flame-region box, either `[x1,y1,x2,y2]` or an object with those keys |
| `ambient` | `dim`, `normal`, or `bright` |
| `camera_notes` | Camera position, exposure/white-balance settings, compression, and other capture notes |

Use `label=fire` and an onset for `real_flame` and `public_real_fire`. Use `label=no_fire` and leave onset blank for picture, replay, and lookalike clips. `roi_json` values between 0 and 1 are scaled to the source frame. If it is empty, the liveness probe uses the strongest detector episode box; if there is no usable episode, it records that no ROI was available.

Keep all clips with the same `pair_id` in either calibration or test. The scripts validate this and stop if a pair crosses the split. Calibration rows are used to fit thresholds; test rows are held out for evaluation. The calibration file includes a SHA-256 hash of the whole manifest, so changing the manifest requires recalibrating before the backend will enable alert filtering.

## Paired recording protocol

Follow [`docs/LIVENESS_PROTOCOL.md`](../docs/LIVENESS_PROTOCOL.md). For each controlled scene, record the live flame, a replay of that exact clip on a phone, a still frame on the phone, a printed photo, and relevant lookalike non-fire scenes with the same fixed camera. Lock exposure and white balance where possible. Keep all related captures together under one `pair_id` and one split.

## Commands (Windows PowerShell)

Run from `firewatch/backend` using the project's Python 3.11 virtual environment:

```powershell
& ".\.venv\Scripts\python.exe" ..\eval\run_inference.py --manifest ..\eval\manifest.csv --cache ..\eval\cache
& ".\.venv\Scripts\python.exe" ..\eval\liveness_probe.py --manifest ..\eval\manifest.csv --cache ..\eval\cache --out ..\eval\out
& ".\.venv\Scripts\python.exe" ..\eval\calibrate_liveness.py --manifest ..\eval\manifest.csv --features ..\eval\out\liveness_features.csv --out ..\eval\calibration.json
& ".\.venv\Scripts\python.exe" ..\eval\evaluate.py --manifest ..\eval\manifest.csv --cache ..\eval\cache --liveness-features ..\eval\out\liveness_features.csv --calibration ..\eval\calibration.json --out ..\eval\output
```

`run_inference.py` caches detector outputs. `liveness_probe.py` reads native-rate windows from the real clips and writes measured features and diagnostic PNGs. `calibrate_liveness.py` uses only `split=calibration` rows. It searches observed-data cutoffs to maximize static-picture and printed-photo rejection while retaining at least 95% of `real_flame` calibration clips. If required classes or testable measurements are missing, or the retention constraint allows no useful rejection, it writes `calibration_status=measure_only` and no demotion thresholds. It warns when any calibration class has fewer than 10 clips.

`evaluate.py` reads `split=test` rows only. Its detector-only sweep compares confidence, persistence, and zones. Config 4 applies the calibrated static-picture check after persistence and zones. It reports static-picture/printed-photo false-alert rate, real-flame and public-fire recall retention, paired detection-delay change, ambient and testability breakdowns, and screen-replay pass rate separately as a known weakness. Proportion intervals use Wilson intervals; false-alert rates retain the harness's clip-level bootstrap intervals. No test rows means header-only tables and no metric figures or numbers.

With the repository's empty manifest, all four commands print explicit empty or measure-only states. They do not create clips or infer a result from empty data.

## Optional AI context-label evaluation

The independent image-model notes are evaluated separately from the Fire detector. Label each reviewed AI field in `ai_context_labels.csv` with `job_id`, `module`, `moment_id`, `field`, `ground_truth`, `reviewed=yes`, and a `split` value. Keep related jobs or clips in one split; only `split=test` rows are scored. Supported fields and the prediction join format are documented in [`../docs/AI_SECOND_OPINION.md`](../docs/AI_SECOND_OPINION.md).

Run the evaluator after the corresponding job result JSON files are present:

```powershell
cd .\firewatch\backend
& ".\.venv\Scripts\python.exe" ..\eval\ai_context_eval.py --labels ..\eval\ai_context_labels.csv --results ..\data\jobs --out ..\eval\ai_context_output
```

It produces per-field categorical accuracy among valid predictions, coverage, unclear and invalid rates, a confusion table, and Wilson 95% intervals. The label file is header-only by default, so it produces empty metric tables until the team records human judgments. These measurements are not model safety or threat-detection guarantees.
