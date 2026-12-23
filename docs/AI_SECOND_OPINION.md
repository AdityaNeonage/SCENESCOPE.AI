# Optional AI second opinion

SceneScope keeps the trained Fire and Weapon detector outputs as its primary result. The optional Google AI Studio vision-language model reads a small number of detector evidence crops and adds a separate appearance description. It does not change boxes, scores, thresholds, persistence, ignore areas, review states, reports, or CSV exports.

## Model and service configuration

The app uses `gemini-3.5-flash-lite` through Google's OpenAI-compatible chat-completions endpoint. Gemini 2.5 Flash was retired on December 1, 2026; Google routes its old model ID to the replacement, so the app now selects the replacement directly. The endpoint accepts the same base64 `image_url` message format used by the app. See Google's [OpenAI compatibility guide](https://ai.google.dev/gemini-api/docs/openai) and [model deprecation schedule](https://ai.google.dev/gemini-api/docs/deprecations).

Keep `GEMINI_API_KEY` in the backend process environment only. Do not commit it, put it in Vite variables, or send it to the browser. The UI exposes the switch only when `AI_SECOND_OPINION_ENABLED=true` and the backend has both the key and model configured. The feature is per-review opt-in: the browser asks for consent, remembers that choice locally, and sends `ai_assist=true` only for that review.

PowerShell setup (enter a rotated key at the secure prompt; run the backend from this same window):

```powershell
$env:AI_SECOND_OPINION_ENABLED = "true"
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
$geminiKeySecure = Read-Host "Enter rotated Google AI Studio key" -AsSecureString
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $geminiKeySecure).Password
Remove-Variable geminiKeySecure
& ".\.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8010 --no-access-log
```

Environment variables are process-local and must be supplied again when the backend is restarted. Do not use `setx` for a key. If Google rejects the request, the AI card reports a sanitized credential, model-access, or quota message; the detector result remains available.

## What is sent and retained

After the user turns AI assist on, the backend selects up to two Fire/Weapon candidate moments and prepares up to three small JPEGs per moment (six images maximum per job). For a detector moment it crops around the matched box with some surrounding context. For a Fire no-match review it uses up to three downscaled whole-frame samples. It removes image metadata and tries to blur faces with OpenCV before making the external request. Face blur is best-effort and can miss faces. Do not upload footage you are not permitted to share with Google AI Studio.

Input crops and results are stored with the job under `DATA_DIR` and removed by the job-retention cleaner. Successful structured outputs are cached under `DATA_DIR/ai_cache` for the configured job TTL. A persisted daily counter enforces `AI_MAX_CALLS_PER_DAY`; an invalid response may use one additional repair call. No AI call is made by backend tests.

## Reading the card

- “Looks contained” and “May be spreading, check now” are deterministic summaries of the model's structured visual fields. They are not assessments of safety or cause.
- Weapon “agrees” or “disagrees” compares two model outputs; neither output is ground truth. The reviewer should inspect the detector crop and original context.
- A generated description is filtered if it contains prohibited claims or fails the schema. Invalid, filtered, quota, unavailable, and no-candidate states remain visible as such.
- Fire size-growth text is computed from detector box areas across sampled frames. It describes apparent box-size change; camera movement, zoom, framing, and detector jitter can change it.
- Injury appearance cross-check is disabled by default because it involves sensitive imagery. It should remain off unless enabled deliberately for a study with consent and appropriate handling.

The optional VLM does not retrain or improve the YOLO weights. The repository has existing trained weight files but no complete, verified Fire/Weapon training and independent test set; prior training arguments reference dataset YAML files that are absent from the workspace. Training on the handful of capture examples would risk overfitting, so the weights were not modified. See [`MODEL_ACCURACY_PLAN.md`](MODEL_ACCURACY_PLAN.md) for the dataset needed to run a defensible update. The dedicated evaluation CSV is empty initially; only measured results generated from real labels should be reported.

## Evaluation

Keep one row per human-reviewed field in `eval/ai_context_labels.csv`. Assign each job and its related clips wholly to either calibration or test; only rows marked `reviewed=yes,split=test` count. The evaluator reads retained `result.json` files and reports categorical accuracy among valid predictions, coverage, unclear and invalid-output rates, confusion counts, and Wilson 95% intervals.

```powershell
cd .\firewatch\backend
& ".\.venv\Scripts\python.exe" ..\eval\ai_context_eval.py --labels ..\eval\ai_context_labels.csv --results ..\data\jobs --out ..\eval\ai_context_output
```

This measures contextual label agreement on that sample. It does not measure real-world threat detection, detector recall, or causal reasoning.

The weapon module is opt-in and marked experimental. It uses a minimum score threshold of 0.70 and hides weapon-model boxes covering more than 8% of an image. This conservative geometry rule removes broad background matches seen in saved false-positive examples; it can also hide a close-up firearm. Neither the threshold nor the box-size rule proves a correct detection, and the original `gun_best.pt` model has not been retrained.
