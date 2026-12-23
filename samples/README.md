# Optional sample clips

Place only clips that your team is allowed to use in this folder. Each sample needs an MP4 video and a JSON sidecar with the same filename stem:

```text
samples/
  market-evening.mp4
  market-evening.json
```

The API lists a clip only when both files exist and the sidecar is valid. The sample panel submits the clip to the same model pipeline as a normal upload. It does not create a canned result. The source sample remains in this folder; only the working copy is deleted after analysis. Keep clips under the configured upload limit and 90-second duration limit.

Example sidecar:

```json
{
  "title": "Market evening clip",
  "description": "Short description of the recording and its context.",
  "category": "market",
  "module": "fire",
  "source": "Recorded by the project team",
  "licence": "Permission from the recorder",
  "in_training_set": "unknown",
  "suggested_zones": [
    {
      "label": "Shop display",
      "x1": 0.05,
      "y1": 0.1,
      "x2": 0.25,
      "y2": 0.4
    }
  ]
}
```

Allowed module values are `fire`, `objects`, `weapon`, `injury`, `number_plate`, and `currency`. Zone coordinates are normalized to the frame (0 to 1); they must be ordered rectangles. Leave `suggested_zones` empty when no zone is appropriate. Use `in_training_set: "no"` only when independence from training and validation data has been verified. Otherwise use `unknown`.

Do not commit private footage, identifiable people, or clips without permission. This repository intentionally includes no sample video.
