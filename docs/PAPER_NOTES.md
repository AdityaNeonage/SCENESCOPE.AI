# Paper notes: calibrated motion evidence for recorded flame review

## Project scope

SceneScope AI is a recorded-image and video review application. Its existing detector produces possible fire-like matches. The experiment described here tests whether short temporal measurements can help distinguish a live flame from a static picture shown to a fixed camera. The feature is a review aid, not a proof or an alarm. Other model modules are outside this experiment.

## Problem statement

A detector that sees flame-like pixels may also respond to a poster, printed photograph, or still image on a phone or monitor. A reviewer needs evidence about motion and scene response to decide which frames deserve attention. This project measures three candidate cues around a detector ROI: temporal flicker relative to matched background regions, non-rigid residual motion after frame alignment, and correlation between the flame-region brightness and nearby scene brightness. A motion-based check may still pass a replayed video, so replay performance is measured separately.

## Research question

On paired clips recorded with a fixed camera, how does adding calibrated flame-motion evidence after temporal persistence and ignore-zone filtering change false-alert rate on static pictures and printed photos, recall on live-flame clips, and detection delay? How often do screen replays pass the motion check?

## Hypothesis

Static pictures and printed photographs will more often show low ROI flicker, low aligned non-rigid residual, and weak synchronized scene-light response than live-flame clips. Requiring all three measurements to fall inside a calibration-derived static-picture range may reduce false alerts on those image conditions while retaining at least 95% of calibration-split `real_flame` clips. This is a hypothesis to test, not a reported result. Screen replays are expected to be difficult because their pixels can move and their displayed brightness can vary.

## Method

1. Record paired conditions using the protocol in [`LIVENESS_PROTOCOL.md`](LIVENESS_PROTOCOL.md): a live flame, replay of that exact clip on a phone or monitor, a still frame on the device, a printed picture, and relevant lookalike scenes. Keep each related set under one `pair_id` and in one split.
2. Use the existing fire detector to find candidate episodes. Use the strongest detector episode ROI unless an annotated normalized `roi_json` is supplied. The probe reads native-rate frames from a bounded window while the uploaded clip is still available to the analysis job, downsizes to a maximum width of 640 pixels, and caps work at 150 frames and six seconds.
3. Measure flicker as the high-pass temporal luminance variation in the ROI relative to matched low-motion background patches (or the outside-ROI fallback). Align adjacent frames and compare the ROI residual energy with background residual energy. Measure ROI-to-ring luminance correlations after high-pass filtering and subtracting the global mean series to reduce common exposure drift. Record testability, saturation, exposure variation, ROI size, and diagnostic images. Shape variation is an additional appearance descriptor; it does not independently change alerts.
4. Fit demotion thresholds using `split=calibration` clips only. Search observed calibration feature values to maximize rejection of `static_picture` and `printed_photo` clips subject to retaining at least 95% of calibration `real_flame` clips. If the required classes or usable measurements are missing, or no useful threshold meets that constraint, produce no demotion thresholds and keep the application in measurement-only mode. The calibration file records class counts, date, quality gates, warnings, and the manifest hash.
5. Evaluate on `split=test` clips only. Compare detector-only baseline, persistence, persistence plus zones, and persistence plus zones plus the calibrated live-flame check. Keep every related pair within one split. Config 4 demotes only a matching alert episode with a clear calibrated static-picture result; inconclusive and unmeasured episodes remain visible.

## Outcomes to report

Report false-alert rate on static-picture and printed-photo clips, recall retention on `real_flame` and `public_real_fire`, paired change in detection delay, screen-replay pass rate, and breakdowns by ambient-light bucket and testable versus inconclusive result. Use Wilson intervals for proportions and the documented clip-level bootstrap for rates. Include denominators, clip counts, calibration class counts, model hash, manifest hash, settings, and provenance warnings. A result with unresolved training overlap must not be presented as an independent test result.

## Results

No results are filled in here. The current manifest is an empty template, and no independent measurements or thresholds have been produced. Populate tables only from `eval/evaluate.py` outputs after collecting, labeling, and splitting permitted real clips.

| Configuration | Static/photo false-alert rate | Live-flame recall | Delay change | Screen-replay pass rate |
| --- | --- | --- | --- | --- |
| Detector-only baseline |  |  |  |  |
| Persistence |  |  |  |  |
| Persistence + zones |  |  |  |  |
| Persistence + zones + live-flame check |  |  |  |  |

## Limitations

- Screen replays can contain motion and brightness changes and may pass the check; this remains a known weakness.
- Bright ambient scenes may provide too little measurable surrounding-light variation. Such results should be inconclusive.
- Tandoor and oven openings, lamps, reflections, vehicle lights, and other lookalikes can confound the fire detector and ROI measurements.
- Video compression, camera shake, automatic exposure/white balance, frame-rate variation, and rolling-screen bands can distort motion and flicker cues.
- Small ROIs or short windows may not contain enough information; the conservative behavior is to leave the alert visible.
- A small convenience sample, one camera, one recording location, or related clips across data splits cannot support broad generalization.
- The existing fire model's training-data provenance is not fully known. Unverified overlap prevents independent-test claims.
- These measurements cannot establish cause, intent, or the physical nature of an object. The output remains a review aid and must not be presented as an alarm or guarantee.
