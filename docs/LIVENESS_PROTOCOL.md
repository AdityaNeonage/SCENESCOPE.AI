# Live-flame evidence: paired recording protocol

## Objective

Collect comparable recordings to evaluate whether temporal motion and surrounding-scene brightness help distinguish a visible live flame from a picture of fire. The measurements are experimental review cues; they do not establish an event or cause.

## Camera and scene setup

1. Use the same camera, lens, spot, angle, and framing for every member of a pair. Prop the camera securely or use a tripod.
2. Lock exposure and white balance if the camera allows it. Record whether those settings were locked. If they cannot be locked, note that in `camera_notes` because automatic exposure can change the apparent scene brightness.
3. Include dim, normal, and bright ambient conditions across the collection. Record one of those values in `ambient` for each clip.
4. Keep the flame visible at roughly 30 to 50 cm from the camera and record a 15 to 20 second clip for each condition.
5. Use a consistent region of interest (ROI) around the flame when possible. Store normalized frame coordinates in `roi_json`; leave it blank if the ROI cannot be labeled consistently.

## Required paired conditions

For each scene and flame, capture related conditions with the same camera position and scene lighting:

1. `real_flame`: record the live flame.
2. `screen_replay`: replay that exact recorded clip on a phone or monitor in the same scene.
3. `static_picture`: display a still frame from that clip on a phone or monitor.
4. `printed_photo`: show a printed image of that same flame.
5. Add `lookalike_nonfire` clips such as reflections, vehicle lights, bright displays, cooking appliances, or other visually similar scenes that occur in the intended setting.

Assign the same `pair_id` to related conditions. Put the complete pair in either `calibration` or `test`, never both. Use more than one scene/pair; clips from one scene are not independent samples merely because they are separate files.

## Fire and equipment safety

Use only a small, controlled flame such as a candle, lighter, or gas stove, under continuous adult supervision. Keep it on a stable, non-flammable surface and away from paper, printed photographs, phones, curtains, and other combustible objects. Do not place a flame near a printed picture or phone. Capture each condition separately and remove the flame before setting up paper or screen images. Follow local fire-safety rules and stop if the setup cannot be controlled safely.

## Manifest recording

Add one row per clip in `eval/manifest.csv` and record:

- `clip_path`, detector `label`, and `fire_onset_s` where applicable;
- `scene_type`, `pair_id`, and `split`;
- `source`, `licence`, and whether training-set independence is verified;
- scene `category`, `ambient`, and `camera_notes`;
- `roi_json` if an ROI was defined, and any `zones_json` used by the detector evaluation.

Use `label=fire` and annotate onset for `real_flame` and `public_real_fire`. Use `label=no_fire` and leave onset blank for static-picture, printed-photo, screen-replay, and lookalike clips. Do not label a clip independent of training material unless the model's training/validation provenance has been checked. Keep the full pair in one split to prevent related imagery from leaking across calibration and test.

## Known difficult cases

Screen replays can contain genuine motion and lighting changes, and may pass a motion-based check. Bright ambient scenes can make surrounding-light changes too weak to measure. Tandoor and oven openings can resemble a flame-shaped ROI. Video compression, camera shake, automatic exposure, small ROIs, short clips, and a single camera can change the measured cues. Record these conditions and report their results separately rather than hiding them.
