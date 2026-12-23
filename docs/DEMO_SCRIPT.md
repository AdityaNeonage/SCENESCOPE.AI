# SceneScope AI Review Desk: short demo

This walkthrough takes about three minutes after the backend and frontend are running. Use a short image or clip you are permitted to show. The repository does not bundle a sample clip, so do not claim a result that is not displayed by the app.

## 1. Explain the task

Say: “SceneScope is a recorded-media review aid. It runs one selected detector, marks possible visual matches, and shows which review filters kept or dismissed them. A person checks the evidence.”

Point out that the current research focus is the fire module and the effect of persistence and ignore zones on candidate alerts. Weapon, injury, plate, currency, and general-object modules are demonstrations with their own limitations.

## 2. Upload and analyze

Choose an image or a short video. Select one module that the backend reports as available. For a fire-focused demo, use a clip with a clear context and permission to use it. If harmless flame-like imagery is visible, draw a labelled ignore zone around that area; otherwise leave zones empty. Start the analysis and wait for the job to finish.

Explain that video boxes follow sampled frames, not every frame. For an uploaded video, playback uses the local browser file while the backend retains only its generated review artifacts for the configured job-retention period.

## 3. Read the result

Read the verdict exactly as shown. Open the playback overlay and switch between raw matches and matches after filtering. Select a moment marker and inspect its evidence card. Explain the funnel as counts of candidate moments at successive filter stages; these are not counts of confirmed real-world events.

If the result shows no candidate moments, explain that this only means the selected detector and threshold returned none in the sampled frames. It does not establish that the scene contains no relevant event.

## 4. Show the evaluation status

Open the Evaluation tab. If it reports that the manifest is empty or metric rows are unavailable, say plainly that independent evaluation has not yet been run and do not present accuracy figures. If real evaluation rows exist, show their clip counts, warnings, and the comparison between baseline, persistence, and persistence plus zones. Read the training-provenance warning before drawing any conclusion.

## 5. Close with the research question

Say: “The research question is whether temporal persistence and reviewer-drawn ignore zones change the fire detector's false-alert rate, fire-clip recall, and detection delay on documented clips.” Mention that any paper must report the actual clip sources, labels, licensing, training overlap, settings, and measured outcomes, including limitations.

## Export

Use the summary, CSV, or HTML report links to show that the app produces review artifacts. The HTML report and evidence are still model output for human review, not a safety, medical, or law-enforcement decision.
