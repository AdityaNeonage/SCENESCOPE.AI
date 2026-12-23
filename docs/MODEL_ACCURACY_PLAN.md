# Detector accuracy work plan

## What is available now

The workspace contains the trained Fire and Gun YOLO weights and the app has an experimental low-light preprocessing toggle for the Weapon model only. The current capture folder contains only a handful of still images. A complete labeled train/validation/test dataset and the dataset YAML referenced by the previous training arguments are not present in the workspace. The evaluation manifest is also empty.

No retraining was performed. Fine-tuning on a handful of images without a clean validation and held-out test split would be likely to overfit and could make performance worse while creating no reliable accuracy estimate.

## Data required before fine-tuning

1. Collect permitted images or short clips with consistent firearm-like boxes, plus difficult negatives such as tools, toys/replicas, furniture, shadows, reflections, and visually similar background objects.
2. Include a planned low-light subset with varied exposure, noise, motion blur, distance, and occlusion. Label the same firearm criteria in bright and low-light data.
3. Split by original video, recording session, or scene source before extracting frames. Near-duplicate frames from one clip must never cross train, validation, and test splits.
4. Check every box label, class map, license, and the dataset YAML. Keep the independent test split sealed until model and thresholds are selected.
5. Compare the existing model and any fine-tuned candidate on identical held-out clips. Report precision, recall, mAP at IoU 0.50 and 0.50:0.95, false-positive rate, and results by lighting condition with confidence intervals.
6. Calibrate the application threshold on validation data only. Report the held-out test once and retain the weights hash, Ultralytics/PyTorch versions, training config, and split manifest.

## Low-light experiment

The current `Try low-light enhancement for Weapon` option applies gamma brightening and CLAHE to Weapon input frames only. It changes the detector input and may improve visibility while also amplifying noise and false matches. The Fire path receives the original frames. Treat this as an experimental preprocessing comparison: evaluate each input both with enhancement off and on on the same labeled test set, then report per-lighting precision/recall and false positives. Do not describe it as an accuracy improvement until measurements support that claim.

The Gemini second opinion is a separate external image description. It does not train, filter, or replace either detector and cannot be counted as detector accuracy improvement.
