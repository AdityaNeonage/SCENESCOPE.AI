export function activeDetectionsAt(timeSeconds, detections, intervalSeconds) {
  const time = Number(timeSeconds);
  const interval = Number(intervalSeconds);
  if (!Number.isFinite(time) || !Number.isFinite(interval) || interval <= 0) return [];
  return (detections || []).filter((detection) => {
    const sampleTime = Number(detection.t);
    return Number.isFinite(sampleTime) && time >= sampleTime && time < sampleTime + interval;
  });
}

export function scoreBand(score) {
  const value = Number(score);
  if (!Number.isFinite(value)) return "unrated";
  if (value < 0.4) return "low model score";
  if (value < 0.7) return "medium model score";
  return "high model score";
}

export function detectionPresentation(detection, mode) {
  if (mode === "raw") {
    return detection.status_raw === "below_threshold"
      ? { style: "raw-below", label: "below threshold" }
      : { style: "raw-match", label: `${detection.class_name}: possible match` };
  }
  switch (detection.status_filtered) {
    case "alert":
      return { style: "filtered-alert", label: `${detection.class_name}: needs a human check` };
    case "suppressed_zone":
      return { style: "filtered-dismissed", label: `ignored: ${detection.zone_label || "marked area"}` };
    case "suppressed_brief":
      return { style: "filtered-dismissed", label: "too brief" };
    case "suppressed_liveness":
      return { style: "filtered-dismissed", label: "looks like a static picture" };
    default:
      return null;
  }
}
