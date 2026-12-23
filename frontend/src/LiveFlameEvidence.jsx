const VISUALS = [
  ["flicker_plot", "Flicker over time"],
  ["alignment_residual", "Motion residual"],
  ["light_coupling", "Nearby light response"],
];

function sentenceFor(liveness) {
  if (liveness?.verdict === "static_picture") {
    return "Looks like a static picture: the flame region did not move or flicker like a live flame and the surroundings did not react. This check can be wrong; please look.";
  }
  if (liveness?.verdict === "live_motion") return "Motion consistent with a live flame (not a confirmation).";
  if (liveness?.verdict === "live_motion_scene_reacts") return "Motion consistent with a live flame (not a confirmation); nearby light changed in sync.";
  if (liveness?.verdict === "not_calibrated") return "Measurements are shown only; alert filtering was not changed.";
  if (liveness?.verdict === "not_analysed") return "This episode was not measured; its alert remains visible for review.";
  return liveness?.reasons?.[0] || "Inconclusive. The alert remains visible for review.";
}

function formatValue(value) {
  return value == null || !Number.isFinite(Number(value)) ? "Not available" : Number(value).toFixed(4);
}

export default function LiveFlameEvidence({ liveness, mode = "measure_only", api = "", analyst = false }) {
  if (!liveness) return null;
  const features = liveness.features || {};
  const coupling = features.light_coupling || {};
  const shape = features.shape_variation || {};
  const urls = liveness.diagnostic_urls || {};
  return <section className={`live-flame-evidence ${analyst ? "analyst" : "simple"}`} aria-label="Live-flame evidence">
    <div className="live-flame-heading"><h4>Live-flame evidence</h4>{mode === "measure_only" && <span>Measurement only, not used for alerts</span>}</div>
    <p>{sentenceFor(liveness)}</p>
    <div className="live-flame-visuals">{VISUALS.map(([key, caption]) => <figure key={key}>
      {urls[key] ? <img src={urls[key].startsWith("data:") ? urls[key] : `${api}${urls[key]}`} alt={caption} loading="lazy" /> : <div className="live-flame-placeholder">Not available</div>}
      <figcaption>{caption}</figcaption>
    </figure>)}</div>
    {analyst && <>
      <dl className="live-flame-features">
        <div><dt>Frames used / effective FPS</dt><dd>{liveness.frames_used ?? 0} / {formatValue(liveness.effective_fps)}</dd></div>
        <div><dt>ROI area (pixels)</dt><dd>{liveness.roi_area_px ?? "Not available"}</dd></div>
        <div><dt>Flicker ratio</dt><dd>{formatValue(features.flicker_ratio)}</dd></div>
        <div><dt>Aligned motion residual ratio</dt><dd>{formatValue(features.nonrigid_residual_ratio)}</dd></div>
        <div><dt>Maximum light coupling</dt><dd>{formatValue(coupling.max_correlation)}</dd></div>
        <div><dt>Shape area variation</dt><dd>{formatValue(shape.area_coefficient_of_variation)}</dd></div>
        <div><dt>Saturation fraction</dt><dd>{formatValue(liveness.saturation_fraction)}</dd></div>
      </dl>
      {!!(liveness.warnings || []).length && <ul className="live-flame-warnings">{liveness.warnings.map((warning, index) => <li key={`${index}-${warning}`}>{warning}</li>)}</ul>}
    </>}
  </section>;
}
