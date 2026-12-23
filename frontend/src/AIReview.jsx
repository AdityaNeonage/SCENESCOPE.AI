import React from "react";

export function AIAssistControls({
  serverStatus,
  runtimeStatus,
  enabled,
  locked,
  consentOpen,
  onToggle,
  onAccept,
  onDecline,
}) {
  if (!serverStatus?.enabled) return null;
  const status = ["quota", "unavailable"].includes(runtimeStatus)
    ? runtimeStatus
    : (serverStatus.ready ? "configured" : "unavailable");
  const model = serverStatus.model_id || "model not set";
  return <>
    <button
      type="button"
      className={"ai-assist-toggle " + (enabled ? "enabled" : "")}
      aria-pressed={enabled}
      disabled={!serverStatus.ready || locked}
      onClick={onToggle}
      title={locked ? "This setting applies to the next review." : serverStatus.ready ? "Use an external vision model for an optional appearance note." : "Configure an image-capable model and credentials in the backend environment."}
    >
      AI assist: {enabled ? "ON" : "OFF"} · {status} · {model}
    </button>
    {consentOpen && <section className="ai-consent" role="dialog" aria-label="AI assist privacy notice" aria-modal="false">
      <div><strong>AI assist privacy notice</strong>
        <p>Selected cropped frames are sent to the configured external AI provider for an appearance note.</p>
        {serverStatus.injury_crosscheck_enabled && <p className="ai-injury-notice">The optional injury appearance cross-check may involve sensitive images of people.</p>}
      </div>
      <div className="ai-consent-actions">
        <button type="button" onClick={onAccept}>I understand · turn on</button>
        <button type="button" onClick={onDecline}>Not now</button>
      </div>
    </section>}
  </>;
}

function Step({ done, active, children }) {
  return <li className={(done ? "done " : "") + (active ? "active" : "")}><span aria-hidden="true">{done ? "✓" : active ? "…" : "○"}</span>{children}</li>;
}

export function AIOpinionPanel({ api = "", opinion, progress, analyst = false }) {
  if (!opinion || ["off", "no_candidates"].includes(opinion.status)) return null;
  const items = opinion.moments || [];
  const readyItems = items.filter((item) => item.status === "ready");
  const completed = Number(progress?.completed ?? items.length);
  const total = Number(progress?.total ?? items.length);
  const running = opinion.status === "running" || progress?.status === "running";
  const failed = !running && ["quota", "unavailable", "invalid_output", "filtered"].includes(opinion.status);
  const statusLabel = running ? "Reviewing" : opinion.status === "complete" ? "Complete" : ({
    quota: "Quota reached",
    unavailable: "Unavailable",
    invalid_output: "Invalid response",
    filtered: "Filtered",
  }[opinion.status] || opinion.status.replaceAll("_", " "));
  const imageUrl = (path) => !path || path.startsWith("data:") ? path : api + path;

  return <section className={"panel ai-opinion-panel " + (analyst ? "analyst" : "simple")} aria-label="AI appearance note">
    <div className="ai-opinion-heading">
      <h2>AI appearance note</h2>
      <span className={"ai-status-chip " + (failed ? "unavailable" : opinion.status)}>{statusLabel}</span>
    </div>
    {running && <p className="ai-progress-copy" role="status">Reviewing {Math.max(1, total)} evidence moment{total === 1 ? "" : "s"}...</p>}
    {analyst && running && <ol className="ai-progress-steps" aria-label="Analysis progress">
      <Step done>Detector</Step><Step done={items.length > 0}>Evidence selected</Step>
      <Step active>AI review {Math.min(completed + 1, total || 1)} of {total || 1}</Step>
    </ol>}
    {opinion.headline && <p className="ai-opinion-headline">{opinion.headline}</p>}
    {failed && <p className="ai-opinion-error" role="status">{opinion.error || "The AI review did not complete. Check the status and try again."}</p>}
    {opinion.injury_notice && <p className="ai-injury-notice">{opinion.injury_notice}</p>}
    {readyItems.map((item) => <article className="ai-moment" key={item.moment_id + "-" + item.module}>
      <div className="ai-moment-title">
        {(analyst || item.module !== "fire") && <strong>{item.module === "fire" ? "Fire" : item.module === "weapon" ? "Possible firearm-like object" : item.module}</strong>}
        {analyst && item.chip && <span className={"ai-chip ai-chip-" + (item.chip.text === "Looks contained" ? "contained" : item.chip.text === "May be spreading, check now" ? "spreading" : "review")}><b aria-hidden="true">{item.chip.icon}</b>{item.chip.text}</span>}
        {item.cross_check && <span className="ai-cross-check">{item.cross_check}</span>}
      </div>
      {item.headline && <p className="ai-moment-headline">{item.headline}</p>}
      {item.fields?.scene_description && (analyst || item.module !== "fire") && <p>{item.fields.scene_description}</p>}
      {analyst && item.fields?.spread_cue && <p><b>Change across frames:</b> {item.fields.spread_cue.replaceAll("_", " ")}</p>}
      {analyst && item.size_growth?.text && <p className="ai-size-growth">{item.size_growth.text}</p>}
      {item.fields?.motion_note && <p><b>Boxed-object motion:</b> {item.fields.motion_note}</p>}
      {item.cross_check && item.fields?.object_category && <p>Detector and AI are separate visual checks; review the detector box and score alongside this note.</p>}
      {analyst && item.disagreement_note && <p className="ai-disagreement">{item.disagreement_note}</p>}
      {analyst && item.checked_frames?.length > 0 && <div className="ai-frames" aria-label="Frames checked by the AI">{item.checked_frames.map((frame, index) => <figure key={frame.url + "-" + index}>
        <img src={imageUrl(frame.url)} alt={"AI input crop " + (index + 1)} loading="lazy" />
        <figcaption>{Number(frame.time_s).toFixed(2)}s{frame.face_blur_applied ? " · face blur applied" : ""}</figcaption>
      </figure>)}</div>}
      {analyst && <small>{item.cache_status || item.status.replaceAll("_", " ")}{item.disclaimer ? " · " + item.disclaimer : ""}</small>}
      {analyst && <details className="ai-raw-fields"><summary>Validated AI fields and provenance</summary>
        <p>Model: {item.model_id || opinion.model_id || "unavailable"} · Latency: {Number(item.latency_ms || 0).toFixed(1)} ms</p>
        <p>Knowledge sources: {item.rag?.sources?.length ? item.rag.sources.join(", ") : "none"}</p>
        {item.fields && <pre>{JSON.stringify(item.fields, null, 2)}</pre>}
      </details>}
    </article>)}
    {analyst && opinion.face_blur_note && <small className="ai-face-note">{opinion.face_blur_note}</small>}
  </section>;
}
