import { useCallback, useEffect, useRef, useState } from "react";
import { MODULE_CONFIG, moduleEvaluationLabel } from "./moduleConfig.js";
import { activeDetectionsAt, detectionPresentation, scoreBand } from "./reviewDeskUtils.js";
import LiveFlameEvidence from "./LiveFlameEvidence.jsx";
import { AIAssistControls, AIOpinionPanel } from "./AIReview.jsx";

const AREA_PRESETS = ["Shop counter", "Kitchen area", "Entrance", "Parking area", "Custom area"];

function localFileUrl(file, mediaKind) {
  return file && mediaKind === "video" ? URL.createObjectURL(file) : "";
}

function ReviewCanvas({ file, mediaKind, preview, result, summary, mode, sampleFps, onSeek }) {
  const videoRef = useRef(null);
  const imageRef = useRef(null);
  const canvasRef = useRef(null);
  const frameRef = useRef(null);
  const lastUiUpdateRef = useRef(-1);
  const [videoUrl, setVideoUrl] = useState("");
  const [ratio, setRatio] = useState(16 / 9);
  const [currentTime, setCurrentTime] = useState(0);
  const interval = 1 / Math.max(1, Number(sampleFps) || 3);
  const detections = summary?.detections || result?.detections || [];

  useEffect(() => {
    const nextUrl = localFileUrl(file, mediaKind);
    setVideoUrl(nextUrl);
    return () => { if (nextUrl) URL.revokeObjectURL(nextUrl); };
  }, [file, mediaKind]);

  const drawAt = useCallback((time) => {
    const canvas = canvasRef.current;
    const frame = frameRef.current;
    if (!canvas || !frame) return;
    const rect = frame.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = window.devicePixelRatio || 1;
    const width = Math.round(rect.width * dpr);
    const height = Math.round(rect.height * dpr);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const context = canvas.getContext("2d");
    if (!context) return;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, rect.width, rect.height);
    const active = activeDetectionsAt(time, detections, interval);
    for (const detection of active) {
      const presentation = detectionPresentation(detection, mode);
      if (!presentation) continue;
      const box = detection.bbox_xyxy_normalized;
      if (!Array.isArray(box) || box.length !== 4) continue;
      const x = Math.max(0, Math.min(rect.width, Number(box[0]) * rect.width));
      const y = Math.max(0, Math.min(rect.height, Number(box[1]) * rect.height));
      const right = Math.max(x, Math.min(rect.width, Number(box[2]) * rect.width));
      const bottom = Math.max(y, Math.min(rect.height, Number(box[3]) * rect.height));
      const dismissed = presentation.style === "filtered-dismissed" || presentation.style === "raw-below";
      context.strokeStyle = dismissed ? "#f4f4f1" : mode === "raw" ? "#f4a340" : "#63e0ac";
      context.lineWidth = dismissed ? 2 : 3;
      context.setLineDash(dismissed ? [7, 5] : []);
      context.strokeRect(x, y, right - x, bottom - y);
      context.setLineDash([]);
      context.font = "600 13px system-ui, sans-serif";
      const label = `${presentation.label} · ${scoreBand(detection.conf)}`;
      const labelWidth = Math.min(rect.width - 8, context.measureText(label).width + 12);
      const labelY = y >= 27 ? y - 24 : Math.min(rect.height - 22, y + 3);
      context.fillStyle = dismissed ? "rgba(30,34,34,.9)" : "rgba(12,47,40,.94)";
      context.fillRect(x, labelY, labelWidth, 21);
      context.fillStyle = "#fff";
      context.fillText(label, x + 6, labelY + 15, labelWidth - 10);
    }
  }, [detections, interval, mode]);

  useEffect(() => {
    const video = videoRef.current;
    const frame = frameRef.current;
    if (!video || !frame) return undefined;
    let active = true;
    let animationId = 0;
    let videoFrameId = null;
    const paint = (time = video.currentTime, forceUiUpdate = false) => {
      if (!active) return;
      const seconds = Number(time) || 0;
      drawAt(seconds);
      if (forceUiUpdate || lastUiUpdateRef.current < 0 || Math.abs(seconds - lastUiUpdateRef.current) >= 0.25) {
        lastUiUpdateRef.current = seconds;
        setCurrentTime(seconds);
      }
    };
    const tick = (_now, metadata) => {
      paint(metadata?.mediaTime ?? video.currentTime);
      if (active && !video.paused && !video.ended) schedule();
    };
    const schedule = () => {
      if (!active || video.paused || video.ended) return;
      if (typeof video.requestVideoFrameCallback === "function") {
        videoFrameId = video.requestVideoFrameCallback(tick);
      } else {
        animationId = window.requestAnimationFrame(() => tick(0, { mediaTime: video.currentTime }));
      }
    };
    const onPlay = () => schedule();
    const onPause = () => paint(video.currentTime, true);
    const onSeek = () => paint(video.currentTime, true);
    const onMetadata = () => {
      if (video.videoWidth && video.videoHeight) setRatio(video.videoWidth / video.videoHeight);
      paint(video.currentTime, true);
    };
    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => paint(video.currentTime, true)) : null;
    observer?.observe(frame);
    video.addEventListener("loadedmetadata", onMetadata);
    video.addEventListener("loadeddata", onSeek);
    video.addEventListener("play", onPlay);
    video.addEventListener("pause", onPause);
    video.addEventListener("seeked", onSeek);
    video.addEventListener("timeupdate", onSeek);
    document.addEventListener("fullscreenchange", onSeek);
    if (video.readyState >= 1) onMetadata();
    return () => {
      active = false;
      observer?.disconnect();
      video.removeEventListener("loadedmetadata", onMetadata);
      video.removeEventListener("loadeddata", onSeek);
      video.removeEventListener("play", onPlay);
      video.removeEventListener("pause", onPause);
      video.removeEventListener("seeked", onSeek);
      video.removeEventListener("timeupdate", onSeek);
      document.removeEventListener("fullscreenchange", onSeek);
      if (animationId) window.cancelAnimationFrame(animationId);
      if (videoFrameId !== null && typeof video.cancelVideoFrameCallback === "function") video.cancelVideoFrameCallback(videoFrameId);
    };
  }, [videoUrl, drawAt]);

  useEffect(() => {
    const image = imageRef.current;
    if (!image) return;
    const paint = () => {
      if (image.naturalWidth && image.naturalHeight) setRatio(image.naturalWidth / image.naturalHeight);
      drawAt(0);
    };
    if (image.complete) paint();
    image.addEventListener("load", paint);
    const observer = frameRef.current && typeof ResizeObserver !== "undefined"
      ? new ResizeObserver(paint) : null;
    if (frameRef.current) observer?.observe(frameRef.current);
    return () => { image.removeEventListener("load", paint); observer?.disconnect(); };
  }, [preview, drawAt]);

  const moments = summary?.moments || [];
  const seekToMoment = (moment) => {
    const video = videoRef.current;
    if (!video) return;
    video.pause();
    video.currentTime = Math.max(0, Number(moment.start_s) || 0);
    onSeek?.(Number(moment.start_s) || 0);
  };

  if (mediaKind === "video" && videoUrl) {
    return <section className="review-player panel" aria-label="Video review player">
      <div className="review-section-heading"><div><h2>Watch the review</h2><p>{summary?.sample_note || `Boxes refresh about ${Number(sampleFps || 3)} times per second (sampled).`}</p></div></div>
      <div className="player-stage" ref={frameRef} style={{ "--media-ratio": ratio }}>
        <div className="player-media-frame" style={{ width: `min(100%, ${Math.max(1, ratio * 70)}vh)`, aspectRatio: ratio, "--fullscreen-width": `${Math.max(1, ratio * 100)}vh` }}>
          <video ref={videoRef} src={videoUrl} controls playsInline preload="metadata" aria-label="Uploaded video review; playback stays on this device." />
          <canvas ref={canvasRef} className="detection-overlay" aria-label={`Detection overlay at ${currentTime.toFixed(1)} seconds. Use the moment cards for details.`} />
        </div>
      </div>
      <div className="overlay-controls" role="group" aria-label="Detection view">
        <span>Show:</span>
        <button type="button" className={mode === "raw" ? "selected" : ""} onClick={() => onSeek?.(currentTime, "raw")} aria-pressed={mode === "raw"}>What the raw detector saw</button>
        <button type="button" className={mode === "filtered" ? "selected" : ""} onClick={() => onSeek?.(currentTime, "filtered")} aria-pressed={mode === "filtered"}>After filtering</button>
        <span className="score-tooltip" title="Score bands describe model output. They are not calibrated probabilities.">Score wordsⓘ</span>
      </div>
      <div className="box-legend" aria-label="Box style legend"><span><i className="legend-solid" />Possible match</span><span><i className="legend-dashed" />Dismissed or below threshold</span></div>
      <div className="moment-timeline" aria-label="Review moments">
        <span>Moments</span>
        <div>{moments.length ? moments.map((moment) => <button
          key={moment.id} type="button" className={`moment-marker ${moment.state}`}
          style={{ left: `${Math.max(0, Math.min(100, (Number(moment.start_s) / Math.max(0.01, Number(result?.video?.duration_s) || 1)) * 100))}%` }}
          title={`${moment.start_label} ${moment.state === "alert" ? "needs a human check" : moment.reason_text}`}
          aria-label={`Seek to ${moment.start_label}. ${moment.plain_text}`}
          onClick={() => seekToMoment(moment)}
        />) : <small>No review moments were returned for these settings.</small>}</div>
      </div>
    </section>;
  }

  if (mediaKind === "image" && preview) {
    return <section className="review-player panel" aria-label="Image review">
      <div className="review-section-heading"><div><h2>Review this image</h2><p>Possible matches are drawn over the image. The original stays in your browser.</p></div></div>
      <div className="player-stage" ref={frameRef} style={{ "--media-ratio": ratio }}>
        <div className="player-media-frame" style={{ width: `min(100%, ${Math.max(1, ratio * 70)}vh)`, aspectRatio: ratio, "--fullscreen-width": `${Math.max(1, ratio * 100)}vh` }}>
          <img ref={imageRef} src={preview} alt="Uploaded image with review overlay" />
          <canvas ref={canvasRef} className="detection-overlay" aria-label="Detection overlay for the uploaded image." />
        </div>
      </div>
      <div className="overlay-controls" role="group" aria-label="Detection view">
        <span>Show:</span>
        <button type="button" className={mode === "raw" ? "selected" : ""} onClick={() => onSeek?.(0, "raw")} aria-pressed={mode === "raw"}>What the raw detector saw</button>
        <button type="button" className={mode === "filtered" ? "selected" : ""} onClick={() => onSeek?.(0, "filtered")} aria-pressed={mode === "filtered"}>After filtering</button>
        <span className="score-tooltip" title="Score bands describe model output. They are not calibrated probabilities.">Score wordsⓘ</span>
      </div>
      <div className="box-legend"><span><i className="legend-solid" />Possible match</span><span><i className="legend-dashed" />Dismissed or below threshold</span></div>
    </section>;
  }

  return null;
}

function VerdictBanner({ summary }) {
  if (!summary?.verdict) return null;
  const verdict = summary.verdict;
  const icons = { attention: "!", dismissed_only: "↘", nothing_found: "…" };
  return <section className={`verdict-banner verdict-${verdict.level}`} aria-live="polite">
    <span className="verdict-icon" aria-hidden="true">{icons[verdict.level] || "i"}</span>
    <div><strong>{verdict.headline}</strong><p>{verdict.advice}</p></div>
  </section>;
}

function EvaluationPanel({ evaluation, error }) {
  if (error) return <section className="panel evaluation-panel"><h2>Evaluation</h2><p>{error}</p></section>;
  if (!evaluation) return <section className="panel evaluation-panel"><h2>Evaluation</h2><p>Loading evaluation records...</p></section>;
  if (!evaluation.has_data) return <section className="panel evaluation-panel"><h2>Evaluation</h2><p>No evaluation clips are recorded yet. Add real, licensed clips and labels before calculating metrics.</p><ol>{evaluation.steps.map((step) => <li key={step}>{step}</li>)}</ol></section>;

  const rows = evaluation.metrics || [];
  const configurations = [
    { label: "Baseline (0 s, no zones)", persistence: 0, zones: false },
    { label: "1 s persistence", persistence: 1, zones: false },
    { label: "1 s persistence + zones", persistence: 1, zones: true },
  ];
  const chartRows = configurations.map((configuration) => ({
    ...configuration,
    row: rows.find((row) => Number(row.conf) === 0.5
      && Number(row.persistence_s) === configuration.persistence
      && String(row.zones).toLowerCase() === String(configuration.zones)),
  }));
  const rates = chartRows.map(({ row }) => row?.false_alerts_per_10min)
    .filter((value) => value !== "" && value != null).map(Number).filter(Number.isFinite);
  const maxValue = Math.max(1, ...rates);
  const categoryCounts = Object.entries(evaluation.clip_counts.by_category || {}).sort(([a], [b]) => a.localeCompare(b));
  const trainingCounts = Object.entries(evaluation.clip_counts.by_training_set || {}).sort(([a], [b]) => a.localeCompare(b));
  const maxCategoryCount = Math.max(1, ...categoryCounts.map(([, count]) => Number(count) || 0));

  return <section className="panel evaluation-panel"><h2>Evaluation records</h2>
    {(evaluation.warnings || []).map((warning) => <p className="evaluation-warning" key={warning}>{warning}</p>)}
    <p>{evaluation.clip_counts.total} clip(s) in the manifest; no-fire footage: {evaluation.total_no_fire_minutes == null ? "duration not available from cache" : `${evaluation.total_no_fire_minutes} minutes`}</p>
    <h3>False alerts per 10 minutes</h3>
    <p>Lower values mean fewer candidate alerts on clips labelled without fire. Compare fire-clip recall and delay before interpreting this alone. These are evaluation outputs, not a live model score.</p>
    {chartRows.some(({ row }) => row) ? <div className="evaluation-bars" aria-label="False alert rate comparison at a 0.50 confidence threshold">
      {chartRows.map(({ label, row }) => {
        const value = row?.false_alerts_per_10min;
        const numeric = value === "" || value == null ? null : Number(value);
        const available = numeric != null && Number.isFinite(numeric);
        return <div key={label}><span>{label}</span><div><i style={{ width: `${available ? Math.max(0, numeric / maxValue * 100) : 0}%` }} /></div><b>{available ? numeric.toFixed(2) : "Not available"}</b></div>;
      })}
    </div> : <p>No computed metric rows are available yet.</p>}
    <h3>Clip counts by label</h3>
    <ul>{Object.entries(evaluation.clip_counts.by_label || {}).map(([label, count]) => <li key={label}>{label}: {count}</li>)}</ul>
    <h3>Clip counts by category</h3>
    {categoryCounts.length ? <div className="evaluation-bars count-bars">{categoryCounts.map(([category, count]) => <div key={category}><span>{category}</span><div><i style={{ width: `${Math.max(0, Number(count) || 0) / maxCategoryCount * 100}%` }} /></div><b>{count}</b></div>)}</div> : <p>No clip categories are recorded.</p>}
    <h3>Training-set provenance</h3>
    <p>These counts describe manifest entries. Unknown means independence from training data has not been checked.</p>
    <ul>{trainingCounts.length ? trainingCounts.map(([group, count]) => <li key={group}>{group}: {count}</li>) : <li>No provenance values are recorded.</li>}</ul>
    <details><summary>Computed metric rows</summary><div className="evaluation-table-wrap"><table><thead><tr>{Object.keys(rows[0] || {}).map((key) => <th key={key}>{key}</th>)}</tr></thead><tbody>{rows.slice(0, 100).map((row, index) => <tr key={index}>{Object.values(row).map((value, cell) => <td key={cell}>{value}</td>)}</tr>)}</tbody></table></div></details>
  </section>;
}

export default function ReviewDesk(props) {
  const {
    api, health, healthError, limits, file, mediaKind, preview, previewNote, previewAspectRatio = 16 / 9, duration,
    zones, setZones, zoneLabel, setZoneLabel, zonePointerDown, zonePointerMove, zonePointerUp,
    selectedModels, toggleThreatModule, lowLightWeaponAssist, setLowLightWeaponAssist, onChooseFile, submit, busy, jobStatus, error, result, jobId,
    reviewSummary, mode, setMode, onBeginNew, onSwitchAnalyst, evaluation, evaluationError,
    liveFlameCheck, setLiveFlameCheck,
    aiServerStatus, aiAssistEnabled, aiConsentOpen, aiOpinion, aiProgress,
    onToggleAIAssist, onAcceptAIConsent, onDeclineAIConsent,
  } = props;
  const [tab, setTab] = useState("review");
  const [samples, setSamples] = useState([]);
  const [samplesError, setSamplesError] = useState("");
  const selectedKey = selectedModels[0] || "fire";
  const module = selectedModels.length > 1
    ? { caveat: `Each selected model runs separately; its matches keep their model labels.${selectedModels.includes("injury") ? " Injury labels describe appearance only, not a medical assessment." : ""}` }
    : MODULE_CONFIG[selectedKey] || MODULE_CONFIG.objects;
  const allOptions = health?.available_models?.length ? health.available_models : Object.entries(MODULE_CONFIG).map(([key, value]) => ({ key, label: value.label, available: true }));
  const moduleOptions = allOptions.filter((option) => ["fire", "weapon", "injury"].includes(option.key));
  const canAnalyze = Boolean(api && health && file && selectedModels.length && !busy && !result && !(duration && duration > limits.max_duration_s));

  useEffect(() => {
    let live = true;
    if (!api) return () => { live = false; };
    fetch(`${api}/api/samples`).then((response) => response.ok ? response.json() : Promise.reject(new Error("Sample list is unavailable.")))
      .then((payload) => live && setSamples(payload.samples || []))
      .catch((reason) => live && setSamplesError(reason.message || "Sample list is unavailable."));
    return () => { live = false; };
  }, [api]);

  const onCopySummary = async () => {
    const text = reviewSummary?.share_text || "";
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const textarea = document.createElement("textarea");
      textarea.value = text;
      textarea.setAttribute("readonly", "");
      textarea.style.position = "fixed";
      textarea.style.opacity = "0";
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand("copy");
      textarea.remove();
    }
  };

  const onPlayerSeek = (time, nextMode) => {
    if (nextMode) setMode(nextMode);
  };

  return <main className="page-shell review-desk">
    <header className="topbar review-topbar"><a className="brand" href="#top"><span className="brand-mark">SS</span><span>SCENESCOPE <b>AI</b></span></a>
      <span className={`connection ${health ? "online" : "offline"}`}><i />{health ? `Analyzer ready · ${health.device}` : healthError ? "Analyzer unavailable" : "Connecting"}</span>
      <AIAssistControls serverStatus={aiServerStatus} runtimeStatus={aiProgress?.status || result?.ai_second_opinion?.status} enabled={aiAssistEnabled} locked={busy} consentOpen={aiConsentOpen} onToggle={onToggleAIAssist} onAccept={onAcceptAIConsent} onDecline={onDeclineAIConsent} />
      <button type="button" className="view-switch" onClick={onSwitchAnalyst}>Analyst view</button>
    </header>
    <section className="review-hero" id="top"><div><div className="eyebrow">IMAGE &amp; VIDEO THREAT REVIEW</div><h1>Review possible threats.<br /><em>Keep the evidence in view.</em></h1><p>Choose Fire, possible firearm-like objects, or both. The app marks model matches and explains which moments passed or were filtered.</p></div>
      <div className="review-privacy"><strong>{aiAssistEnabled ? "External AI assist is on" : "Private processing"}</strong><span>{aiAssistEnabled ? "Selected cropped frames are sent to Google AI Studio for an appearance note. Face blurring is best-effort. The original upload is removed after analysis; evidence follows the backend retention window." : "Playback uses the selected local file. The uploaded original is removed after analysis; saved evidence follows the backend retention window."}</span></div>
    </section>
    <div className="review-tabs" role="tablist" aria-label="Review Desk pages">
      <button type="button" role="tab" aria-selected={tab === "review"} onClick={() => setTab("review")}>Review</button>
      <button type="button" role="tab" aria-selected={tab === "evaluation"} onClick={() => setTab("evaluation")}>Evaluation</button>
    </div>
    {tab === "evaluation" ? <EvaluationPanel evaluation={evaluation} error={evaluationError} /> : <>
      {!result && <><VerdictBanner summary={reviewSummary} />{aiAssistEnabled && <AIOpinionPanel api={api} opinion={aiOpinion} progress={aiProgress} />}</>}
      <section className="review-workspace">
        <form className="panel review-upload" onSubmit={submit}>
          <div className="review-section-heading"><div><span className="eyebrow">STEP 1</span><h2>Choose a picture or clip</h2><p>JPG, PNG, WEBP, MP4, MOV, AVI, or WEBM · up to {limits.max_upload_mb} MB · video up to {limits.max_duration_s}s</p></div></div>
          <label className={`review-drop ${file ? "has-file" : ""}`} htmlFor="review-upload-file" onDragOver={(event) => event.preventDefault()} onDrop={(event) => { event.preventDefault(); onChooseFile(event.dataTransfer.files?.[0]); }}>
            <input id="review-upload-file" type="file" accept="image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/x-msvideo,video/webm,.jpg,.jpeg,.png,.webp,.mov,.avi" onChange={(event) => onChooseFile(event.target.files?.[0])} />
            <strong>{file ? file.name : "Drop a file here or choose from this device"}</strong><small>{file ? `${(file.size / 1048576).toFixed(1)} MB` : "The original upload is removed after processing."}</small>
          </label>
          <div className="review-field"><span>What should we look for? Choose one or more.</span>
            <div className="threat-choices" role="group" aria-label="Detection models">{moduleOptions.map((option) => <button type="button" key={option.key} className={selectedModels.includes(option.key) ? "selected" : ""} aria-pressed={selectedModels.includes(option.key)} disabled={busy || Boolean(result) || !option.available} onClick={() => toggleThreatModule(option.key)}>{option.key === "fire" ? "Fire" : option.key === "weapon" ? "Weapon" : "Injury"}{!option.available ? " · unavailable" : ""}</button>)}</div>
          </div>
          <div className="module-status"><b>{selectedModels.length > 1 ? `${selectedModels.length} separate model checks` : moduleEvaluationLabel(selectedKey, evaluation)}</b><p>{module.caveat}</p></div>
          {selectedModels.includes("fire") && <label className="review-field">Live-flame evidence (Fire only)
            <select value={liveFlameCheck} disabled={busy || Boolean(result)} onChange={(event) => setLiveFlameCheck(event.target.value)}>
              <option value="off">Off</option>
              <option value="measure_only">Measure only (default)</option>
              <option value="on" disabled={!health?.live_flame_check?.can_enable}>Use calibrated static-picture filter</option>
            </select>
            <small>{liveFlameCheck === "off" ? "Skip motion and light measurements." : liveFlameCheck === "on" ? "A calibrated static-picture match can be moved to the dismissed list; uncertain cases remain visible." : "Measure motion, flicker, and nearby-light changes without changing alert status."}</small>
            {mediaKind === "image" && file && <small>A single image can't show whether a flame is live.</small>}
            {liveFlameCheck === "on" && !health?.live_flame_check?.can_enable && <small>Calibration thresholds are unavailable. This mode cannot be enabled yet.</small>}
          </label>}
          {selectedModels.includes("weapon") && <><p className="review-warning">Weapon screening is experimental, uses a minimum score of 0.70, and can produce false matches. Review every marked frame yourself.</p><label className="experimental-toggle"><input type="checkbox" checked={lowLightWeaponAssist} disabled={busy || Boolean(result)} onChange={(event) => setLowLightWeaponAssist(event.target.checked)} /><span><b>Try low-light enhancement for Weapon</b><small>Experimental gamma and contrast preprocessing. Weapon only; false matches may increase and accuracy has not been validated.</small></span></label></>}
          {error && <p className="review-error" role="alert">{error}</p>}
          {healthError && <p className="review-error" role="alert">{healthError}</p>}
          <button className="primary-button" type="submit" disabled={!canAnalyze}>{busy ? `${jobStatus?.stage || "Analyzing media"} · ${Math.round((jobStatus?.progress || 0) * 100)}%` : result ? "Review complete" : "Analyze this media"}<span aria-hidden="true">→</span></button>
          {result && <button className="new-analysis-button" type="button" onClick={onBeginNew}>Start a new review</button>}
          {file && !result && preview && <div className="zone-editor simple-zone-editor" id="simple-zone-editor">
            <div className="review-section-heading"><div><h3>Areas to ignore <small>(optional)</small></h3><p>Draw over a place to exclude matches inside it.</p></div><button type="button" className="clear-zones" onClick={() => setZones([])}>Clear</button></div>
            <label className="review-field">Place name<input value={zoneLabel} maxLength={40} onChange={(event) => setZoneLabel(event.target.value)} placeholder="Name this area" /></label>
            <div className="zone-chips">{AREA_PRESETS.map((chip) => <button type="button" key={chip} onClick={() => setZoneLabel(chip)}>{chip}</button>)}</div>
            <div className="frame-canvas" style={{ aspectRatio: previewAspectRatio, width: `min(100%, ${Math.round(360 * previewAspectRatio)}px)` }} onPointerDown={zonePointerDown} onPointerMove={zonePointerMove} onPointerUp={zonePointerUp} onPointerCancel={zonePointerUp}>
              <img src={preview} alt="Drag over this preview to mark an ignore zone" draggable="false" />
              <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">{zones.map((zone, index) => <g key={index}><rect x={zone.x1} y={zone.y1} width={zone.x2 - zone.x1} height={zone.y2 - zone.y1} className="zone-rect" /><text x={zone.x1 + 0.01} y={zone.y1 + 0.04} className="zone-label-svg">{zone.label || "Marked area"}</text></g>)}</svg>
            </div>
            <button type="button" className="text-toggle" onClick={() => setZones([])}>Clear marked areas ({zones.length})</button>
          </div>}
        </form>
        <aside className="review-side-column">
          <section className="panel module-list"><h2>Threat models</h2>{moduleOptions.map((item) => <div key={item.key}><span className={item.key === "fire" ? "module-dot primary" : "module-dot"} /><div><strong>{MODULE_CONFIG[item.key]?.label || item.label}</strong><small>{moduleEvaluationLabel(item.key, evaluation)}</small></div></div>)}</section>
          <section className="panel samples-panel"><h2>Sample clips</h2>{samplesError ? <p>{samplesError}</p> : samples.length ? samples.map((sample) => <article key={sample.id}><strong>{sample.title}</strong><span>{sample.category} · {sample.source} · {sample.licence}</span><small>{sample.description}</small><button type="button" disabled={busy} onClick={() => props.onRunSample?.(sample)}>Run review</button></article>) : <p>No sample clips yet. Add clips to samples/ as described in the README.</p>}</section>
        </aside>
      </section>
      {file && result && <>
        <VerdictBanner summary={reviewSummary} />
        <AIOpinionPanel api={api} opinion={aiOpinion || result.ai_second_opinion} progress={aiProgress} />
        <ReviewCanvas file={file} mediaKind={mediaKind} preview={preview} result={result} summary={reviewSummary} mode={mode} sampleFps={reviewSummary?.sample_fps || result.sample_fps} onSeek={onPlayerSeek} />
        <section className="noise-funnel panel"><div className="review-section-heading"><div><h2>How filters changed the review</h2><p>Counts are candidate moments, not a count of real-world events.</p></div></div><div className="funnel-steps"><div><span>Raw matches</span><strong>{reviewSummary?.funnel?.raw_moments ?? 0}</strong></div><b aria-hidden="true">→</b><div><span>After persistence</span><strong>{reviewSummary?.funnel?.after_persistence ?? 0}</strong></div><b aria-hidden="true">→</b><div><span>After marked areas</span><strong>{reviewSummary?.funnel?.after_zones ?? 0}</strong></div>{liveFlameCheck === "on" && <><b aria-hidden="true">?</b><div><span>After live-flame check</span><strong>{reviewSummary?.funnel?.after_liveness ?? reviewSummary?.funnel?.after_zones ?? 0}</strong></div></>}</div><p>{reviewSummary?.funnel?.caveat}</p></section>
        <section className="panel moments-panel"><div className="review-section-heading"><div><h2>Threat review feed</h2><p>Each time-stamped card shows which model matched and why the moment passed or was filtered.</p></div><span className="moment-count">{reviewSummary?.moments?.length || 0} moments</span></div>
          {reviewSummary?.moments?.length ? <div className="moment-cards">{reviewSummary.moments.map((moment) => { const aiMoment = (aiOpinion || result.ai_second_opinion)?.moments?.find((item) => item.moment_id === moment.id); return <article className={`moment-card ${moment.state}`} key={moment.id}>
            {moment.evidence_url && <img src={moment.evidence_url.startsWith("data:") ? moment.evidence_url : `${api}${moment.evidence_url}`} alt={`Evidence frame at ${moment.start_label}`} loading="lazy" />}
            <div><span className={`state-chip ${moment.state}`}>{moment.state === "alert" ? "Review candidate" : "Dismissed by filter"}</span><span className="moment-model-label">{moment.model_label || (moment.model_key === "weapon" ? "Possible firearm-like object" : moment.model_key === "injury" ? "Injury appearance" : "Fire")}</span><h3>{moment.start_label}{moment.end_label !== moment.start_label ? `–${moment.end_label}` : ""} · {moment.location_phrase}</h3><p>{moment.plain_text}</p>{moment.state === "dismissed" && <small>{moment.reason_text}</small>}{moment.peak_score != null && <small className="simple-score" title="Score bands describe model output and are not calibrated probabilities.">{scoreBand(moment.peak_score)}</small>}{moment.size_growth?.text && <small className="simple-score">{moment.size_growth.text}</small>}{aiMoment?.cross_check && <small className="ai-inline-cross-check">AI second opinion: {aiMoment.cross_check}. This is a separate model output, not a verified label.</small>}{moment.liveness && <LiveFlameEvidence liveness={moment.liveness} mode={liveFlameCheck} api={api} />}</div>
          </article>; })}</div> : <p className="honest-empty">No review moments were returned for these settings. Check the clip framing and model limitations before drawing conclusions.</p>}
        </section>
        <section className="panel share-panel"><div><h2>Share this review</h2><p>Share the summary, then review the linked evidence in the app.</p></div><button type="button" onClick={onCopySummary} disabled={!reviewSummary?.share_text}>Copy summary</button><a href={`https://wa.me/?text=${encodeURIComponent(reviewSummary?.share_text || "")}`} target="_blank" rel="noreferrer" aria-disabled={!reviewSummary?.share_text}>Open in WhatsApp</a>{result.sync_complete ? <><a href="#report" onClick={(e) => { e.preventDefault(); const html = props.customResult?.report_html || result.report_html || ""; const blob = new Blob([html], { type: "text/html;charset=utf-8" }); const url = URL.createObjectURL(blob); window.open(url, "_blank", "noopener,noreferrer"); setTimeout(() => URL.revokeObjectURL(url), 60000); }}>Download HTML report</a><a href="#csv" onClick={(e) => { e.preventDefault(); const csv = props.customResult?.events_csv || result.events_csv || ""; const blob = new Blob([csv], { type: "text/csv;charset=utf-8" }); const url = URL.createObjectURL(blob); const a = document.createElement("a"); a.href = url; a.download = `scenescope-${jobId}.csv`; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000); }}>Download CSV</a><a href="#summary" onClick={(e) => { e.preventDefault(); const txt = props.customResult?.summary_txt || result.summary_txt || reviewSummary?.share_text || ""; const blob = new Blob([txt], { type: "text/plain;charset=utf-8" }); const url = URL.createObjectURL(blob); const a = document.createElement("a"); a.href = url; a.download = `scenescope-${jobId}-summary.txt`; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000); }}>Download summary</a></> : <><a href={`${api}/api/jobs/${jobId}/report.html`} target="_blank" rel="noreferrer">Download HTML report</a><a href={`${api}/api/jobs/${jobId}/events.csv`}>Download CSV</a><a href={`${api}/api/jobs/${jobId}/summary.txt`}>Download summary</a></>}</section>
      </>}
      {file && !result && preview && <div className="review-preview-before panel"><div><h2>Preview the selected media</h2><p>{previewNote}</p></div><img src={preview} alt="Preview from the selected local media" /></div>}
    </>}
    <footer className="review-footer"><span>SCENESCOPE AI · Review aid for recorded footage.</span><span>Uploaded originals are deleted after processing. Evidence frames can contain people and are retained under the backend job-retention setting.</span></footer>
  </main>;
}
