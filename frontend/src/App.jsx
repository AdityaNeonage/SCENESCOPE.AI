import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import ReviewDesk from "./ReviewDesk.jsx";
import LiveFlameEvidence from "./LiveFlameEvidence.jsx";
import { AIAssistControls, AIOpinionPanel } from "./AIReview.jsx";

const API = (import.meta.env.VITE_API_BASE || (import.meta.env.DEV ? "http://127.0.0.1:8010" : (typeof window !== "undefined" ? window.location.origin : ""))).replace(/\/$/, "");
const DEFAULT_LIMITS = { max_upload_mb: 50, max_duration_s: 90 };

function downloadText(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function openHtml(content) {
  const blob = new Blob([content], { type: "text/html;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  window.open(url, "_blank", "noopener,noreferrer");
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
const DEFAULT_MODELS = ["fire"];
const ZONE_LABEL_CHIPS = ["Shop counter", "Kitchen area", "Entrance", "Parking area", "Custom area"];
const FALLBACK_MODULES = [
  { key: "objects", label: "Common objects", description: "Find people, vehicles, bags, and common objects.", available: true, recommended_confidence: 0.35 },
  { key: "fire", label: "Fire", description: "Review possible fire-like visual patterns.", available: true, recommended_confidence: 0.35 },
  { key: "weapon", label: "Possible firearm-like object (experimental)", description: "Experimental; may mistake furniture, smoke, or background patterns for a firearm.", available: true, experimental: true, recommended_confidence: 0.70 },
  { key: "injury", label: "Injury appearance", description: "Appearance-based labels only; seek qualified clinical advice for health concerns.", available: true, recommended_confidence: 0.35 },
  { key: "number_plate", label: "Number plate", description: "Locate plates; does not read the plate text.", available: true, recommended_confidence: 0.35 },
  { key: "currency", label: "Currency", description: "Locate currency-like objects; does not identify value or authenticity.", available: true, recommended_confidence: 0.35 },
];

function getInitialViewMode() {
  try { return window.localStorage.getItem("scenescope-view-mode") === "analyst" ? "analyst" : "simple"; }
  catch { return "simple"; }
}

function getInitialAIConsent() {
  try { return window.localStorage.getItem("scenescope-ai-consent-v1") === "accepted"; }
  catch { return false; }
}

function getInitialAIAssist() {
  try {
    return window.localStorage.getItem("scenescope-ai-consent-v1") === "accepted"
      && window.localStorage.getItem("scenescope-ai-assist-v1") === "on";
  } catch { return false; }
}

function VerdictBanner({ summary }) {
  if (!summary?.verdict) return null;
  const verdict = summary.verdict;
  const icons = { attention: "!", dismissed_only: "↓", nothing_found: "…" };
  return <section className={`verdict-banner verdict-${verdict.level}`} aria-live="polite">
    <span className="verdict-icon" aria-hidden="true">{icons[verdict.level] || "i"}</span>
    <div><strong>{verdict.headline}</strong><p>{verdict.advice}</p><small>{verdict.disclaimer}</small></div>
  </section>;
}

function errorMessage(response, fallback) {
  return response.json().then((body) => {
    const detail = body?.detail || body?.error;
    return typeof detail === "string" ? detail : fallback;
  }).catch(() => fallback);
}

async function waitForVideoFrame(video) {
  if (video.readyState >= 2) return;
  await new Promise((resolve, reject) => {
    const onReady = () => { window.clearTimeout(timeout); resolve(); };
    const timeout = window.setTimeout(() => {
      video.removeEventListener("loadeddata", onReady);
      reject(new Error("The browser did not decode a preview frame."));
    }, 5000);
    video.addEventListener("loadeddata", onReady, { once: true });
  });
}

async function seekVideo(video, time) {
  if (video.readyState >= 2 && Math.abs(video.currentTime - time) < 0.02) return;
  await new Promise((resolve, reject) => {
    const finish = (error) => {
      window.clearTimeout(timeout);
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onError);
      if (error) reject(error); else resolve();
    };
    const onSeeked = () => finish();
    const onError = () => finish(new Error("The browser could not decode a preview frame."));
    const timeout = window.setTimeout(() => finish(new Error("Could not seek to a preview frame.")), 4000);
    video.addEventListener("seeked", onSeeked, { once: true });
    video.addEventListener("error", onError, { once: true });
    try { video.currentTime = time; } catch (reason) { finish(reason); }
  });
}

async function extractPreviewFrame(video, duration) {
  await waitForVideoFrame(video);
  const candidates = [...new Set([0, 0.2, 0.5, 1, 1.5, 2, 3, duration * 0.1, duration * 0.25, duration * 0.5]
    .map((time) => Math.max(0, Math.min(time, duration - 0.04))))].sort((a, b) => a - b);
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const probe = document.createElement("canvas");
  probe.width = 32; probe.height = 18;
  const probeContext = probe.getContext("2d", { willReadFrequently: true });
  if (!context || !probeContext || !canvas.width || !canvas.height) throw new Error("The browser returned an empty video frame.");

  let best = null;
  for (const time of candidates) {
    try {
      await seekVideo(video, time);
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      probeContext.drawImage(video, 0, 0, probe.width, probe.height);
      const pixels = probeContext.getImageData(0, 0, probe.width, probe.height).data;
      let sum = 0; let squares = 0;
      for (let index = 0; index < pixels.length; index += 4) {
        const gray = (pixels[index] + pixels[index + 1] + pixels[index + 2]) / 3;
        sum += gray; squares += gray * gray;
      }
      const mean = sum / (pixels.length / 4);
      const spread = Math.sqrt(Math.max(0, squares / (pixels.length / 4) - mean * mean));
      const frame = { dataUrl: canvas.toDataURL("image/jpeg", 0.84), time, score: mean + spread * 0.35, mean, spread };
      if (!best || frame.score > best.score) best = frame;
      if (mean >= 12 && spread >= 7) return frame;
    } catch { /* Try another timestamp when a codec rejects an exact seek point. */ }
  }
  if (!best) throw new Error("No readable video frame was found.");
  return best;
}

function App() {
  const [viewMode, setViewMode] = useState(getInitialViewMode);
  const [reviewMode, setReviewMode] = useState("filtered");
  const [evaluation, setEvaluation] = useState(null);
  const [evaluationError, setEvaluationError] = useState("");
  const [liveFlameCheck, setLiveFlameCheck] = useState("measure_only");
  const [health, setHealth] = useState(null);
  const [aiConsentAccepted, setAiConsentAccepted] = useState(getInitialAIConsent);
  const [aiAssistEnabled, setAiAssistEnabled] = useState(getInitialAIAssist);
  const [aiConsentOpen, setAiConsentOpen] = useState(false);
  const [aiOpinion, setAiOpinion] = useState(null);
  const [limits, setLimits] = useState(DEFAULT_LIMITS);
  const [healthError, setHealthError] = useState("");
  const [file, setFile] = useState(null);
  const [mediaKind, setMediaKind] = useState("video");
  const [selectedModels, setSelectedModels] = useState(DEFAULT_MODELS);
  const [lowLightWeaponAssist, setLowLightWeaponAssist] = useState(false);
  const [preview, setPreview] = useState("");
  const [previewTime, setPreviewTime] = useState(null);
  const [previewAspectRatio, setPreviewAspectRatio] = useState(null);
  const [previewNote, setPreviewNote] = useState("");
  const [duration, setDuration] = useState(null);
  const [zones, setZones] = useState([]);
  const [zoneLabel, setZoneLabel] = useState("Custom area");
  const [dragStart, setDragStart] = useState(null);
  const [conf, setConf] = useState(0.35);
  const [persistence, setPersistence] = useState(1);
  const [gap, setGap] = useState(1);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [jobId, setJobId] = useState("");
  const [jobStatus, setJobStatus] = useState(null);
  const [result, setResult] = useState(null);
  const [custom, setCustom] = useState(null);
  const [selectedConfig, setSelectedConfig] = useState("persistence_plus_zones");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const lastRealert = useRef("");

  useEffect(() => {
    try { window.localStorage.setItem("scenescope-view-mode", viewMode); }
    catch { /* Storage can be unavailable in private browsing; the current session still works. */ }
  }, [viewMode]);

  useEffect(() => {
    try { window.localStorage.setItem("scenescope-ai-assist-v1", aiAssistEnabled ? "on" : "off"); }
    catch { /* AI assist remains available for this session when storage is blocked. */ }
  }, [aiAssistEnabled]);

  const toggleAIAssist = () => {
    if (aiAssistEnabled) {
      setAiAssistEnabled(false);
      return;
    }
    if (aiConsentAccepted) setAiAssistEnabled(true);
    else setAiConsentOpen(true);
  };

  const acceptAIConsent = () => {
    setAiConsentAccepted(true);
    setAiAssistEnabled(true);
    setAiConsentOpen(false);
    try { window.localStorage.setItem("scenescope-ai-consent-v1", "accepted"); }
    catch { /* Consent applies to this session when storage is blocked. */ }
  };

  useEffect(() => {
    let active = true;
    if (!API) return () => { active = false; };
    fetch(`${API}/api/evaluation`).then(async (response) => {
      if (!response.ok) throw new Error(await errorMessage(response, "Evaluation records are unavailable."));
      return response.json();
    }).then((payload) => { if (active) setEvaluation(payload); })
      .catch((reason) => active && setEvaluationError(reason.message || "Evaluation records are unavailable."));
    return () => { active = false; };
  }, []);

  useEffect(() => {
    let active = true;
    if (!API) {
      setHealthError("Public analysis backend is not configured. Set VITE_API_BASE to the backend HTTPS URL.");
      return () => { active = false; };
    }
    fetch(`${API}/api/health`).then(async (response) => {
      if (!response.ok) throw new Error(await errorMessage(response, "Backend health check failed."));
      return response.json();
    }).then((payload) => { if (active) {
      setHealth(payload); setLimits(payload.limits || DEFAULT_LIMITS);
      if (payload.available_models?.length) {
        const ready = payload.available_models.filter((item) => item.available && ["fire", "weapon", "injury"].includes(item.key)).map((item) => item.key);
        setSelectedModels((previous) => {
          const selected = previous.filter((key) => ready.includes(key));
          return selected.length ? selected : ready.includes("fire") ? ["fire"] : ready.slice(0, 1);
        });
      }
    } }).catch((reason) => active && setHealthError(
      reason.message === "Failed to fetch"
        ? `Cannot reach ${API}. Start the backend in a second PowerShell window, then refresh this page.`
        : (reason.message || "Backend is unreachable."),
    ));
    return () => { active = false; };
  }, []);

  const onChooseFile = useCallback((chosen) => {
    setError(""); setResult(null); setAiOpinion(null); setCustom(null); setJobId(""); setJobStatus(null); setZones([]); setZoneLabel("Custom area"); setDuration(null); setPreview(""); setPreviewTime(null); setPreviewAspectRatio(null); setPreviewNote(""); setFile(null);
    if (!chosen) return;
    if (chosen.size > limits.max_upload_mb * 1024 * 1024) { setError(`Choose media smaller than ${limits.max_upload_mb} MB.`); return; }
    const extension = chosen.name.split(".").pop()?.toLowerCase();
    if (["jpg", "jpeg", "png", "webp"].includes(extension)) {
      setFile(chosen); setMediaKind("image"); setDuration(0); setPersistence(0);
      const reader = new FileReader();
      reader.onload = () => {
        const source = String(reader.result || "");
        const image = new Image();
        image.onload = () => setPreviewAspectRatio(image.naturalWidth / image.naturalHeight);
        image.src = source;
        setPreview(source); setPreviewNote("Still image preview. Persistence filtering is disabled for a single image.");
      };
      reader.onerror = () => setPreviewNote("The browser could not preview this image; analysis may still validate it on the backend.");
      reader.readAsDataURL(chosen);
      return;
    }
    if (!["mp4", "mov", "avi", "webm"].includes(extension)) { setError("Choose JPG, PNG, WEBP, MP4, MOV, AVI, or WEBM media."); return; }
    setMediaKind("video"); setPersistence(1);
    const objectUrl = URL.createObjectURL(chosen);
    setFile(chosen);
    const video = document.createElement("video");
    video.muted = true; video.playsInline = true; video.preload = "auto"; video.src = objectUrl;
    video.onloadedmetadata = async () => {
      setDuration(video.duration);
      if (video.videoWidth && video.videoHeight) setPreviewAspectRatio(video.videoWidth / video.videoHeight);
      if (!Number.isFinite(video.duration)) setError("The browser could not read this video's duration.");
      else if (video.duration > limits.max_duration_s) setError(`Choose a clip no longer than ${limits.max_duration_s} seconds.`);
      try {
        const frame = await extractPreviewFrame(video, video.duration);
        setPreview(frame.dataUrl); setPreviewTime(frame.time);
        setPreviewNote(frame.mean < 12 || frame.spread < 7 ? "The sampled preview frames are very dark; check ignore-zone placement carefully." : "Preview selected from the clip to avoid a blank opening frame.");
      } catch (reason) {
        setPreviewNote(reason.message || "The browser could not decode a preview frame.");
      } finally {
        video.pause(); video.removeAttribute("src"); video.load(); URL.revokeObjectURL(objectUrl);
      }
    };
    video.onerror = () => { setPreviewNote("The browser cannot preview this clip. You can still try analysis; the backend will validate it."); URL.revokeObjectURL(objectUrl); };
  }, [limits.max_duration_s, limits.max_upload_mb]);

  const toggleThreatModule = (key) => {
    if (!["fire", "weapon", "injury"].includes(key)) return;
    const option = (health?.available_models || FALLBACK_MODULES).find((item) => item.key === key);
    if (health && !option?.available) return;
    setSelectedModels((current) => current.includes(key)
      ? (current.length > 1 ? current.filter((item) => item !== key) : current)
      : [...current, key]);
  };

  const beginNewAnalysis = () => {
    setResult(null); setAiOpinion(null); setCustom(null); setJobId(""); setJobStatus(null); setError("");
    setZones([]); setShowAdvanced(false);
  };

  const zonePointerDown = (event) => {
    if (!preview || busy || result) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const point = { x: Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)), y: Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height)) };
    setDragStart(point); setZones((previous) => [...previous, { x1: point.x, y1: point.y, x2: point.x, y2: point.y, label: zoneLabel, draft: true }]); event.currentTarget.setPointerCapture(event.pointerId);
  };
  const zonePointerMove = (event) => {
    if (!dragStart) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const end = { x: Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)), y: Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height)) };
    setZones((previous) => [...previous.slice(0, -1), { x1: Math.min(dragStart.x, end.x), y1: Math.min(dragStart.y, end.y), x2: Math.max(dragStart.x, end.x), y2: Math.max(dragStart.y, end.y), label: previous.at(-1)?.label || zoneLabel, draft: true }]);
  };
  const zonePointerUp = () => {
    if (!dragStart) return;
    setZones((previous) => previous.filter((zone) => !zone.draft || ((zone.x2 - zone.x1) > 0.015 && (zone.y2 - zone.y1) > 0.015)).map(({ draft, ...zone }) => zone));
    setDragStart(null);
  };

  const pollJob = async (id) => {
    while (true) {
      const response = await fetch(`${API}/api/jobs/${id}`);
      if (!response.ok) throw new Error(await errorMessage(response, "Could not read job status."));
      const status = await response.json(); setJobStatus(status);
      if (status.status === "error") throw new Error(status.error || "Video analysis failed.");
      if (status.ai_progress?.status === "running") {
        try {
          const partialResponse = await fetch(`${API}/api/jobs/${id}/result?partial=true`);
          if (partialResponse.ok) {
            const partial = await partialResponse.json();
            if (partial.ai_second_opinion) setAiOpinion(partial.ai_second_opinion);
          }
        } catch { /* Keep polling job status if an incremental AI update is temporarily unavailable. */ }
      }
      if (status.status === "done") break;
      await new Promise((resolve) => setTimeout(resolve, 800));
    }
    const response = await fetch(`${API}/api/jobs/${id}/result`);
    if (!response.ok) throw new Error(await errorMessage(response, "Could not load analysis results."));
    const payload = await response.json();
    applyCompletedResult(payload);
  };

  const applyCompletedResult = (payload) => {
    setResult(payload); setAiOpinion(payload.ai_second_opinion || null); setShowAdvanced(false);
    setConf(Number(payload.settings?.conf ?? conf));
    lastRealert.current = `${payload.settings.conf}|${payload.settings.persistence_s}|${payload.settings.gap_s}|${JSON.stringify(payload.settings.ignore_zones)}`;
    setCustom(payload.settings?.live_flame_check === "on"
      ? (payload.configurations.persistence_zones_live_flame || payload.configurations.persistence_plus_zones)
      : payload.configurations.persistence_plus_zones);
    setSelectedConfig("custom");
    if (payload.job_id) setJobId(payload.job_id);
    setJobStatus({ status: "done", progress: 1, stage: "Complete", ai_progress: { status: payload.ai_second_opinion?.status || "off", completed: (payload.ai_second_opinion?.moments || []).length, total: (payload.ai_second_opinion?.moments || []).length } });
  };

  const runSample = async (sample) => {
    if (!API || busy) return;
    setBusy(true); setError(""); setResult(null); setAiOpinion(aiAssistEnabled ? { status: "running", moments: [], headline: "" } : null); setCustom(null); setJobId(""); setJobStatus(null);
    try {
      const mediaResponse = await fetch(`${API}/api/samples/${encodeURIComponent(sample.id)}/media`);
      if (!mediaResponse.ok) throw new Error(await errorMessage(mediaResponse, "The sample clip could not be loaded for local playback."));
      const sampleBlob = await mediaResponse.blob();
      const sampleFile = new File([sampleBlob], `${sample.id}.mp4`, { type: "video/mp4" });
      setFile(sampleFile); setMediaKind("video"); setPreview(""); setPreviewNote(""); setPreviewTime(null);
      setPreviewAspectRatio(null); setDuration(null); setZones(sample.suggested_zones || []); setZoneLabel("Other");
      setSelectedModels([sample.module]);
      const form = new FormData();
      form.append("conf", String(conf)); form.append("persistence_s", String(persistence)); form.append("gap_s", String(gap));
      form.append("ignore_zones", JSON.stringify(sample.suggested_zones || []));
      form.append("live_flame_check", sample.module === "fire" ? liveFlameCheck : "off");
      form.append("low_light_weapon_assist", String(sample.module === "weapon" && lowLightWeaponAssist));
      form.append("ai_assist", String(aiAssistEnabled));
      const response = await fetch(`${API}/api/samples/${encodeURIComponent(sample.id)}/analyze`, { method: "POST", body: form });
      if (!response.ok) throw new Error(await errorMessage(response, "Sample analysis could not start."));
      const payload = await response.json();
      if (payload.sync_complete) { applyCompletedResult(payload); }
      else { setJobId(payload.job_id); setJobStatus({ status: "queued", progress: 0 }); await pollJob(payload.job_id); }
    } catch (reason) { setError(reason.message || "Sample analysis failed."); setAiOpinion(null); }
    finally { setBusy(false); }
  };

  const submit = async (event) => {
    event.preventDefault();
    if (!file || busy) return;
    if (!selectedModels.length) { setError("Select at least one analysis module."); return; }
    if (duration && duration > limits.max_duration_s) { setError(`Choose a clip no longer than ${limits.max_duration_s} seconds.`); return; }
    setBusy(true); setError(""); setResult(null); setAiOpinion(aiAssistEnabled ? { status: "running", moments: [], headline: "" } : null); setCustom(null);
    try {
      const form = new FormData(); form.append("file", file); form.append("conf", String(conf)); form.append("persistence_s", String(persistence)); form.append("gap_s", String(gap)); form.append("ignore_zones", JSON.stringify(zones.map(({ x1, y1, x2, y2, label }) => ({ x1, y1, x2, y2, label })))); form.append("models", JSON.stringify(selectedModels)); form.append("live_flame_check", selectedModels.includes("fire") ? liveFlameCheck : "off"); form.append("low_light_weapon_assist", String(selectedModels.includes("weapon") && lowLightWeaponAssist)); form.append("ai_assist", String(aiAssistEnabled));
      const response = await fetch(`${API}/api/analyze`, { method: "POST", body: form });
      if (!response.ok) throw new Error(await errorMessage(response, "Upload failed."));
      const payload = await response.json();
      if (payload.sync_complete) { applyCompletedResult(payload); }
      else { setJobId(payload.job_id); setJobStatus({ status: "queued", progress: 0 }); await pollJob(payload.job_id); }
    } catch (reason) { setError(reason.message || "Analysis failed."); setAiOpinion(null); }
    finally { setBusy(false); }
  };

  useEffect(() => {
    if (!result || !jobId) return undefined;
    const key = `${conf}|${persistence}|${gap}|${JSON.stringify(zones.map(({ x1, y1, x2, y2, label }) => ({ x1, y1, x2, y2, label })))}`;
    if (key === lastRealert.current) return undefined;
    const timer = setTimeout(async () => {
      const normalizedZones = zones.map(({ x1, y1, x2, y2, label }) => ({ x1, y1, x2, y2, label }));
      try {
        let response;
        if (result.sync_complete) {
          const { evidence_data_urls, events_csv, report_html, summary_txt, ...compactResult } = result;
          response = await fetch(`${API}/api/realert`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ result: compactResult, evidence_data_urls: evidence_data_urls || {}, conf, persistence_s: persistence, gap_s: gap, ignore_zones: normalizedZones }),
          });
        } else {
          const form = new FormData(); form.append("conf", String(conf)); form.append("persistence_s", String(persistence)); form.append("gap_s", String(gap)); form.append("ignore_zones", JSON.stringify(normalizedZones));
          response = await fetch(`${API}/api/jobs/${jobId}/realert`, { method: "POST", body: form });
        }
        if (!response.ok) throw new Error(await errorMessage(response, "Could not update alert filters."));
        setCustom(await response.json()); lastRealert.current = key; setSelectedConfig("custom");
      } catch (reason) { setError(reason.message || "Could not update alert filters."); }
    }, 280);
    return () => clearTimeout(timer);
  }, [conf, persistence, gap, zones, result, jobId]);

  const displayed = selectedConfig === "custom" ? custom : result?.configurations?.[selectedConfig];
  const chartThreshold = selectedConfig === "custom" ? conf : Number(result?.settings?.conf ?? conf);
  const moduleOptions = health?.available_models?.length ? health.available_models : FALLBACK_MODULES;
  const threatOptions = moduleOptions.filter((module) => ["fire", "weapon", "injury"].includes(module.key));
  const thresholdFor = (item) => Math.max(chartThreshold, Number(moduleOptions.find((module) => module.key === item.model_key)?.recommended_confidence ?? 0.35));
  const chartData = useMemo(() => result?.timeline || [], [result]);
  const evidenceFrames = useMemo(() => {
    const bestBySample = new Map();
    for (const detection of result?.review_detections || result?.raw_detections || []) {
      if (Number(detection.conf) < thresholdFor(detection)) continue;
      const previous = bestBySample.get(detection.sample_index);
      if (!previous || Number(detection.conf) > Number(previous.conf)) bestBySample.set(detection.sample_index, detection);
    }
    return [...bestBySample.values()]
      .sort((a, b) => Number(b.conf) - Number(a.conf))
      .slice(0, 6)
      .sort((a, b) => Number(a.t) - Number(b.t));
  }, [result, chartThreshold, health, selectedConfig]);
  const classCounts = useMemo(() => {
    const counts = new Map();
    for (const detection of result?.review_detections || result?.raw_detections || []) {
      if (Number(detection.conf) < thresholdFor(detection)) continue;
      const model = detection.model_label || "Model";
      const label = `${model} · ${detection.class_name}`;
      counts.set(label, (counts.get(label) || 0) + 1);
    }
    return [...counts].map(([label, count]) => ({ label, count })).sort((a, b) => b.count - a.count).slice(0, 10);
  }, [result, chartThreshold, health, selectedConfig]);
  const selectedModule = selectedModels.length > 1
    ? { label: "Multiple model review", description: "Each selected model runs separately; its candidate matches keep their model labels." }
    : moduleOptions.find((module) => module.key === selectedModels[0]);
  const visibleDetectionCount = (result?.review_detections || result?.raw_detections || []).filter((item) => Number(item.conf) >= thresholdFor(item)).length;
  const visibleFrameCount = new Set((result?.review_detections || result?.raw_detections || []).filter((item) => Number(item.conf) >= thresholdFor(item)).map((item) => item.sample_index)).size;
  const reviewSummary = custom?.review_summary || result?.review_summary || null;

  if (viewMode === "simple") return <ReviewDesk
    api={API} health={health} healthError={healthError} limits={limits} file={file} mediaKind={mediaKind}
    preview={preview} previewNote={previewNote} previewAspectRatio={previewAspectRatio || 16 / 9} duration={duration}
    zones={zones} setZones={setZones} zoneLabel={zoneLabel} setZoneLabel={setZoneLabel}
    zonePointerDown={zonePointerDown} zonePointerMove={zonePointerMove} zonePointerUp={zonePointerUp}
    selectedModels={selectedModels} toggleThreatModule={toggleThreatModule} lowLightWeaponAssist={lowLightWeaponAssist} setLowLightWeaponAssist={setLowLightWeaponAssist} onChooseFile={onChooseFile} submit={submit}
    busy={busy} jobStatus={jobStatus} error={error} result={result} jobId={jobId} reviewSummary={reviewSummary}
    mode={reviewMode} setMode={setReviewMode} onBeginNew={beginNewAnalysis}
    onSwitchAnalyst={() => setViewMode("analyst")} evaluation={evaluation} evaluationError={evaluationError}
    liveFlameCheck={liveFlameCheck} setLiveFlameCheck={setLiveFlameCheck}
    aiServerStatus={health?.ai_second_opinion} aiAssistEnabled={aiAssistEnabled} aiConsentOpen={aiConsentOpen}
    aiOpinion={aiOpinion} aiProgress={jobStatus?.ai_progress} customResult={custom} onToggleAIAssist={toggleAIAssist}
    onAcceptAIConsent={acceptAIConsent} onDeclineAIConsent={() => setAiConsentOpen(false)}
    onRunSample={runSample}
  />;

  return <main className="page-shell">
    <header className="topbar">
      <a className="brand" href="#top"><span className="brand-mark">SS</span><span>SCENESCOPE <b>AI</b></span></a>
      <div className={`connection ${health ? "online" : "offline"}`}><i />{health ? `Analysis ready · ${health.device}` : healthError ? "Analysis unavailable" : "Connecting to analyzer"}</div>
      <AIAssistControls serverStatus={health?.ai_second_opinion} runtimeStatus={jobStatus?.ai_progress?.status || result?.ai_second_opinion?.status} enabled={aiAssistEnabled} locked={busy} consentOpen={aiConsentOpen} onToggle={toggleAIAssist} onAccept={acceptAIConsent} onDecline={() => setAiConsentOpen(false)} />
      <button type="button" className="view-switch" onClick={() => setViewMode("simple")}>Review Desk</button>
    </header>

    <section className="hero" id="top">
      <div className="hero-copy"><div className="eyebrow">IMAGE &amp; VIDEO REVIEW</div><h1>Upload. Select.<br /><em>Review model matches.</em></h1><p>Choose Fire, Weapon, Injury, or any combination. SceneScope marks model matches and shows the frames a person should review.</p></div>
      <div className="hero-note"><span className="note-icon">3</span><div><b>Separate visual checks</b><span>Fire, Weapon, and Injury results keep their own labels</span></div></div>
    </section>

    <div className="safety-banner"><span>!</span><p><b>Review aid, not a decision.</b> A box means the model found a visual match. Check the image yourself; it may be wrong.</p></div>
    {aiAssistEnabled && <div className="ai-external-note">AI assist is on for this review. Cropped or downscaled evidence images may be sent to Google AI Studio; face blurring is best-effort.</div>}

    <section className="workspace-grid">
      <form className="panel upload-panel" onSubmit={submit}>
        <div className="section-heading"><span className="section-number">01</span><div><h2>Choose media</h2><p>JPG, PNG, WEBP, MP4, MOV, AVI, WEBM · up to {limits.max_upload_mb} MB · videos max {limits.max_duration_s}s</p></div></div>
        <label className={`drop-zone ${file ? "has-file" : ""}`} htmlFor="video-file" onDragOver={(event) => event.preventDefault()} onDrop={(event) => { event.preventDefault(); onChooseFile(event.dataTransfer.files?.[0]); }}>
          <input id="video-file" type="file" accept="image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/x-msvideo,video/webm,.jpg,.jpeg,.png,.webp,.mov,.avi" onChange={(event) => onChooseFile(event.target.files?.[0])} />
          <span className="upload-glyph">↑</span><strong>{file ? file.name : "Drop an image or clip here or browse"}</strong><small>{file ? `${(file.size / (1024 * 1024)).toFixed(1)} MB${mediaKind === "video" && duration ? ` · ${duration.toFixed(1)} sec` : mediaKind === "image" ? " · still image" : ""}` : "Your original media is removed after processing."}</small>
        </label>

        <div className="settings-heading"><h3>What should we look for?</h3><span>Choose one or more</span></div>
        <div className="threat-choices" role="group" aria-label="Detection models">{threatOptions.map((module) => <button type="button" key={module.key} className={selectedModels.includes(module.key) ? "selected" : ""} aria-pressed={selectedModels.includes(module.key)} disabled={busy || Boolean(result) || (Boolean(health) && !module.available)} onClick={() => toggleThreatModule(module.key)}>{module.key === "fire" ? "Fire" : module.key === "weapon" ? "Weapon" : "Injury"}{!module.available ? " · unavailable" : ""}</button>)}</div>
        <p className="task-description">{selectedModule?.description || "Choose Fire, Weapon, or Injury."}</p>
        {selectedModels.includes("weapon") && <div className="experimental-note"><b>Weapon screening is experimental</b><span>Its minimum review score is 0.70. False matches remain possible; no result confirms that a weapon is present.</span></div>}

        <button className="text-toggle advanced-toggle" type="button" disabled={Boolean(result)} onClick={() => setShowAdvanced((value) => !value)}>{showAdvanced ? "−" : "+"} Advanced options</button>
        {showAdvanced && <>
          <label className="slider-setting"><span>Minimum model score <b>{conf.toFixed(2)}</b></span><input type="range" min="0.1" max="0.9" step="0.05" value={conf} disabled={Boolean(result)} onChange={(event) => setConf(Number(event.target.value))} /><small>Fire and Injury use their model minimum; Weapon uses at least 0.70. A higher slider value applies to selected models.</small></label>
          {selectedModels.includes("weapon") && <label className="experimental-toggle"><input type="checkbox" checked={lowLightWeaponAssist} disabled={Boolean(result)} onChange={(event) => setLowLightWeaponAssist(event.target.checked)} /><span><b>Try low-light enhancement for Weapon</b><small>Experimental brightness and local-contrast preprocessing; Weapon only. It can add false matches and has not been accuracy-validated.</small></span></label>}
          <label className="slider-setting"><span>Persistence <b>{mediaKind === "image" ? "not used" : `${persistence.toFixed(1)}s`}</b></span><input type="range" min="0" max="10" step="0.5" value={persistence} disabled={mediaKind === "image" || Boolean(result)} onChange={(event) => setPersistence(Number(event.target.value))} /><small>For video, require a match to continue before it is listed as a candidate.</small></label>
          <label className="slider-setting advanced-setting"><span>Detection gap <b>{gap.toFixed(2)}s</b></span><input type="range" min="0" max="3" step="0.25" value={gap} disabled={Boolean(result)} onChange={(event) => setGap(Number(event.target.value))} /><small>Bridge brief gaps between sampled frames.</small></label>
          {selectedModels.includes("fire") && <label className="slider-setting advanced-setting"><span>Live-flame evidence (Fire only)</span><select value={liveFlameCheck} disabled={Boolean(result)} onChange={(event) => setLiveFlameCheck(event.target.value)}><option value="off">Off</option><option value="measure_only">Measure only (default)</option><option value="on" disabled={!health?.live_flame_check?.can_enable}>Use calibrated static-picture filter</option></select><small>Measurement only never changes alert status. Filtering needs thresholds calibrated from real clips.</small>{mediaKind === "image" && file && <small>A single image can't show whether a flame is live.</small>}</label>}
        </>}

        {preview && !showAdvanced && <div className="media-preview"><img src={preview} alt="Selected media preview" /><small>{previewNote}</small></div>}
        {preview && showAdvanced && <div className="zone-editor">
          <div className="settings-heading"><h3>Areas to ignore (optional)</h3><button className="clear-zones" type="button" onClick={() => setZones([])}>Clear</button></div>
          <p>Draw over places where matches should be excluded.</p>
          <label className="zone-label-field">Place name<input value={zoneLabel} maxLength={40} onChange={(event) => setZoneLabel(event.target.value)} placeholder="Name this area" /></label>
          <div className="zone-chips">{ZONE_LABEL_CHIPS.map((chip) => <button type="button" key={chip} onClick={() => setZoneLabel(chip)}>{chip}</button>)}</div>
          <div className="frame-canvas" style={{ aspectRatio: previewAspectRatio || "16 / 9", width: `min(100%, ${Math.round(360 * (previewAspectRatio || 16 / 9))}px)` }} onPointerDown={zonePointerDown} onPointerMove={zonePointerMove} onPointerUp={zonePointerUp} onPointerCancel={zonePointerUp}>
            <img src={preview} alt={`Video preview near ${Number(previewTime || 0).toFixed(2)} seconds for selecting ignore zones`} draggable="false" />
            <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">{zones.map((zone, index) => <g key={index}><rect x={zone.x1} y={zone.y1} width={zone.x2 - zone.x1} height={zone.y2 - zone.y1} className="zone-rect" /><text x={zone.x1 + 0.01} y={zone.y1 + 0.04} className="zone-label-svg">{zone.label || "Marked area"}</text></g>)}</svg>
          </div>
          <small>Preview at {Number(previewTime || 0).toFixed(2)}s. {previewNote} Ignore zones use normalized positions across the clip.</small>
          <small>{zones.length} zone{zones.length === 1 ? "" : "s"} selected</small>
        </div>}
        {previewNote && !preview && <div className="preview-warning">{previewNote}</div>}

        {healthError && <div className="inline-error">Backend unreachable: {healthError}</div>}
        {error && <div className="inline-error">{error}</div>}
        <button className="primary-button" type="submit" disabled={!API || !health || !file || busy || !selectedModels.length || Boolean(result) || Boolean(duration && duration > limits.max_duration_s)}>{busy ? "Analyzing…" : "Analyze selected threats"}<span>→</span></button>
        {jobStatus && busy && <div className="progress-wrap"><div className="progress-label"><span>{jobStatus.status === "queued" ? "Queued" : (jobStatus.stage || "Analyzing media")}</span><b>{Math.round((jobStatus.progress || 0) * 100)}%</b></div><div className="progress-track"><i style={{ width: `${Math.round((jobStatus.progress || 0) * 100)}%` }} /></div></div>}
      </form>

      <aside className="panel model-panel how-panel">
        <div className="section-heading"><span className="section-number">?</span><div><h2>How to use this</h2><p>Three steps</p></div></div>
        <ol className="how-list"><li><b>Upload</b><span>Choose one image or a short video.</span></li><li><b>Choose</b><span>Select Fire, Weapon, Injury, or a combination.</span></li><li><b>Review</b><span>Check each model-labeled moment and open its evidence.</span></li></ol>
        <div className="model-footnote">The box is a model suggestion. A high score does not prove the label is correct.</div>
      </aside>
    </section>

    {result && <section className="results-section">
      <div className="results-header"><div><div className="eyebrow">ANALYSIS COMPLETE</div><h2>{selectedModule?.label || "Visual review"}</h2><p>{result.media_type === "image" ? `Image · ${result.video.width}×${result.video.height}` : `Video · ${result.video.duration_s.toFixed(1)} seconds · ${result.inference_timing.sample_count} sampled frames`}</p></div><div className="downloads">{result.sync_complete ? <><a href="#csv" onClick={(e) => { e.preventDefault(); downloadText(custom?.events_csv || result.events_csv || "", `scenescope-${jobId}.csv`, "text/csv;charset=utf-8"); }}>Download CSV ↓</a><a href="#report" onClick={(e) => { e.preventDefault(); openHtml(custom?.report_html || result.report_html || ""); }}>Open report ↗</a></> : <><a href={`${API}/api/jobs/${jobId}/events.csv`}>Download CSV ↓</a><a href={`${API}/api/jobs/${jobId}/report.html`} target="_blank" rel="noreferrer">Open report ↗</a></>}</div></div>

      <div className="insight-stats"><div><span>POSSIBLE MATCHES</span><strong>{visibleDetectionCount}</strong></div><div><span>FRAMES WITH MATCHES</span><strong>{visibleFrameCount}</strong></div><div><span>FRAMES CHECKED</span><strong>{result.inference_timing.sample_count}</strong></div></div>

      <div className="result-summary-card"><div className="result-summary-mark">i</div><div><h3>What the model found</h3><p>{displayed?.summary || "No summary is available for this analysis."}</p></div><button className="new-analysis-button" type="button" onClick={beginNewAnalysis}>New analysis</button></div>

      <VerdictBanner summary={reviewSummary} />
      <AIOpinionPanel api={API} opinion={aiOpinion} progress={jobStatus?.ai_progress} analyst />

      {selectedModels.includes("fire") && reviewSummary?.moments?.some((moment) => moment.liveness) && <section className="panel analyst-liveness-panel"><h3>Live-flame evidence by Fire review moment</h3>{reviewSummary.moments.filter((moment) => moment.liveness).map((moment) => <div className="analyst-liveness-moment" key={moment.id}><h4>{moment.start_label} · {moment.state === "alert" ? "Candidate remains visible" : "Dismissed by filter"}</h4><LiveFlameEvidence liveness={moment.liveness} mode={result.settings?.live_flame_check || "measure_only"} api={API} analyst /></div>)}</section>}

      <div className="panel chart-panel">
        <div className="chart-heading"><div><h3>When did matches appear?</h3><p>Line shows the strongest score in each sampled frame. Each selected model uses its own minimum score.</p></div><div className="chart-legend"><span><i className="legend-line" />Model score</span></div></div>
        {result.media_type === "image" ? <div className="chart-empty">This is a single image, so there is no time timeline. See the detected-label chart below.</div> : chartData.some((point) => point.n_det > 0) ? <div className="chart-wrap"><ResponsiveContainer width="100%" height={310}><LineChart data={chartData} margin={{ top: 12, right: 14, left: 0, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 5" vertical={false} stroke="#e8e7e2" />
          <XAxis dataKey="t" type="number" domain={[0, result.video.duration_s]} tickFormatter={(value) => `${Number(value).toFixed(0)}s`} stroke="#8b919d" />
          <YAxis domain={[0, 1]} tickCount={6} stroke="#8b919d" />
          <Tooltip labelFormatter={(value) => `${Number(value).toFixed(2)}s`} formatter={(value, name) => [Number(value).toFixed(3), name]} />
          {selectedModels.length === 1 && <ReferenceLine y={Math.max(chartThreshold, Number(moduleOptions.find((module) => module.key === selectedModels[0])?.recommended_confidence ?? 0.35))} stroke="#dc7d21" strokeDasharray="5 4" label={{ value: "minimum score", position: "insideTopRight", fill: "#a85b0f", fontSize: 11 }} />}
          <Line type="monotone" dataKey="max_conf" name="Max confidence" stroke="#154a43" strokeWidth={2.5} dot={{ r: 2.5, fill: "#154a43" }} activeDot={{ r: 5 }} connectNulls />
        </LineChart></ResponsiveContainer></div> : <div className="chart-empty">No detections met the selected threshold in this media. That does not prove the target objects are absent.</div>}
      </div>

      <div className="panel distribution-panel">
        <div className="chart-heading"><div><h3>Possible matches in this image</h3><p>Count of boxes that passed the review threshold</p></div></div>
        {classCounts.length ? <div className="chart-wrap"><ResponsiveContainer width="100%" height={Math.max(250, classCounts.length * 38)}><BarChart data={classCounts} layout="vertical" margin={{ top: 5, right: 24, left: 8, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 5" horizontal={false} stroke="#e8e7e2" />
          <XAxis type="number" allowDecimals={false} stroke="#8b919d" />
          <YAxis type="category" dataKey="label" width={150} stroke="#65736b" tick={{ fontSize: 10 }} />
          <Tooltip />
          <Bar dataKey="count" name="Detection boxes" fill="#28735e" radius={[0, 5, 5, 0]} />
        </BarChart></ResponsiveContainer></div> : <div className="chart-empty">No detections meet the selected confidence threshold.</div>}
      </div>

      <div className="panel evidence-gallery">
        <div className="chart-heading"><div><h3>Check the marked evidence</h3><p>Only selected-model boxes above the review threshold are drawn.</p></div><span className="event-count">{evidenceFrames.length} frames</span></div>
        {evidenceFrames.length ? <div className="evidence-grid">{evidenceFrames.map((item) => {
          const filename = `frame_${String(item.sample_index).padStart(6, "0")}.jpg`;
          const url = result.evidence_data_urls?.[filename] || `${API}/api/jobs/${jobId}/evidence/${filename}`;
          return <figure key={item.sample_index}><a href={url} target="_blank" rel="noreferrer"><img src={url} alt={`Annotated model detections at ${Number(item.t).toFixed(2)} seconds`} loading="lazy" /></a><figcaption>{Number(item.t).toFixed(2)}s · model score {Number(item.conf).toFixed(2)}</figcaption></figure>;
        })}</div> : <div className="chart-empty">No sampled frames met the selected confidence threshold, so there are no annotated detection boxes to show.</div>}
      </div>

      <details className="technical-details"><summary>Technical details and downloads</summary><div className="technical-detail-content"><p>Average model inference: {result.inference_timing.mean_ms.toFixed(1)} ms per analyzed frame. Scores are model outputs, not calibrated probabilities or accuracy estimates.</p><p>{selectedModels.includes("weapon") ? `Weapon boxes covering more than ${Math.round((result.review_filter?.weapon_box_max_area_fraction || 0.08) * 100)}% of the image are hidden; this can also hide close-up firearms. Low-light enhancement: ${result.settings?.low_light_weapon_assist ? "on (experimental preprocessing)" : "off"}.` : "Detection quality depends on the selected model and the uploaded media."}</p></div></details>
    </section>}

    <footer><span>SCENESCOPE AI</span><span>Image &amp; video review · YOLO modules · {health?.device || "backend not connected"}</span></footer>
  </main>;
}

export default App;
