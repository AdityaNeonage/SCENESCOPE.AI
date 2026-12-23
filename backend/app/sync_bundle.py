"""Helpers for running SceneScope analysis synchronously in serverless environments (Vercel)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import cv2


_MAX_RESPONSE_BYTES = 3_800_000


def _encode_image_data_url(path: Path, *, max_side: int = 720, quality: int = 70) -> str | None:
    if not path.is_file():
        return None
    suffix = path.suffix.lower()
    if suffix == ".png":
        raw = path.read_bytes()
        if len(raw) > 400_000:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                return None
            h, w = image.shape[:2]
            scale = min(1.0, max_side / max(h, w, 1))
            if scale < 1.0:
                image = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if not ok:
                return None
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w, 1))
    if scale < 1.0:
        image = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _select_evidence_filenames(output: dict[str, Any], evidence_dir: Path, limit: int = 12) -> list[str]:
    ordered: list[str] = []

    def add(name: str | None) -> None:
        if name and name not in ordered and (evidence_dir / name).is_file():
            ordered.append(name)

    for moment in (output.get("review_summary") or {}).get("moments") or []:
        url = str(moment.get("evidence_url") or "")
        if "/evidence/" in url:
            add(url.rsplit("/", 1)[-1])

    for config in (output.get("configurations") or {}).values():
        if isinstance(config, dict):
            for alert in config.get("alerts") or []:
                add(alert.get("evidence_file"))

    for name in output.get("evidence_files") or []:
        add(name)

    return ordered[:limit]


def _rewrite_urls_in_place(output: dict[str, Any], url_map: dict[str, str]) -> None:
    if not url_map:
        return
    for moment in (output.get("review_summary") or {}).get("moments") or []:
        url = moment.get("evidence_url")
        if url in url_map:
            moment["evidence_url"] = url_map[url]
        liveness = moment.get("liveness")
        if isinstance(liveness, dict):
            diag = liveness.get("diagnostic_urls")
            if isinstance(diag, dict):
                for key, diag_url in list(diag.items()):
                    if diag_url in url_map:
                        diag[key] = url_map[diag_url]

    for config in (output.get("configurations") or {}).values():
        if isinstance(config, dict):
            for moment in ((config.get("review_summary") or {}).get("moments") or []):
                url = moment.get("evidence_url")
                if url in url_map:
                    moment["evidence_url"] = url_map[url]

    ai = output.get("ai_second_opinion")
    if isinstance(ai, dict):
        for moment in ai.get("moments") or []:
            for frame in moment.get("checked_frames") or []:
                url = frame.get("url")
                if url in url_map:
                    frame["url"] = url_map[url]


def hydrate_sync_result(output: dict[str, Any], job_dir: Path, job_id: str) -> dict[str, Any]:
    """Attach inline exports and compact data-URL evidence so stateless serverless responses work standalone."""
    evidence_dir = job_dir / "evidence"
    ai_dir = job_dir / "ai_evidence"
    liveness_dir = job_dir / "liveness"
    filenames = _select_evidence_filenames(output, evidence_dir) if evidence_dir.is_dir() else []

    raw_report = (job_dir / "report.html").read_text(encoding="utf-8") if (job_dir / "report.html").is_file() else ""
    events_csv = (job_dir / "events.csv").read_text(encoding="utf-8") if (job_dir / "events.csv").is_file() else ""
    summary_txt = str((output.get("review_summary") or {}).get("share_text") or "")

    for max_side, quality in ((720, 70), (480, 52), (360, 42)):
        evidence_data_urls: dict[str, str] = {}
        url_map: dict[str, str] = {}
        for name in filenames:
            data_url = _encode_image_data_url(evidence_dir / name, max_side=max_side, quality=quality)
            if data_url:
                evidence_data_urls[name] = data_url
                url_map[f"/api/jobs/{job_id}/evidence/{name}"] = data_url

        if ai_dir.is_dir():
            for path in sorted(ai_dir.glob("*.jpg"))[:6]:
                data_url = _encode_image_data_url(path, max_side=max_side, quality=quality)
                if data_url:
                    url_map[f"/api/jobs/{job_id}/ai-evidence/{path.name}"] = data_url

        if liveness_dir.is_dir():
            for path in sorted(liveness_dir.glob("*.png"))[:9]:
                data_url = _encode_image_data_url(path, max_side=max_side, quality=quality)
                if data_url:
                    url_map[f"/api/jobs/{job_id}/liveness/{path.name}"] = data_url

        report_html = raw_report
        for old_url, data_url in url_map.items():
            report_html = report_html.replace(old_url, data_url)

        candidate = dict(output)
        candidate["sync_complete"] = True
        candidate["evidence_data_urls"] = evidence_data_urls
        candidate["events_csv"] = events_csv
        candidate["report_html"] = report_html
        candidate["summary_txt"] = summary_txt
        candidate["job_id"] = job_id

        if len(json.dumps(candidate).encode("utf-8")) <= _MAX_RESPONSE_BYTES:
            _rewrite_urls_in_place(candidate, url_map)
            return candidate

    # Last-resort fallback: drop inline images so the JSON response always fits under Vercel's 4.5 MB cap.
    output["sync_complete"] = True
    output["evidence_data_urls"] = {}
    output["events_csv"] = events_csv
    output["report_html"] = raw_report
    output["summary_txt"] = summary_txt
    output["job_id"] = job_id
    return output
