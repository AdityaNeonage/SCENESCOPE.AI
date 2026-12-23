from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from eval.ai_context_eval import evaluate


def test_ai_context_eval_uses_only_reviewed_test_labels_and_reports_intervals(tmp_path):
    results = tmp_path / "jobs"
    job = results / "job-1"
    job.mkdir(parents=True)
    (job / "result.json").write_text(json.dumps({
        "job_id": "job-1",
        "ai_second_opinion": {"moments": [
            {"moment_id": "m1", "module": "fire", "status": "ready",
             "fields": {"flame_source": "contained_appliance_or_lamp"},
             "chip": {"text": "Looks contained"}},
            {"moment_id": "m2", "module": "fire", "status": "invalid_output", "fields": {}},
        ]},
    }), encoding="utf-8")
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "job_id,module,moment_id,field,ground_truth,reviewed,split,reviewer,notes\n"
        "job-1,fire,m1,flame_source,contained_appliance_or_lamp,yes,test,r1,\n"
        "job-1,fire,m1,fire_chip,Check this,yes,test,r1,\n"
        "job-1,fire,m2,flame_source,unclear,yes,test,r1,\n"
        "job-1,fire,m1,flame_source,wrong,no,test,r1,excluded\n"
        "job-1,fire,m1,flame_source,wrong,yes,calibration,r1,excluded\n",
        encoding="utf-8",
    )
    output = tmp_path / "out"

    summary = evaluate(labels, results, output)
    with (output / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    source = next(row for row in rows if row["field"] == "flame_source")
    assert summary["labelled_test_cases"] == 3
    assert source["labelled_test_cases"] == "2"
    assert source["valid_predictions"] == "1"
    assert source["accuracy_valid"] == "1.0"
    assert source["coverage"] == "0.5"
    assert source["wilson_95_low"] and source["wilson_95_high"]
    assert summary["invalid_output_rate"] == 0.5


def test_ai_context_eval_empty_labels_writes_header_only_metrics(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("job_id,module,moment_id,field,ground_truth,reviewed,split\n", encoding="utf-8")
    output = tmp_path / "out"

    summary = evaluate(labels, tmp_path / "missing-jobs", output)

    assert summary["labelled_test_cases"] == 0
    assert len((output / "metrics.csv").read_text(encoding="utf-8").splitlines()) == 1
    assert len((output / "confusion.csv").read_text(encoding="utf-8").splitlines()) == 1
