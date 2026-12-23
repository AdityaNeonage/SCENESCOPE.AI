"""Evaluate optional AI context notes against human labels on held-out jobs.

This script never runs inference. It reads retained result.json files and only
uses rows marked reviewed=yes and split=test in ai_context_labels.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


LABEL_FIELDS = {
    "fire": {"scene_type", "flame_context", "flame_source", "spread_cue", "smoke_visible", "fire_chip"},
    "weapon": {"object_category", "consistent_across_frames"},
    "injury": {"region_appearance"},
}
LABEL_VALUES = {
    ("fire", "scene_type"): {"shop", "kitchen", "outdoor", "warehouse", "other", "unclear"},
    ("fire", "flame_context"): {"in_scene", "on_screen_or_display", "printed_picture_or_poster", "unclear"},
    ("fire", "flame_source"): {"contained_appliance_or_lamp", "open_flame_controlled_looking", "uncontained_flames_on_materials", "unclear"},
    ("fire", "spread_cue"): {"steady", "growing", "spreading_to_other_objects", "unclear"},
    ("fire", "smoke_visible"): {"yes", "no", "unclear"},
    ("fire", "fire_chip"): {"Looks contained", "May be spreading, check now", "Check this"},
    ("weapon", "object_category"): {"firearm_like", "toy_or_replica_looking", "tool_or_everyday_object", "nothing_relevant", "unclear"},
    ("weapon", "consistent_across_frames"): {"yes", "no", "unclear"},
    ("injury", "region_appearance"): {"wound_or_blood_like_appearance", "no_visible_wound_like_appearance", "unclear"},
}
METRIC_COLUMNS = (
    "module", "field", "labelled_test_cases", "valid_predictions", "accuracy_valid",
    "wilson_95_low", "wilson_95_high", "coverage", "unclear_rate", "invalid_prediction_rate",
)


def _wilson(successes: int, count: int) -> tuple[float | None, float | None]:
    if count <= 0:
        return None, None
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    margin = z * ((p * (1 - p) / count + z * z / (4 * count * count)) ** 0.5) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _canonical(value: Any) -> str:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return str(value if value is not None else "").strip()


def _prediction(item: dict[str, Any], field: str) -> str:
    if field == "fire_chip":
        return _canonical((item.get("chip") or {}).get("text"))
    return _canonical((item.get("fields") or {}).get(field))


def _load_results(directory: Path) -> tuple[dict[tuple[str, str, str], dict[str, Any]], Counter[str]]:
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    statuses: Counter[str] = Counter()
    for path in sorted(directory.glob("*/result.json")):
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        job_id = str(result.get("job_id", path.parent.name))
        opinion = result.get("ai_second_opinion") or {}
        for item in opinion.get("moments", []):
            module = str(item.get("module", ""))
            moment_id = str(item.get("moment_id", ""))
            if module and moment_id:
                index[(job_id, module, moment_id)] = item
                statuses[str(item.get("status", "invalid_output"))] += 1
    return index, statuses


def evaluate(labels_path: Path, results_dir: Path, output_dir: Path) -> dict[str, Any]:
    results, statuses = _load_results(results_dir)
    rows: list[dict[str, str]] = []
    with labels_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"job_id", "module", "moment_id", "field", "ground_truth", "reviewed", "split"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Label file must include columns: {', '.join(sorted(required))}")
        for raw in reader:
            if (raw.get("reviewed") or "").strip().lower() != "yes":
                continue
            if (raw.get("split") or "").strip().lower() != "test":
                continue
            module = (raw.get("module") or "").strip()
            field = (raw.get("field") or "").strip()
            if field not in LABEL_FIELDS.get(module, set()):
                raise ValueError(f"Unsupported label field {module}.{field}")
            if not (raw.get("ground_truth") or "").strip():
                raise ValueError("Reviewed test labels must include ground_truth")
            if (module, field) in LABEL_VALUES and raw["ground_truth"].strip() not in LABEL_VALUES[(module, field)]:
                raise ValueError(f"Unsupported ground-truth value for {module}.{field}")
            rows.append({key: (value or "").strip() for key, value in raw.items()})

    grouped: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    confusion: dict[tuple[str, str], Counter[tuple[str, str]]] = defaultdict(Counter)
    for label in rows:
        key = (label["job_id"], label["module"], label["moment_id"])
        item = results.get(key)
        predicted = _prediction(item, label["field"]) if item and item.get("status") == "ready" else ""
        grouped[(label["module"], label["field"])].append((label["ground_truth"], predicted))
        if predicted:
            confusion[(label["module"], label["field"])][(label["ground_truth"], predicted)] += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    for (module, field), pairs in sorted(grouped.items()):
        valid = [(truth, prediction) for truth, prediction in pairs if prediction]
        correct = sum(truth == prediction for truth, prediction in valid)
        low, high = _wilson(correct, len(valid))
        total = len(pairs)
        metric_rows.append({
            "module": module,
            "field": field,
            "labelled_test_cases": total,
            "valid_predictions": len(valid),
            "accuracy_valid": round(correct / len(valid), 6) if valid else "",
            "wilson_95_low": round(low, 6) if low is not None else "",
            "wilson_95_high": round(high, 6) if high is not None else "",
            "coverage": round(len(valid) / total, 6) if total else "",
            "unclear_rate": round(sum(prediction == "unclear" for _, prediction in valid) / len(valid), 6) if valid else "",
            "invalid_prediction_rate": round((total - len(valid)) / total, 6) if total else "",
        })

    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        writer.writerows(metric_rows)
    with (output_dir / "confusion.csv").open("w", encoding="utf-8", newline="") as stream:
        columns = ("module", "field", "ground_truth", "prediction", "count")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for (module, field), counts in sorted(confusion.items()):
            for (truth, prediction), count in sorted(counts.items()):
                writer.writerow({"module": module, "field": field, "ground_truth": truth, "prediction": prediction, "count": count})

    status_total = sum(statuses.values())
    summary = {
        "labelled_test_cases": len(rows),
        "fields_evaluated": len(metric_rows),
        "ai_moment_status_counts": dict(sorted(statuses.items())),
        "invalid_output_rate": round(statuses.get("invalid_output", 0) / status_total, 6) if status_total else None,
        "metrics_path": str(output_dir / "metrics.csv"),
        "confusion_path": str(output_dir / "confusion.csv"),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path(__file__).with_name("ai_context_labels.csv"))
    parser.add_argument("--results", type=Path, default=Path(__file__).parents[1] / "data" / "jobs")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("ai_context_output"))
    args = parser.parse_args()
    summary = evaluate(args.labels, args.results, args.out)
    if not summary["labelled_test_cases"]:
        print("No reviewed test labels found; metrics contain headers only.")
    else:
        print(f"Evaluated {summary['labelled_test_cases']} reviewed held-out field labels.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
