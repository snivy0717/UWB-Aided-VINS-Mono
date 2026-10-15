#!/usr/bin/env python3
"""Causally replay the dynamic-map core from a saved VINS trajectory and UWB CSV."""

import argparse
import csv
import hashlib
import importlib.util
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


PER_UPDATE_FIELDS = (
    "target_timestamp_ns", "state", "pre_update_scale", "pre_update_yaw_deg",
    "pre_update_translation_x", "pre_update_translation_y", "associated_anchor_count",
    "selected_responder_ids", "selected_source_timestamps_ns", "selected_ages_s",
    "selected_measured_ranges_m", "selected_adjusted_ranges_m", "new_source_count",
    "p04_attempted", "p04_success", "p04_reason", "support_count", "estimated_dp_x",
    "estimated_dp_y", "instant_applied_dp_x", "instant_applied_dp_y",
    "dynamic_baseline_body_x", "dynamic_baseline_body_y", "dynamic_corrected_body_x",
    "dynamic_corrected_body_y", "r02_update_applied", "r02_update_reason",
    "translation_update_x", "translation_update_y", "yaw_update_deg", "post_update_scale",
    "post_update_yaw_deg", "post_update_translation_x", "post_update_translation_y",
    "uwb_residual_before_rmse_m", "uwb_residual_after_rmse_m", "condition", "gdop",
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", required=True)
    parser.add_argument("--uwb", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--core", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_csv(path, fields, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {key: float("nan") for key in
                ("count", "mean", "median", "rmse", "p90", "p95", "maximum")}
    return {"count": int(len(values)), "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "rmse": float(np.sqrt(np.mean(values * values))),
            "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)), "maximum": float(np.max(values))}


def yaml_plain(value):
    if isinstance(value, dict):
        return {key: yaml_plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [yaml_plain(child) for child in value]
    if isinstance(value, np.ndarray):
        return [yaml_plain(child) for child in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def load_trajectory(path):
    samples = []
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.rstrip("\n").split(",")
            while fields and fields[-1] == "":
                fields.pop()
            if len(fields) != 11:
                raise ValueError(f"trajectory line {line_number} does not contain 11 fields")
            values = np.asarray([float(value) for value in fields], dtype=float)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"trajectory line {line_number} contains non-finite data")
            samples.append({"stamp_ns": int(fields[0]), "position": values[1:4],
                            "quaternion": values[4:8], "linear_velocity": values[8:11],
                            "angular_velocity": np.zeros(3), "source_line": line_number})
    if any(right["stamp_ns"] <= left["stamp_ns"] for left, right in zip(samples, samples[1:])):
        raise ValueError("trajectory timestamps must be strictly increasing")
    return samples


def load_uwb(path):
    expected = ("phone_timestamp_ns", "phone_timestamp_s", "host_timestamp_s",
                "embedded_timestamp_ms", "embedded_unwrapped_ms", "responder_id",
                "range_status", "precision_range_m", "precision_range_error_m",
                "noise", "vpeak", "snr_db")
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != expected:
            raise ValueError("aligned UWB CSV header mismatch")
        rows = list(reader)
    result = []
    for index, row in enumerate(rows, 1):
        result.append({"stamp_ns": int(row["phone_timestamp_ns"]),
                       "responder_id": int(row["responder_id"]),
                       "range_status": int(row["range_status"]),
                       "measured_range_m": float(row["precision_range_m"]),
                       "source_row": index})
    return result, expected


def map_tag(core_module, engine, sample, record, corrected):
    yaw = math.radians(float(record["pre_update_yaw_deg"]))
    rotation = np.asarray([[math.cos(yaw), -math.sin(yaw)],
                           [math.sin(yaw), math.cos(yaw)]])
    body = np.asarray([record["dynamic_corrected_body_x"], record["dynamic_corrected_body_y"]]
                      if corrected else
                      [record["dynamic_baseline_body_x"], record["dynamic_baseline_body_y"]],
                      dtype=float)
    rotation3 = np.eye(3)
    rotation3[:2, :2] = rotation
    lever = rotation3 @ core_module.quaternion_rotation(sample["quaternion"]) @ engine.lever
    return body + lever[:2]


def main():
    args = arguments()
    inputs = {key: Path(value).expanduser().resolve()
              for key, value in vars(args).items() if key != "output_dir"}
    for key, path in inputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"{key}: {path}")
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=False, exist_ok=False)

    spec = importlib.util.spec_from_file_location("dynamic_map_saved_input_core", inputs["core"])
    core_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core_module)
    config = core_module.load_configuration(inputs["config"])
    anchors, lever, groups, stops = core_module.load_inputs(config)
    engine = core_module.DynamicMapCore(config, anchors, lever, groups, stops)
    trajectory = load_trajectory(inputs["trajectory"])
    uwb, uwb_header = load_uwb(inputs["uwb"])
    if max(trajectory[0]["stamp_ns"], uwb[0]["stamp_ns"]) > min(
            trajectory[-1]["stamp_ns"], uwb[-1]["stamp_ns"]):
        raise ValueError("VINS and UWB inputs have no time overlap")

    manifest = []
    for name, path in inputs.items():
        manifest.append({"name": name, "path": str(path), "size_bytes": path.stat().st_size,
                         "sha256": digest(path)})
    write_csv(output / "offline_input_manifest.csv", manifest[0].keys(), manifest)

    events = [(item["stamp_ns"], 0, index, "uwb", item)
              for index, item in enumerate(uwb)]
    events += [(item["stamp_ns"], 1, index, "pose", item)
               for index, item in enumerate(trajectory)]
    events.sort(key=lambda item: item[:3])
    update_rows, state_rows = [], []
    initialization_written = False
    evaluation_rows = []
    evaluation_segments = {segment for group_id in config["evaluation_group_ids"]
                           for segment in groups[group_id]["segment_ids"]}
    segment_map = {segment: groups[group_id]["map_xy"]
                   for group_id in config["evaluation_group_ids"]
                   for segment in groups[group_id]["segment_ids"]}
    arrival = 0
    for _, _, _, event_type, item in events:
        arrival += 1
        item["arrival_index"] = arrival
        if event_type == "uwb":
            engine.add_uwb(item)
            continue
        record, event = engine.process_odometry(item)
        if engine.initialization is not None and not initialization_written:
            write_csv(output / "offline_dynamic_map_initialization_segments.csv",
                      engine.segment_records[0].keys(), engine.segment_records)
            initialization_written = True
        if record is None:
            continue
        update_rows.append(record)
        if event["state_record"] is not None:
            state_rows.append(event["state_record"])
        for segment in sorted(evaluation_segments):
            stop = stops[segment]
            if stop.start_ns <= item["stamp_ns"] <= stop.end_ns:
                baseline = map_tag(core_module, engine, item, record, False)
                corrected = map_tag(core_module, engine, item, record, True)
                actual = segment_map[segment]
                baseline_error = float(np.linalg.norm(baseline - actual))
                corrected_error = float(np.linalg.norm(corrected - actual))
                evaluation_rows.append({
                    "target_timestamp_ns": item["stamp_ns"], "segment_id": segment,
                    "map_x": actual[0], "map_y": actual[1],
                    "baseline_tag_map_x": baseline[0], "baseline_tag_map_y": baseline[1],
                    "corrected_tag_map_x": corrected[0], "corrected_tag_map_y": corrected[1],
                    "baseline_error_m": baseline_error, "corrected_error_m": corrected_error,
                    "improvement_m": baseline_error - corrected_error,
                    "p04_success": record["p04_success"], "p04_reason": record["p04_reason"],
                    "estimated_dp_x": record["estimated_dp_x"],
                    "estimated_dp_y": record["estimated_dp_y"],
                    "applied_dp_x": record["instant_applied_dp_x"],
                    "applied_dp_y": record["instant_applied_dp_y"],
                })
                break

    if engine.initialization is None:
        raise RuntimeError(f"D initialization failed: {engine.failure_reason}")
    write_csv(output / "offline_dynamic_map_per_update.csv", PER_UPDATE_FIELDS, update_rows)
    write_csv(output / "offline_dynamic_map_state_updates.csv", PER_UPDATE_FIELDS, state_rows)
    evaluation_fields = tuple(evaluation_rows[0])
    write_csv(output / "offline_stop_evaluation_per_update.csv", evaluation_fields, evaluation_rows)

    stop_statistics = []
    for segment in sorted(evaluation_segments):
        rows = [row for row in evaluation_rows if row["segment_id"] == segment]
        baseline = [row["baseline_error_m"] for row in rows]
        corrected = [row["corrected_error_m"] for row in rows]
        improvement = np.asarray(baseline) - np.asarray(corrected)
        row = {"scope": f"S{segment}", "segment_id": segment, "sample_count": len(rows),
               "map_x": segment_map[segment][0], "map_y": segment_map[segment][1]}
        for prefix, values in (("baseline", baseline), ("corrected", corrected),
                               ("improvement", improvement)):
            row.update({f"{prefix}_{key}": value for key, value in stats(values).items()})
        row.update({"better_count": int(np.sum(improvement > 0)),
                    "better_fraction": float(np.mean(improvement > 0)),
                    "worse_count": int(np.sum(improvement < 0)),
                    "worse_fraction": float(np.mean(improvement < 0)),
                    "worse_over_0_25_count": int(np.sum(improvement < -0.25)),
                    "worse_over_0_50_count": int(np.sum(improvement < -0.50)),
                    "worse_over_1_00_count": int(np.sum(improvement < -1.00))})
        stop_statistics.append(row)
    all_baseline = [row["baseline_error_m"] for row in evaluation_rows]
    all_corrected = [row["corrected_error_m"] for row in evaluation_rows]
    all_improvement = np.asarray(all_baseline) - np.asarray(all_corrected)
    aggregate = {"scope": "all_evaluation_segments", "segment_id": "",
                 "sample_count": len(evaluation_rows), "map_x": "", "map_y": ""}
    for prefix, values in (("baseline", all_baseline), ("corrected", all_corrected),
                           ("improvement", all_improvement)):
        aggregate.update({f"{prefix}_{key}": value for key, value in stats(values).items()})
    aggregate.update({"better_count": int(np.sum(all_improvement > 0)),
                      "better_fraction": float(np.mean(all_improvement > 0)),
                      "worse_count": int(np.sum(all_improvement < 0)),
                      "worse_fraction": float(np.mean(all_improvement < 0)),
                      "worse_over_0_25_count": int(np.sum(all_improvement < -0.25)),
                      "worse_over_0_50_count": int(np.sum(all_improvement < -0.50)),
                      "worse_over_1_00_count": int(np.sum(all_improvement < -1.00))})
    segment_baseline_rmse = [row["baseline_rmse"] for row in stop_statistics]
    segment_corrected_rmse = [row["corrected_rmse"] for row in stop_statistics]
    by_location = defaultdict(list)
    for row in stop_statistics:
        by_location[(row["map_x"], row["map_y"])].append(row)
    location_baseline = [float(np.mean([row["baseline_rmse"] for row in rows]))
                         for rows in by_location.values()]
    location_corrected = [float(np.mean([row["corrected_rmse"] for row in rows]))
                          for rows in by_location.values()]
    aggregate.update({"segment_equal_baseline_rmse_m": float(np.mean(segment_baseline_rmse)),
                      "segment_equal_corrected_rmse_m": float(np.mean(segment_corrected_rmse)),
                      "location_equal_baseline_rmse_m": float(np.mean(location_baseline)),
                      "location_equal_corrected_rmse_m": float(np.mean(location_corrected))})
    stop_statistics.append(aggregate)
    fields = list(dict.fromkeys(key for row in stop_statistics for key in row))
    write_csv(output / "offline_stop_statistics.csv", fields, stop_statistics)

    reasons = Counter(row["p04_reason"] for row in update_rows if row["p04_attempted"])
    worst = min(evaluation_rows, key=lambda row: row["improvement_m"])
    summary = engine.summary()
    summary.update({
        "inputs": {name: str(path) for name, path in inputs.items()},
        "input_counts": {"trajectory": len(trajectory), "uwb": len(uwb)},
        "uwb_header": list(uwb_header), "causal_event_order": "stamp, UWB before pose on exact tie",
        "online_decisions_use_evaluation_coordinates": False,
        "dynamic_update_count": len(update_rows), "p04_reason_counts": dict(reasons),
        "evaluation": {"segments": sorted(evaluation_segments), "overall": aggregate,
                       "per_segment": stop_statistics[:-1], "worst_degradation": worst},
    })
    summary = yaml_plain(summary)
    with (output / "offline_summary.yaml").open("x") as stream:
        yaml.safe_dump(summary, stream, sort_keys=False)

    points = np.asarray([[row["baseline_tag_map_x"], row["baseline_tag_map_y"]]
                         for row in evaluation_rows])
    corrected_points = np.asarray([[row["corrected_tag_map_x"], row["corrected_tag_map_y"]]
                                   for row in evaluation_rows])
    fig, ax = plt.subplots(figsize=(9, 7))
    base_all = np.asarray([[row["dynamic_baseline_body_x"], row["dynamic_baseline_body_y"]]
                           for row in update_rows])
    corr_all = np.asarray([[row["dynamic_corrected_body_x"], row["dynamic_corrected_body_y"]]
                           for row in update_rows])
    ax.plot(base_all[:, 0], base_all[:, 1], label="baseline body", linewidth=1)
    ax.plot(corr_all[:, 0], corr_all[:, 1], label="corrected body", linewidth=1)
    ax.scatter([segment_map[s][0] for s in sorted(evaluation_segments)],
               [segment_map[s][1] for s in sorted(evaluation_segments)], marker="x",
               color="black", label="held-out stop controls")
    ax.set_aspect("equal", adjustable="box"); ax.grid(True); ax.legend()
    ax.set_xlabel("map x [m]"); ax.set_ylabel("map y [m]")
    fig.tight_layout(); fig.savefig(output / "offline_baseline_corrected_trajectory.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [row["scope"] for row in stop_statistics[:-1]]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, segment_baseline_rmse, 0.36, label="baseline")
    ax.bar(x + 0.18, segment_corrected_rmse, 0.36, label="corrected")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("XY RMSE [m]")
    ax.grid(True, axis="y"); ax.legend(); fig.tight_layout()
    fig.savefig(output / "offline_stop_error.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    norms = [math.hypot(row["applied_dp_x"], row["applied_dp_y"])
             for row in evaluation_rows]
    ax.scatter(norms, [row["improvement_m"] for row in evaluation_rows], s=7, alpha=0.5)
    ax.axhline(0, color="black", linewidth=1); ax.grid(True)
    ax.set_xlabel("applied dP norm [m]"); ax.set_ylabel("actual stop improvement [m]")
    fig.tight_layout(); fig.savefig(output / "offline_dp_vs_actual_improvement.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    time_s = [(int(row["target_timestamp_ns"]) - int(update_rows[0]["target_timestamp_ns"])) * 1e-9
              for row in update_rows]
    ax.plot(time_s, [row["post_update_yaw_deg"] for row in update_rows], label="yaw [deg]")
    ax2 = ax.twinx()
    ax2.plot(time_s, [row["post_update_translation_x"] for row in update_rows], label="tx", color="tab:orange")
    ax2.plot(time_s, [row["post_update_translation_y"] for row in update_rows], label="ty", color="tab:green")
    ax.grid(True); ax.set_xlabel("time after first dynamic output [s]")
    ax.set_ylabel("yaw [deg]"); ax2.set_ylabel("translation [m]")
    fig.tight_layout(); fig.savefig(output / "offline_map_transform_vs_time.png", dpi=180); plt.close(fig)
    print(yaml.safe_dump(summary, sort_keys=False))


if __name__ == "__main__":
    main()
