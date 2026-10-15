#!/usr/bin/env python3
"""Compare two independent clean online dynamic-map runs.

This is a post-run diagnostic.  Stop-control coordinates are only used after
all online D/P04/R02 decisions have already been recorded.
"""

import argparse
import csv
import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run1", required=True)
    parser.add_argument("--run2", required=True)
    parser.add_argument("--bag", required=True)
    parser.add_argument("--stops", required=True)
    parser.add_argument("--controls", required=True)
    parser.add_argument("--anchors", required=True)
    parser.add_argument("--dynamic-config", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fieldnames, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def finite_float(row, key, default=float("nan")):
    try:
        value = float(row[key])
        return value if math.isfinite(value) else default
    except (KeyError, TypeError, ValueError):
        return default


def int_value(row, key, default=0):
    try:
        return int(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def statistics(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {key: float("nan") for key in
                ("count", "mean", "median", "rmse", "p90", "p95", "p99", "maximum")}
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "rmse": float(np.sqrt(np.mean(values * values))),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "maximum": float(np.max(values)),
    }


def quaternion_rotation(w, x, y, z):
    q = np.asarray([w, x, y, z], dtype=float)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("invalid VINS quaternion")
    w, x, y, z = q / norm
    return np.asarray([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def tag_offset_xy(odom, yaw_deg, lever):
    body_rotation = quaternion_rotation(
        finite_float(odom, "orientation_w"), finite_float(odom, "orientation_x"),
        finite_float(odom, "orientation_y"), finite_float(odom, "orientation_z"))
    yaw = math.radians(yaw_deg)
    map_rotation = np.asarray([[math.cos(yaw), -math.sin(yaw), 0.0],
                               [math.sin(yaw), math.cos(yaw), 0.0],
                               [0.0, 0.0, 1.0]])
    return (map_rotation @ body_rotation @ lever)[:2]


def parse_runtime_trajectory(path):
    timestamps = []
    with path.open() as stream:
        for line in stream:
            fields = line.rstrip("\n").split(",")
            while fields and fields[-1] == "":
                fields.pop()
            if len(fields) != 11:
                continue
            try:
                timestamp = int(fields[0])
                numeric = np.asarray([float(value) for value in fields[1:]], dtype=float)
            except ValueError:
                continue
            if np.all(np.isfinite(numeric)):
                timestamps.append(timestamp)
    return timestamps


def log_events(path):
    patterns = {
        "initialization_finish": "Initialization finish!",
        "failure_detection": "failure detection!",
        "system_reboot": "system reboot!",
        "terminate_called": "terminate called",
        "segmentation_fault": "Segmentation fault",
        "traceback": "Traceback",
    }
    result = {key: [] for key in patterns}
    with path.open(errors="replace") as stream:
        for line_number, line in enumerate(stream, 1):
            for key, text in patterns.items():
                if text in line:
                    match = re.search(r"\[([0-9]+\.[0-9]+)\]", line)
                    result[key].append({"line": line_number,
                                        "wall_time_s": float(match.group(1)) if match else None,
                                        "text": line.rstrip()})
    return result


def load_run(label, root, lever):
    online = root / "online_output"
    summary = yaml.safe_load((online / "online_dynamic_map_summary.yaml").read_text())
    updates = read_csv(online / "online_dynamic_map_per_update.csv")
    odometry = read_csv(online / "online_input_vins_odometry.csv")
    odom_by_stamp = {int(row["header_stamp_ns"]): row for row in odometry}
    enriched = []
    for row in updates:
        stamp = int(row["target_timestamp_ns"])
        odom = odom_by_stamp.get(stamp)
        if odom is None:
            raise RuntimeError(f"{label}: no captured VINS odometry for update {stamp}")
        offset = tag_offset_xy(odom, finite_float(row, "pre_update_yaw_deg"), lever)
        baseline = np.asarray([finite_float(row, "dynamic_baseline_body_x"),
                               finite_float(row, "dynamic_baseline_body_y")]) + offset
        corrected = np.asarray([finite_float(row, "dynamic_corrected_body_x"),
                                finite_float(row, "dynamic_corrected_body_y")]) + offset
        enriched.append({"stamp": stamp, "row": row, "baseline": baseline,
                         "corrected": corrected})
    runtime_path = root / "runtime_output" / "vins_result_no_loop.csv"
    runtime_stamps = parse_runtime_trajectory(runtime_path)
    comparison_path = root / "online_offline_comparison" / "reboot_aware_comparison_summary.yaml"
    comparison = yaml.safe_load(comparison_path.read_text())
    events = read_csv(online / "online_internal_reboot_events.csv")
    exits = {}
    for line in (root / "process_exit_status.txt").read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            exits[key] = int(value)
    return {"label": label, "root": root, "summary": summary, "updates": enriched,
            "odometry": odometry, "runtime_path": runtime_path,
            "runtime_stamps": runtime_stamps, "comparison": comparison,
            "events": events, "exits": exits,
            "logs": log_events(root / "vins_estimator.log")}


def metric_fields(prefix, values):
    return {f"{prefix}_{key}": value for key, value in statistics(values).items()}


def evaluation_rows(run, stops, segment_map):
    rows = []
    for stop in stops:
        segment = int(stop["segment_id"])
        if segment < 22 or segment > 31:
            continue
        start = int(stop["start_timestamp"])
        end = int(stop["end_timestamp"])
        actual = np.asarray(segment_map[segment], dtype=float)
        samples = [item for item in run["updates"] if start <= item["stamp"] <= end]
        baseline_errors = [float(np.linalg.norm(item["baseline"] - actual)) for item in samples]
        corrected_errors = [float(np.linalg.norm(item["corrected"] - actual)) for item in samples]
        improvements = np.asarray(baseline_errors) - np.asarray(corrected_errors)
        row = {"run": run["label"], "scope": "segment", "segment_id": segment,
               "map_x": actual[0], "map_y": actual[1], "sample_count": len(samples)}
        row.update(metric_fields("baseline_error_m", baseline_errors))
        row.update(metric_fields("corrected_error_m", corrected_errors))
        row.update(metric_fields("improvement_m", improvements))
        if len(samples):
            row.update({
                "corrected_better_count": int(np.sum(improvements > 0.0)),
                "corrected_better_fraction": float(np.mean(improvements > 0.0)),
                "corrected_worse_count": int(np.sum(improvements < 0.0)),
                "corrected_worse_fraction": float(np.mean(improvements < 0.0)),
                "worse_over_0_25_count": int(np.sum(improvements < -0.25)),
                "worse_over_0_50_count": int(np.sum(improvements < -0.50)),
                "worse_over_1_00_count": int(np.sum(improvements < -1.00)),
            })
        rows.append(row)
    return rows


def aggregate_evaluation(run, stops, segment_map, segments, scope):
    sample_groups = []
    for stop in stops:
        segment = int(stop["segment_id"])
        if segment not in segments:
            continue
        actual = np.asarray(segment_map[segment], dtype=float)
        samples = [item for item in run["updates"]
                   if int(stop["start_timestamp"]) <= item["stamp"] <= int(stop["end_timestamp"])]
        b = np.asarray([np.linalg.norm(item["baseline"] - actual) for item in samples])
        c = np.asarray([np.linalg.norm(item["corrected"] - actual) for item in samples])
        sample_groups.append((segment, tuple(actual), b, c))
    all_b = np.concatenate([item[2] for item in sample_groups])
    all_c = np.concatenate([item[3] for item in sample_groups])
    improvement = all_b - all_c
    row = {"run": run["label"], "scope": scope, "segment_id": "",
           "map_x": "", "map_y": "", "sample_count": len(all_b)}
    row.update(metric_fields("baseline_error_m", all_b))
    row.update(metric_fields("corrected_error_m", all_c))
    row.update(metric_fields("improvement_m", improvement))
    row.update({
        "corrected_better_count": int(np.sum(improvement > 0.0)),
        "corrected_better_fraction": float(np.mean(improvement > 0.0)),
        "corrected_worse_count": int(np.sum(improvement < 0.0)),
        "corrected_worse_fraction": float(np.mean(improvement < 0.0)),
        "worse_over_0_25_count": int(np.sum(improvement < -0.25)),
        "worse_over_0_50_count": int(np.sum(improvement < -0.50)),
        "worse_over_1_00_count": int(np.sum(improvement < -1.00)),
    })
    segment_equal_b = [float(np.mean(item[2])) for item in sample_groups]
    segment_equal_c = [float(np.mean(item[3])) for item in sample_groups]
    by_location = defaultdict(list)
    for _, location, b, c in sample_groups:
        by_location[location].append((b, c))
    location_b = []
    location_c = []
    for groups in by_location.values():
        location_b.append(float(np.mean(np.concatenate([item[0] for item in groups]))))
        location_c.append(float(np.mean(np.concatenate([item[1] for item in groups]))))
    row.update({
        "segment_equal_baseline_mean_m": float(np.mean(segment_equal_b)),
        "segment_equal_corrected_mean_m": float(np.mean(segment_equal_c)),
        "segment_equal_improvement_m": float(np.mean(segment_equal_b) - np.mean(segment_equal_c)),
        "location_equal_baseline_mean_m": float(np.mean(location_b)),
        "location_equal_corrected_mean_m": float(np.mean(location_c)),
        "location_equal_improvement_m": float(np.mean(location_b) - np.mean(location_c)),
    })
    return row


def flatten(prefix, value, output):
    if isinstance(value, dict):
        for key, child in value.items():
            flatten(f"{prefix}.{key}" if prefix else str(key), child, output)
    else:
        output[prefix] = value


def main():
    args = parse_args()
    paths = {key: Path(value).resolve() for key, value in vars(args).items() if key != "output_dir"}
    for key, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"{key}: {path}")
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=False, exist_ok=False)

    controls = yaml.safe_load(paths["controls"].read_text())
    anchors = yaml.safe_load(paths["anchors"].read_text())
    dynamic_config = yaml.safe_load(paths["dynamic_config"].read_text())
    lever = np.asarray(controls["P_UWB_IMU"], dtype=float)
    if lever.shape != (3,) or not np.all(np.isfinite(lever)):
        raise ValueError("invalid P_UWB_IMU")
    segment_map = {}
    for group in controls["control_groups"]:
        for segment in group["segment_ids"]:
            segment_map[int(segment)] = tuple(float(value) for value in group["map_xy_m"])
    stops = read_csv(paths["stops"])
    if [int(row["segment_id"]) for row in stops] != list(range(1, 32)):
        raise ValueError("stop segment IDs must be exactly 1..31")

    runs = [load_run("run1", paths["run1"], lever),
            load_run("run2", paths["run2"], lever)]

    manifest = []
    manifest_paths = {
        "bag": paths["bag"], "stops": paths["stops"], "controls": paths["controls"],
        "anchors": paths["anchors"], "dynamic_config": paths["dynamic_config"]}
    for run in runs:
        manifest_paths[f"{run['label']}_android_config"] = run["root"] / "android_config_runtime.yaml"
        manifest_paths[f"{run['label']}_dynamic_config"] = run["root"] / "uwb_dynamic_map_diagnostic_runtime.yaml"
        manifest_paths[f"{run['label']}_runtime_no_loop"] = run["runtime_path"]
        manifest_paths[f"{run['label']}_online_updates"] = run["root"] / "online_output" / "online_dynamic_map_per_update.csv"
    for name, path in manifest_paths.items():
        manifest.append({"input_name": name, "absolute_path": str(path),
                         "size_bytes": path.stat().st_size, "sha256": sha256(path)})
    write_csv(output / "clean_repeat_input_manifest.csv", list(manifest[0]), manifest)

    run_stats = []
    reboot_rows = []
    d_rows = []
    p04_rows = []
    offline_rows = []
    exit_rows = []
    for run in runs:
        summary = run["summary"]
        counters = summary.get("counters", {})
        runtime_stamps = run["runtime_stamps"]
        updates = run["updates"]
        run_stats.append({
            "run": run["label"], "runtime_no_loop_count": len(runtime_stamps),
            "runtime_first_stamp_ns": min(runtime_stamps), "runtime_last_stamp_ns": max(runtime_stamps),
            "captured_vins_odometry_count": len(run["odometry"]),
            "dynamic_update_count": len(updates),
            "dynamic_first_stamp_ns": updates[0]["stamp"], "dynamic_last_stamp_ns": updates[-1]["stamp"],
            "initialization_finish_count": len(run["logs"]["initialization_finish"]),
            "failure_detection_count": len(run["logs"]["failure_detection"]),
            "system_reboot_count": len(run["logs"]["system_reboot"]),
            "internal_reboot_event_count": len(run["events"]),
            "bag_done": int("Done." in (run["root"] / "rosbag.log").read_text(errors="replace")),
            "all_process_exit_codes_zero": int(all(code == 0 for code in run["exits"].values())),
            "terminate_called_count": len(run["logs"]["terminate_called"]),
            "segmentation_fault_count": len(run["logs"]["segmentation_fault"]),
            "traceback_count": len(run["logs"]["traceback"]),
        })
        for event in run["events"]:
            reboot_rows.append({"run": run["label"], **event})
        initialization = summary["initialization"]
        d_rows.append({"run": run["label"], "scale": initialization["scale"],
                       "yaw_deg": initialization["yaw_deg"],
                       "translation_x": initialization["translation"][0],
                       "translation_y": initialization["translation"][1],
                       "rank": initialization["rank"], "rmse_m": initialization["rmse_m"],
                       "median_error_m": initialization["median_error_m"],
                       "maximum_error_m": initialization["maximum_error_m"],
                       "initialization_stamp_ns": initialization["initialization_stamp_ns"],
                       "segment_count": len(initialization["segments"]),
                       "group_count": len(initialization["groups"])})
        reasons = Counter(item["row"]["p04_reason"] for item in updates if item["row"]["p04_attempted"] == "1")
        p04_rows.append({"run": run["label"],
                         "p04_attempt_count": counters.get("p04_attempt_count", 0),
                         "p04_success_count": counters.get("p04_success_count", 0),
                         "r02_update_count": counters.get("r02_update_count", 0),
                         "baseline_publish_count": counters.get("baseline_publish_count", 0),
                         "corrected_publish_count": counters.get("corrected_publish_count", 0),
                         "final_scale": summary["final_scale"], "final_yaw_deg": summary["final_yaw_deg"],
                         "final_translation_x": summary["final_translation"][0],
                         "final_translation_y": summary["final_translation"][1],
                         "p04_reason_counts": ";".join(f"{k}:{v}" for k, v in sorted(reasons.items()))})
        comparison_flat = {}
        flatten("", run["comparison"], comparison_flat)
        offline_rows.append({"run": run["label"], **comparison_flat})
        for process, code in sorted(run["exits"].items()):
            exit_rows.append({"run": run["label"], "process": process, "exit_code": code})

    write_csv(output / "clean_repeat_run_statistics.csv", list(run_stats[0]), run_stats)
    reboot_fields = list(reboot_rows[0]) if reboot_rows else ["run", "event_type", "reboot_sequence", "reboot_stamp_ns"]
    write_csv(output / "clean_repeat_reboot_events.csv", reboot_fields, reboot_rows)
    d_diff = {"run": "run2_minus_run1", "scale": d_rows[1]["scale"] - d_rows[0]["scale"],
              "yaw_deg": d_rows[1]["yaw_deg"] - d_rows[0]["yaw_deg"],
              "translation_x": d_rows[1]["translation_x"] - d_rows[0]["translation_x"],
              "translation_y": d_rows[1]["translation_y"] - d_rows[0]["translation_y"],
              "rank": "", "rmse_m": d_rows[1]["rmse_m"] - d_rows[0]["rmse_m"],
              "median_error_m": d_rows[1]["median_error_m"] - d_rows[0]["median_error_m"],
              "maximum_error_m": d_rows[1]["maximum_error_m"] - d_rows[0]["maximum_error_m"],
              "initialization_stamp_ns": "", "segment_count": "", "group_count": ""}
    write_csv(output / "clean_repeat_d_initialization_comparison.csv", list(d_rows[0]), d_rows + [d_diff])
    write_csv(output / "clean_repeat_p04_r02_comparison.csv", list(p04_rows[0]), p04_rows)
    all_offline_fields = sorted(set().union(*(row.keys() for row in offline_rows)), key=lambda x: (x != "run", x))
    write_csv(output / "clean_repeat_online_offline_comparison.csv", all_offline_fields, offline_rows)
    write_csv(output / "clean_repeat_process_exit_status.csv", list(exit_rows[0]), exit_rows)

    segment_rows = []
    return_rows = []
    for run in runs:
        segment_rows.extend(evaluation_rows(run, stops, segment_map))
        segment_rows.append(aggregate_evaluation(run, stops, segment_map, set(range(22, 32)), "all_S22_S31"))
        return_rows.extend([row for row in evaluation_rows(run, stops, segment_map)
                            if int(row["segment_id"]) in (29, 30, 31)])
        return_rows.append(aggregate_evaluation(run, stops, segment_map, {29, 30, 31}, "return_S29_S31"))
    held_fields = sorted(set().union(*(row.keys() for row in segment_rows)),
                         key=lambda key: (["run", "scope", "segment_id", "map_x", "map_y", "sample_count"].index(key)
                                          if key in ["run", "scope", "segment_id", "map_x", "map_y", "sample_count"] else 100))
    write_csv(output / "clean_repeat_held_out_stop_statistics.csv", held_fields, segment_rows)
    return_fields = sorted(set().union(*(row.keys() for row in return_rows)),
                           key=lambda key: (["run", "scope", "segment_id", "map_x", "map_y", "sample_count"].index(key)
                                            if key in ["run", "scope", "segment_id", "map_x", "map_y", "sample_count"] else 100))
    write_csv(output / "clean_repeat_return_stop_statistics.csv", return_fields, return_rows)

    indexed = [{item["stamp"]: item for item in run["updates"]} for run in runs]
    common = sorted(set(indexed[0]) & set(indexed[1]))
    pair_rows = []
    difference_rows = []
    for stamp in common:
        first, second = indexed[0][stamp], indexed[1][stamp]
        bdiff = float(np.linalg.norm(first["baseline"] - second["baseline"]))
        cdiff = float(np.linalg.norm(first["corrected"] - second["corrected"]))
        pair_rows.append({"timestamp_ns": stamp,
                          "run1_baseline_x": first["baseline"][0], "run1_baseline_y": first["baseline"][1],
                          "run2_baseline_x": second["baseline"][0], "run2_baseline_y": second["baseline"][1],
                          "run1_corrected_x": first["corrected"][0], "run1_corrected_y": first["corrected"][1],
                          "run2_corrected_x": second["corrected"][0], "run2_corrected_y": second["corrected"][1],
                          "baseline_difference_m": bdiff, "corrected_difference_m": cdiff})
    write_csv(output / "clean_repeat_cross_run_timestamp_pairs.csv", list(pair_rows[0]), pair_rows)
    split = common[0] + int(0.6 * (common[-1] - common[0]))
    for scope, selected in (("all", pair_rows),
                            ("front_60_percent_time", [row for row in pair_rows if row["timestamp_ns"] <= split]),
                            ("back_40_percent_time", [row for row in pair_rows if row["timestamp_ns"] > split])):
        row = {"scope": scope, "exact_timestamp_count": len(selected)}
        row.update(metric_fields("baseline_difference_m", [item["baseline_difference_m"] for item in selected]))
        row.update(metric_fields("corrected_difference_m", [item["corrected_difference_m"] for item in selected]))
        difference_rows.append(row)
    write_csv(output / "clean_repeat_cross_run_map_difference.csv", list(difference_rows[0]), difference_rows)

    aggregate_rows = {row["run"]: row for row in segment_rows if row["scope"] == "all_S22_S31"}
    aggregate_return = {row["run"]: row for row in return_rows if row["scope"] == "return_S29_S31"}
    summary_yaml = {
        "scope": "two independent clean runs; stop controls are post-decision diagnostics only",
        "reference_trajectory_used": False,
        "continuous_map_ground_truth_claimed": False,
        "forced_reboot_enabled": False,
        "runs": {run["label"]: {
            "root": str(run["root"]), "bag_done": bool(run_stats[index]["bag_done"]),
            "natural_reboot_count": len(run["events"]),
            "D": d_rows[index], "P04_R02": p04_rows[index],
            "online_offline": run["comparison"],
            "held_out_S22_S31": aggregate_rows[run["label"]],
            "return_S29_S31": aggregate_return[run["label"]],
            "process_exit_codes": run["exits"],
        } for index, run in enumerate(runs)},
        "cross_run": {"exact_dynamic_timestamp_count": len(common),
                      "map_differences": difference_rows,
                      "D_differences_run2_minus_run1": d_diff},
        "inputs": {name: str(path) for name, path in paths.items()},
        "parameters": {"P_UWB_IMU": lever.tolist(), "dynamic_config": dynamic_config,
                       "anchor_yaml_keys": list(anchors.keys())},
    }
    with (output / "clean_repeat_summary.yaml").open("x") as stream:
        yaml.safe_dump(summary_yaml, stream, sort_keys=False)

    control_xy = np.asarray([group["map_xy_m"] for group in controls["control_groups"]], dtype=float)
    fig, ax = plt.subplots(figsize=(9, 7))
    for run in runs:
        base = np.asarray([item["baseline"] for item in run["updates"]])
        corr = np.asarray([item["corrected"] for item in run["updates"]])
        ax.plot(base[:, 0], base[:, 1], linewidth=1, label=f"{run['label']} baseline")
        ax.plot(corr[:, 0], corr[:, 1], linewidth=1, label=f"{run['label']} corrected")
    ax.scatter(control_xy[:, 0], control_xy[:, 1], marker="x", color="black", label="stop controls")
    ax.set_aspect("equal", adjustable="box"); ax.grid(True); ax.legend(); ax.set_xlabel("map x [m]"); ax.set_ylabel("map y [m]")
    ax.set_title("Independent clean-run dynamic map trajectories")
    fig.tight_layout(); fig.savefig(output / "clean_repeat_trajectory_xy.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    seconds = (np.asarray(common, dtype=np.int64) - common[0]) * 1e-9
    ax.plot(seconds, [row["baseline_difference_m"] for row in pair_rows], label="baseline")
    ax.plot(seconds, [row["corrected_difference_m"] for row in pair_rows], label="corrected")
    ax.grid(True); ax.legend(); ax.set_xlabel("time from first common update [s]"); ax.set_ylabel("cross-run tag XY difference [m]")
    fig.tight_layout(); fig.savefig(output / "clean_repeat_map_difference_vs_time.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(10); width = 0.19
    for run_index, label in enumerate(("run1", "run2")):
        rows = [row for row in segment_rows if row["run"] == label and row["scope"] == "segment"]
        ax.bar(x + (run_index * 2 - 1.5) * width, [row["baseline_error_m_rmse"] for row in rows], width, label=f"{label} baseline")
        ax.bar(x + (run_index * 2 - 0.5) * width, [row["corrected_error_m_rmse"] for row in rows], width, label=f"{label} corrected")
    ax.set_xticks(x); ax.set_xticklabels([f"S{i}" for i in range(22, 32)]); ax.set_ylabel("XY RMSE [m]"); ax.grid(True, axis="y"); ax.legend(ncol=2)
    fig.tight_layout(); fig.savefig(output / "clean_repeat_held_out_stop_error.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    for run in runs:
        points_t, base_e, corr_e = [], [], []
        for stop in stops:
            if int(stop["segment_id"]) not in (29, 30, 31):
                continue
            actual = np.asarray(segment_map[int(stop["segment_id"])])
            for item in run["updates"]:
                if int(stop["start_timestamp"]) <= item["stamp"] <= int(stop["end_timestamp"]):
                    points_t.append(item["stamp"] * 1e-9)
                    base_e.append(np.linalg.norm(item["baseline"] - actual))
                    corr_e.append(np.linalg.norm(item["corrected"] - actual))
        ax.plot(points_t, base_e, label=f"{run['label']} baseline")
        ax.plot(points_t, corr_e, label=f"{run['label']} corrected")
    ax.grid(True); ax.legend(); ax.set_xlabel("ROS/bag stamp [s]"); ax.set_ylabel("return-stop XY error [m]")
    fig.tight_layout(); fig.savefig(output / "clean_repeat_return_stop_error.png", dpi=180); plt.close(fig)

    print(yaml.safe_dump(summary_yaml, sort_keys=False))


if __name__ == "__main__":
    main()
