#!/usr/bin/env python3
"""Summarize one text3 online dynamic-map run using held-out stop controls."""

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


def args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--bag", required=True)
    parser.add_argument("--stops", required=True)
    parser.add_argument("--controls", required=True)
    parser.add_argument("--anchors", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, fields, data):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(data)


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def metrics(values):
    values = np.asarray(values, dtype=float)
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


def rotation(q):
    q = np.asarray(q, dtype=float); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.asarray([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                       [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                       [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def main():
    options = args()
    run = Path(options.run_dir).resolve()
    inputs = {name: Path(value).resolve() for name, value in
              (("bag", options.bag), ("stops", options.stops),
               ("controls", options.controls), ("anchors", options.anchors))}
    output = Path(options.output_dir).resolve()
    if not run.is_dir() or any(not path.is_file() for path in inputs.values()):
        raise FileNotFoundError("one or more required inputs do not exist")
    output.mkdir(parents=False, exist_ok=False)
    online = run / "online_output"
    summary = yaml.safe_load((online / "online_dynamic_map_summary.yaml").read_text())
    config = yaml.safe_load((run / "uwb_dynamic_map_diagnostic_runtime.yaml").read_text())
    controls = yaml.safe_load(inputs["controls"].read_text())
    stops = {int(row["segment_id"]): row for row in rows(inputs["stops"])}
    group_map = {raw["group_id"]: raw for raw in controls["control_groups"]}
    evaluation_groups = config["evaluation_group_ids"]
    evaluation_map = {int(segment): np.asarray(group_map[group]["map_xy_m"], dtype=float)
                      for group in evaluation_groups for segment in group_map[group]["segment_ids"]}
    if set(evaluation_map) != {13, 14, 15, 16}:
        raise ValueError("text3 evaluation must be exactly S13-S16")
    if set(summary["initialization"]["segments"]) & set(evaluation_map):
        raise ValueError("held-out evaluation segment leaked into D initialization")
    lever = np.asarray(controls["P_UWB_IMU"], dtype=float)
    updates = rows(online / "online_dynamic_map_per_update.csv")
    odometry = {int(row["header_stamp_ns"]): row
                for row in rows(online / "online_input_vins_odometry.csv")}

    evaluation = []
    trajectory = []
    for row in updates:
        stamp = int(row["target_timestamp_ns"])
        odom = odometry[stamp]
        yaw = math.radians(float(row["pre_update_yaw_deg"]))
        yaw3 = np.asarray([[math.cos(yaw), -math.sin(yaw), 0],
                           [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        q = [float(odom[key]) for key in
             ("orientation_w", "orientation_x", "orientation_y", "orientation_z")]
        tag_offset = (yaw3 @ rotation(q) @ lever)[:2]
        baseline = np.asarray([float(row["dynamic_baseline_body_x"]),
                               float(row["dynamic_baseline_body_y"])]) + tag_offset
        corrected = np.asarray([float(row["dynamic_corrected_body_x"]),
                                float(row["dynamic_corrected_body_y"])]) + tag_offset
        trajectory.append((stamp, baseline, corrected, row))
        for segment, actual in evaluation_map.items():
            stop = stops[segment]
            if int(stop["start_timestamp"]) <= stamp <= int(stop["end_timestamp"]):
                before = float(np.linalg.norm(baseline - actual))
                after = float(np.linalg.norm(corrected - actual))
                evaluation.append({
                    "target_timestamp_ns": stamp, "segment_id": segment,
                    "map_x": float(actual[0]), "map_y": float(actual[1]),
                    "baseline_tag_map_x": baseline[0], "baseline_tag_map_y": baseline[1],
                    "corrected_tag_map_x": corrected[0], "corrected_tag_map_y": corrected[1],
                    "baseline_error_m": before, "corrected_error_m": after,
                    "improvement_m": before-after, "associated_anchor_count": row["associated_anchor_count"],
                    "selected_responder_ids": row["selected_responder_ids"],
                    "p04_success": row["p04_success"], "p04_reason": row["p04_reason"],
                    "estimated_dp_x": row["estimated_dp_x"], "estimated_dp_y": row["estimated_dp_y"],
                    "applied_dp_x": row["instant_applied_dp_x"],
                    "applied_dp_y": row["instant_applied_dp_y"],
                })
                break
    write(output / "s13_s16_evaluation_per_update.csv", evaluation[0].keys(), evaluation)

    stat_rows = []
    for segment in sorted(evaluation_map):
        selected = [row for row in evaluation if row["segment_id"] == segment]
        before = [row["baseline_error_m"] for row in selected]
        after = [row["corrected_error_m"] for row in selected]
        improvement = np.asarray(before)-np.asarray(after)
        item = {"scope": f"S{segment}", "segment_id": segment,
                "sample_count": len(selected), "map_x": float(evaluation_map[segment][0]),
                "map_y": float(evaluation_map[segment][1])}
        for prefix, values in (("baseline", before), ("corrected", after),
                               ("improvement", improvement)):
            item.update({f"{prefix}_{key}": value for key, value in metrics(values).items()})
        item.update({"better_count": int(np.sum(improvement > 0)),
                     "better_fraction": float(np.mean(improvement > 0)),
                     "worse_count": int(np.sum(improvement < 0)),
                     "worse_fraction": float(np.mean(improvement < 0)),
                     "worse_over_0_25_count": int(np.sum(improvement < -0.25)),
                     "worse_over_0_50_count": int(np.sum(improvement < -0.50)),
                     "worse_over_1_00_count": int(np.sum(improvement < -1.00))})
        stat_rows.append(item)
    before = np.asarray([row["baseline_error_m"] for row in evaluation])
    after = np.asarray([row["corrected_error_m"] for row in evaluation])
    improvement = before-after
    aggregate = {"scope": "all_S13_S16", "segment_id": "", "sample_count": len(evaluation),
                 "map_x": "", "map_y": ""}
    for prefix, values in (("baseline", before), ("corrected", after),
                           ("improvement", improvement)):
        aggregate.update({f"{prefix}_{key}": value for key, value in metrics(values).items()})
    aggregate.update({"better_count": int(np.sum(improvement > 0)),
                      "better_fraction": float(np.mean(improvement > 0)),
                      "worse_count": int(np.sum(improvement < 0)),
                      "worse_fraction": float(np.mean(improvement < 0)),
                      "worse_over_0_25_count": int(np.sum(improvement < -0.25)),
                      "worse_over_0_50_count": int(np.sum(improvement < -0.50)),
                      "worse_over_1_00_count": int(np.sum(improvement < -1.00)),
                      "segment_equal_baseline_rmse_m": float(np.mean([x["baseline_rmse"] for x in stat_rows])),
                      "segment_equal_corrected_rmse_m": float(np.mean([x["corrected_rmse"] for x in stat_rows]))})
    by_location = defaultdict(list)
    for item in stat_rows:
        by_location[(float(item["map_x"]), float(item["map_y"]))].append(item)
    aggregate["location_equal_baseline_rmse_m"] = float(np.mean([
        np.mean([item["baseline_rmse"] for item in group]) for group in by_location.values()]))
    aggregate["location_equal_corrected_rmse_m"] = float(np.mean([
        np.mean([item["corrected_rmse"] for item in group]) for group in by_location.values()]))
    stat_rows.append(aggregate)
    fields = list(dict.fromkeys(key for row in stat_rows for key in row))
    write(output / "s13_s16_stop_statistics.csv", fields, stat_rows)
    write(output / "s16_return_statistics.csv", fields,
          [row for row in stat_rows if row["scope"] == "S16"])

    initialization_rows = rows(online / "online_dynamic_map_initialization_segments.csv")
    write(output / "d_initialization_statistics.csv", initialization_rows[0].keys(), initialization_rows)
    reboot_rows = rows(online / "online_internal_reboot_events.csv")
    reboot_fields = list(reboot_rows[0]) if reboot_rows else ["event_type", "reboot_sequence", "reboot_stamp_ns"]
    write(output / "reboot_events.csv", reboot_fields, reboot_rows)
    exits = []
    for line in (run / "process_exit_status.txt").read_text().splitlines():
        key, value = line.split("=", 1); exits.append({"process": key, "exit_code": int(value)})
    write(output / "process_exit_status.csv", exits[0].keys(), exits)

    manifest_paths = {**inputs, "android_config": run / "android_config_runtime.yaml",
                      "dynamic_config": run / "uwb_dynamic_map_diagnostic_runtime.yaml",
                      "runtime_no_loop": run / "runtime_output/vins_result_no_loop.csv",
                      "online_summary": online / "online_dynamic_map_summary.yaml"}
    manifest = [{"name": name, "path": str(path), "size_bytes": path.stat().st_size,
                 "sha256": sha(path)} for name, path in manifest_paths.items()]
    write(output / "input_manifest.csv", manifest[0].keys(), manifest)
    comparison = yaml.safe_load((run / "online_offline_comparison/reboot_aware_comparison_summary.yaml").read_text())
    reasons = Counter(row[3]["p04_reason"] for row in trajectory if row[3]["p04_attempted"] == "1")
    worst = min(evaluation, key=lambda row: row["improvement_m"])
    result = {
        "semantics": {"D_inputs": "G01-G07 / S6-S12 only",
                      "held_out_evaluation": "G08-G11 / S13-S16 only after online decisions",
                      "continuous_ground_truth_available": False},
        "inputs": {name: str(path) for name, path in manifest_paths.items()},
        "initialization": summary["initialization"],
        "initialization_sample_count": sum(int(row["sample_count"]) for row in initialization_rows),
        "p04_reason_counts": dict(reasons), "counters": summary["counters"],
        "final_transform": {"scale": summary["final_scale"], "yaw_deg": summary["final_yaw_deg"],
                            "translation": summary["final_translation"]},
        "held_out_evaluation": {"overall": aggregate, "per_segment": stat_rows[:-1],
                                "worst_degradation": worst,
                                "S12_and_S16_same_map_point_but_separate_roles": True},
        "online_offline_comparison": comparison,
        "reboot_event_count": len(reboot_rows), "process_exit_codes": exits,
        "output_files": {
            "input_manifest.csv": "input paths, sizes and SHA-256",
            "d_initialization_statistics.csv": "S6-S12 D samples",
            "s13_s16_evaluation_per_update.csv": "held-out post-decision XY errors",
            "s13_s16_stop_statistics.csv": "per-stop and aggregate held-out errors",
            "s16_return_statistics.csv": "held-out return stop error",
            "reboot_events.csv": "captured internal reboot events",
            "process_exit_status.csv": "exact process exit codes",
            "trajectory_baseline_corrected.png": "map-frame online output trajectories",
            "held_out_stop_error.png": "S13-S16 baseline/corrected RMSE",
            "dp_vs_actual_improvement.png": "applied dP versus held-out improvement",
            "map_transform_vs_time.png": "R02 transform evolution",
        },
    }
    result = yaml_plain(result)
    with (output / "validation_summary.yaml").open("x") as stream:
        yaml.safe_dump(result, stream, sort_keys=False)

    base = np.asarray([x[1] for x in trajectory]); corr = np.asarray([x[2] for x in trajectory])
    fig, ax = plt.subplots(figsize=(9, 7)); ax.plot(base[:,0],base[:,1],label="baseline")
    ax.plot(corr[:,0],corr[:,1],label="corrected")
    ax.scatter([v[0] for v in evaluation_map.values()], [v[1] for v in evaluation_map.values()],
               marker="x", color="black", label="held-out stops")
    ax.set_aspect("equal", adjustable="box"); ax.grid(True); ax.legend(); fig.tight_layout()
    fig.savefig(output / "trajectory_baseline_corrected.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,5)); x=np.arange(4)
    ax.bar(x-.18,[r["baseline_rmse"] for r in stat_rows[:-1]],.36,label="baseline")
    ax.bar(x+.18,[r["corrected_rmse"] for r in stat_rows[:-1]],.36,label="corrected")
    ax.set_xticks(x); ax.set_xticklabels(["S13","S14","S15","S16"]); ax.grid(True,axis="y"); ax.legend()
    fig.tight_layout(); fig.savefig(output / "held_out_stop_error.png",dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,5)); ax.scatter([math.hypot(float(r["applied_dp_x"]),float(r["applied_dp_y"])) for r in evaluation], improvement,s=7,alpha=.5)
    ax.axhline(0,color="black"); ax.grid(True); fig.tight_layout(); fig.savefig(output / "dp_vs_actual_improvement.png",dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,5)); t=np.asarray([x[0] for x in trajectory]); sec=(t-t[0])*1e-9
    ax.plot(sec,[float(x[3]["post_update_yaw_deg"]) for x in trajectory],label="yaw")
    ax2=ax.twinx(); ax2.plot(sec,[float(x[3]["post_update_translation_x"]) for x in trajectory],label="tx",color="tab:orange")
    ax2.plot(sec,[float(x[3]["post_update_translation_y"]) for x in trajectory],label="ty",color="tab:green")
    ax.grid(True); fig.tight_layout(); fig.savefig(output / "map_transform_vs_time.png",dpi=180); plt.close(fig)
    print(yaml.safe_dump(result, sort_keys=False))


if __name__ == "__main__":
    main()
