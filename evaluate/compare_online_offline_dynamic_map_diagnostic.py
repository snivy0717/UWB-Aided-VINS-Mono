#!/usr/bin/env python3
"""Replay captured online callbacks through the live node's pure computation core."""

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import yaml


def load_core_module(path):
    spec = importlib.util.spec_from_file_location("uwb_dynamic_map_core_shared", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parser():
    result = argparse.ArgumentParser(
        description="Compare online dynamic-map records with actual-order and ideal-time replay.")
    result.add_argument("--online-dir", required=True, type=Path)
    result.add_argument("--config", required=True, type=Path)
    result.add_argument("--core", required=True, type=Path)
    result.add_argument("--output-dir", required=True, type=Path)
    return result


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def parse_vins(row):
    return {
        "arrival_index": int(row["arrival_index"]),
        "stamp_ns": int(row["header_stamp_ns"]),
        "position": np.asarray([float(row[f"position_{axis}"]) for axis in "xyz"]),
        "quaternion": np.asarray([float(row[f"orientation_{axis}"])
                                  for axis in ("w", "x", "y", "z")]),
        "linear_velocity": np.asarray([float(row[f"linear_velocity_{axis}"])
                                       for axis in "xyz"]),
        "angular_velocity": np.asarray([float(row[f"angular_velocity_{axis}"])
                                        for axis in "xyz"]),
    }


def parse_uwb(row):
    return {
        "arrival_index": int(row["arrival_index"]),
        "stamp_ns": int(row["header_stamp_ns"]),
        "requester_id": int(row["requester_id"]),
        "responder_id": int(row["responder_id"]),
        "range_status": int(row["range_status"]),
        "measured_range_m": float(row["precision_range_m"]),
    }


def replay(core_module, config, events):
    anchors, lever, groups, stops = core_module.load_inputs(config)
    core = core_module.DynamicMapCore(config, anchors, lever, groups, stops)
    records = []
    for event_type, item in events:
        if event_type == "uwb":
            core.add_uwb(item)
        else:
            record, _ = core.process_odometry(item)
            if record is not None:
                records.append(record)
    return core, records


def float_difference(first, second):
    try:
        first, second = float(first), float(second)
    except (TypeError, ValueError):
        return math.nan
    if not math.isfinite(first) and not math.isfinite(second):
        return 0.0
    return abs(first - second)


def compare_rows(online, replayed):
    online_by_stamp = {int(row["target_timestamp_ns"]): row for row in online}
    replay_by_stamp = {int(row["target_timestamp_ns"]): row for row in replayed}
    fields = (
        "estimated_dp_x", "estimated_dp_y", "instant_applied_dp_x",
        "instant_applied_dp_y", "translation_update_x", "translation_update_y",
        "yaw_update_deg", "pre_update_scale", "pre_update_yaw_deg",
        "pre_update_translation_x", "pre_update_translation_y", "post_update_scale",
        "post_update_yaw_deg", "post_update_translation_x", "post_update_translation_y",
        "dynamic_baseline_body_x", "dynamic_baseline_body_y",
        "dynamic_corrected_body_x", "dynamic_corrected_body_y",
    )
    rows = []
    for stamp in sorted(set(online_by_stamp) | set(replay_by_stamp)):
        left, right = online_by_stamp.get(stamp), replay_by_stamp.get(stamp)
        row = {
            "target_timestamp_ns": stamp,
            "online_present": int(left is not None), "replay_present": int(right is not None),
        }
        if left is not None and right is not None:
            row.update({
                "source_timestamps_match": int(
                    left["selected_source_timestamps_ns"]
                    == right["selected_source_timestamps_ns"]),
                "responder_ids_match": int(
                    left["selected_responder_ids"] == right["selected_responder_ids"]),
                "p04_decision_match": int(
                    int(left["p04_success"]) == int(right["p04_success"])),
                "r02_update_match": int(
                    int(left["r02_update_applied"]) == int(right["r02_update_applied"])),
            })
            for field in fields:
                row[field + "_abs_difference"] = float_difference(left[field], right[field])
        rows.append(row)
    return rows


def summarize(rows):
    matched = [row for row in rows if row["online_present"] and row["replay_present"]]
    difference_fields = sorted({key for row in matched for key in row
                                if key.endswith("_abs_difference")})
    return {
        "online_update_count": sum(row["online_present"] for row in rows),
        "replay_update_count": sum(row["replay_present"] for row in rows),
        "matched_update_count": len(matched),
        "input_message_missing_count": sum(
            row["online_present"] != row["replay_present"] for row in rows),
        "source_timestamp_match_count": sum(row.get("source_timestamps_match", 0)
                                            for row in matched),
        "responder_id_match_count": sum(row.get("responder_ids_match", 0)
                                        for row in matched),
        "p04_decision_match_count": sum(row.get("p04_decision_match", 0)
                                        for row in matched),
        "r02_update_match_count": sum(row.get("r02_update_match", 0) for row in matched),
        "maximum_numeric_differences": {
            field: max((row.get(field, math.nan) for row in matched
                        if math.isfinite(row.get(field, math.nan))), default=math.nan)
            for field in difference_fields
        },
    }


def write_csv(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parser().parse_args()
    online_dir, output_dir = args.online_dir.resolve(), args.output_dir.resolve()
    if not online_dir.is_dir():
        raise ValueError(f"online directory does not exist: {online_dir}")
    if output_dir.exists():
        raise ValueError(f"output directory exists; refusing overwrite: {output_dir}")
    core_module = load_core_module(args.core.resolve())
    config = core_module.load_configuration(args.config.resolve())
    vins_rows = read_csv(online_dir / "online_input_vins_odometry.csv")
    uwb_rows = read_csv(online_dir / "online_input_uwb_callbacks.csv")
    online_rows = read_csv(online_dir / "online_dynamic_map_per_update.csv")
    vins = [parse_vins(row) for row in vins_rows]
    uwb = [parse_uwb(row) for row in uwb_rows]
    actual_events = sorted(
        [("vins", item) for item in vins] + [("uwb", item) for item in uwb],
        key=lambda pair: pair[1]["arrival_index"])
    ideal_events = sorted(
        actual_events,
        key=lambda pair: (pair[1]["stamp_ns"], 0 if pair[0] == "uwb" else 1,
                          pair[1]["arrival_index"]))
    actual_core, actual_records = replay(core_module, config, actual_events)
    ideal_core, ideal_records = replay(core_module, config, ideal_events)
    actual_comparison = compare_rows(online_rows, actual_records)
    ideal_comparison = compare_rows(online_rows, ideal_records)
    output_dir.mkdir(parents=True)
    write_csv(output_dir / "online_vs_actual_callback_replay.csv", actual_comparison)
    write_csv(output_dir / "online_vs_ideal_time_replay.csv", ideal_comparison)
    actual_summary, ideal_summary = summarize(actual_comparison), summarize(ideal_comparison)
    online_summary = yaml.safe_load(
        (online_dir / "online_dynamic_map_summary.yaml").read_text())
    actual_d = actual_core.summary().get("initialization")
    online_d = online_summary.get("initialization")
    d_differences = {}
    if actual_d and online_d:
        for key in ("scale", "yaw_deg", "rmse_m"):
            d_differences[key] = abs(float(actual_d[key]) - float(online_d[key]))
        d_differences["translation_norm_m"] = float(np.linalg.norm(
            np.asarray(actual_d["translation"]) - np.asarray(online_d["translation"])))
    summary = {
        "online_dir": str(online_dir), "config": str(args.config.resolve()),
        "actual_callback_order": actual_summary,
        "ideal_message_time_order": ideal_summary,
        "online_vs_actual_d_initialization_differences": d_differences,
        "callback_order_changed_event_count": sum(
            (first[0], first[1]["arrival_index"])
            != (second[0], second[1]["arrival_index"])
            for first, second in zip(actual_events, ideal_events)),
        "interpretation": {
            "actual_callback_replay": "shared computation logic using captured ROS arrival order",
            "ideal_time_replay": "same captured messages ordered causally by message timestamp",
            "online_data_overwritten": False,
        },
    }
    with (output_dir / "online_offline_comparison_summary.yaml").open("w") as stream:
        yaml.safe_dump(summary, stream, sort_keys=False)
    print(yaml.safe_dump(summary, sort_keys=False))


if __name__ == "__main__":
    main()
