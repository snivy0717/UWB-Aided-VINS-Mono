#!/usr/bin/env python3
"""Replay captured ROS callbacks, including Estimator reboot events, through DynamicMapCore."""

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import yaml


NUMERIC_FIELDS = (
    "estimated_dp_x", "estimated_dp_y", "instant_applied_dp_x",
    "instant_applied_dp_y", "translation_update_x", "translation_update_y",
    "yaw_update_deg", "pre_update_scale", "pre_update_yaw_deg",
    "pre_update_translation_x", "pre_update_translation_y", "post_update_scale",
    "post_update_yaw_deg", "post_update_translation_x", "post_update_translation_y",
    "dynamic_baseline_body_x", "dynamic_baseline_body_y",
    "dynamic_corrected_body_x", "dynamic_corrected_body_y",
)


def parser():
    result = argparse.ArgumentParser(
        description="Recompute online dynamic-map output with captured internal reboot events.")
    result.add_argument("--online-dir", required=True, type=Path)
    result.add_argument("--config", required=True, type=Path)
    result.add_argument("--core", required=True, type=Path)
    result.add_argument("--output-dir", required=True, type=Path)
    result.add_argument("--tolerance", type=float, default=1e-9)
    return result


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load_core(path):
    spec = importlib.util.spec_from_file_location("reboot_validation_core", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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


def parse_reboot(row):
    return {
        "arrival_index": int(row["receive_index"]),
        "stamp_ns": int(row["reboot_stamp_ns"]),
        "sequence": int(row["reboot_sequence"]),
        "event_type": row["event_type"],
        "reset_reason": row["reset_reason"],
    }


def replay(core_module, config, events):
    anchors, lever, groups, stops = core_module.load_inputs(config)
    core = core_module.DynamicMapCore(config, anchors, lever, groups, stops)
    records, resets = [], []
    for kind, item in events:
        if kind == "uwb":
            core.add_uwb(item)
        elif kind == "reboot":
            before = {
                "state": core.state,
                "d_samples": sum(len(values) for values in core.control_samples.values()),
                "uwb_cache": sum(len(values) for values in core.histories.values()),
                "r02_window": len(core.window),
            }
            core.reset(item["reset_reason"], reject_uwb_through_ns=item["stamp_ns"])
            resets.append({
                "sequence": item["sequence"], "stamp_ns": item["stamp_ns"],
                "pre_state": before["state"], "post_state": core.state,
                "pre_d_samples": before["d_samples"],
                "pre_uwb_cache": before["uwb_cache"],
                "pre_r02_window": before["r02_window"],
                "post_d_samples": sum(len(values) for values in core.control_samples.values()),
                "post_uwb_cache": sum(len(values) for values in core.histories.values()),
                "post_r02_window": len(core.window),
            })
        else:
            record, _ = core.process_odometry(item)
            if record is not None:
                records.append(record)
    return core, records, resets


def difference(first, second):
    try:
        first, second = float(first), float(second)
    except (TypeError, ValueError):
        return math.nan
    if not math.isfinite(first) and not math.isfinite(second):
        return 0.0
    return abs(first - second)


def compare(online, replayed):
    left = {int(row["target_timestamp_ns"]): row for row in online}
    right = {int(row["target_timestamp_ns"]): row for row in replayed}
    rows = []
    for stamp_ns in sorted(set(left) | set(right)):
        a, b = left.get(stamp_ns), right.get(stamp_ns)
        row = {"target_timestamp_ns": stamp_ns,
               "online_present": int(a is not None), "replay_present": int(b is not None)}
        if a is not None and b is not None:
            row.update({
                "source_timestamps_match": int(
                    a["selected_source_timestamps_ns"] == b["selected_source_timestamps_ns"]),
                "responder_ids_match": int(
                    a["selected_responder_ids"] == b["selected_responder_ids"]),
                "p04_decision_match": int(int(a["p04_success"]) == int(b["p04_success"])),
                "r02_update_match": int(
                    int(a["r02_update_applied"]) == int(b["r02_update_applied"])),
            })
            for field in NUMERIC_FIELDS:
                row[field + "_abs_difference"] = difference(a[field], b[field])
        rows.append(row)
    return rows


def write_csv(path, rows):
    fields = sorted({field for row in rows for field in row})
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
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        raise ValueError("--tolerance must be finite and nonnegative")
    module = load_core(args.core.resolve())
    config = module.load_configuration(args.config.resolve())
    vins = [parse_vins(row) for row in read_csv(online_dir / "online_input_vins_odometry.csv")]
    uwb = [parse_uwb(row) for row in read_csv(online_dir / "online_input_uwb_callbacks.csv")]
    reboot_rows = read_csv(online_dir / "online_internal_reboot_events.csv")
    reboots = [parse_reboot(row) for row in reboot_rows]
    events = sorted(
        [("vins", item) for item in vins] + [("uwb", item) for item in uwb]
        + [("reboot", item) for item in reboots],
        key=lambda value: value[1]["arrival_index"])
    replay_core, replayed, replay_resets = replay(module, config, events)
    online = read_csv(online_dir / "online_dynamic_map_per_update.csv")
    comparison = compare(online, replayed)
    output_dir.mkdir(parents=True)
    write_csv(output_dir / "online_vs_reboot_aware_replay.csv", comparison)
    write_csv(output_dir / "replayed_reset_state.csv", replay_resets)
    matched = [row for row in comparison if row["online_present"] and row["replay_present"]]
    numeric_fields = sorted({key for row in matched for key in row
                             if key.endswith("_abs_difference")})
    maximum = {
        field: max((row[field] for row in matched if math.isfinite(row.get(field, math.nan))),
                   default=math.nan)
        for field in numeric_fields
    }
    reboot_stamp = max((item["stamp_ns"] for item in reboots), default=None)
    post_reboot_online = sum(
        int(row["target_timestamp_ns"]) > reboot_stamp for row in online) if reboot_stamp else 0
    summary = {
        "online_dir": str(online_dir), "config": str(args.config.resolve()),
        "reboot_event_count": len(reboots),
        "reboot_events": reboots, "replayed_resets": replay_resets,
        "online_update_count": len(online), "replayed_update_count": len(replayed),
        "matched_update_count": len(matched),
        "missing_update_count": sum(row["online_present"] != row["replay_present"]
                                    for row in comparison),
        "source_timestamp_match_count": sum(row.get("source_timestamps_match", 0)
                                             for row in matched),
        "responder_id_match_count": sum(row.get("responder_ids_match", 0)
                                         for row in matched),
        "p04_decision_match_count": sum(row.get("p04_decision_match", 0)
                                         for row in matched),
        "r02_update_match_count": sum(row.get("r02_update_match", 0) for row in matched),
        "maximum_numeric_differences": maximum,
        "numeric_tolerance": args.tolerance,
        "all_numeric_differences_within_tolerance": all(
            not math.isfinite(value) or value <= args.tolerance for value in maximum.values()),
        "online_output_after_last_reboot_count": post_reboot_online,
        "final_replayed_state": replay_core.state,
        "reference_or_ground_truth_used": False,
    }
    with (output_dir / "reboot_aware_comparison_summary.yaml").open("w") as stream:
        yaml.safe_dump(summary, stream, sort_keys=False)
    print(yaml.safe_dump(summary, sort_keys=False))


if __name__ == "__main__":
    main()
