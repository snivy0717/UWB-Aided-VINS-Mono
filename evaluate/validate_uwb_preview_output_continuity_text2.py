#!/usr/bin/env python3
"""Replay a causal output-only continuity policy from a saved text2 run."""

import argparse
import csv
import hashlib
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


REQUIRED_DIAGNOSTIC_COLUMNS = {
    "target_timestamp_ns", "generation", "dp_vins_x", "dp_vins_y",
    "accepted", "reason", "baseline_x", "baseline_y", "baseline_z",
    "preview_x", "preview_y", "preview_z",
}
REQUIRED_REPLAY_COLUMNS = REQUIRED_DIAGNOSTIC_COLUMNS | {
    "strategy_a_x", "strategy_a_y", "strategy_a_dp_x", "strategy_a_dp_y",
}
REQUIRED_STOP_COLUMNS = {"segment_id", "start_timestamp", "end_timestamp"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def native(value):
    if isinstance(value, dict):
        return {str(key): native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(item) for item in value]
    if isinstance(value, np.ndarray):
        return native(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def read_scalar_config(path, key):
    pattern = re.compile(r"^\s*{}\s*:\s*([-+0-9.eE]+)\s*(?:#.*)?$".format(re.escape(key)))
    matches = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match:
            matches.append(float(match.group(1)))
    if len(matches) != 1:
        raise ValueError("expected exactly one scalar '{}' in {}, found {}".format(
            key, path, len(matches)))
    return matches[0]


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(rows[0]) if rows else ["status", "reason"]
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows or [{"status": "not_applicable", "reason": "no_records"}])


def finite_stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {name: None for name in ("count", "mean", "median", "p90", "p95", "maximum")}
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "maximum": float(np.max(values)),
    }


def limit_vector_change(previous, target, maximum_change):
    previous = np.asarray(previous, dtype=float)
    target = np.asarray(target, dtype=float)
    delta = target - previous
    distance = float(np.linalg.norm(delta))
    if distance <= maximum_change or distance == 0.0:
        return target.copy(), False
    return previous + delta * (maximum_change / distance), True


def derive_parameters(frame, stops, initialization_segment_ids, max_age_s,
                      adjacent_change_reference_m):
    intervals = []
    for row in stops.itertuples():
        if int(row.segment_id) in initialization_segment_ids:
            intervals.append((int(row.start_timestamp), int(row.end_timestamp)))
    timestamps = np.asarray([
        int(stamp) for stamp in frame.target_timestamp_ns
        if any(start <= int(stamp) <= end for start, end in intervals)
    ], dtype=np.int64)
    if len(timestamps) < 2:
        raise ValueError("initialization segments do not contain enough saved VINS updates")
    dt = np.diff(timestamps) / 1e9
    nominal_dt_s = float(np.median(dt))
    if not math.isfinite(nominal_dt_s) or nominal_dt_s <= 0.0:
        raise ValueError("invalid initialization timestamp cadence")
    return {
        "hold_timeout_s": float(max_age_s),
        "nominal_frame_interval_s": nominal_dt_s,
        "max_output_dp_rate_mps": float(adjacent_change_reference_m / nominal_dt_s),
        "adjacent_change_reference_m": float(adjacent_change_reference_m),
        "initialization_frame_count": int(len(timestamps)),
        "initialization_accepted_correction_count": int(frame.loc[
            frame.target_timestamp_ns.isin(timestamps), "accepted"].sum()),
    }


def replay_continuous_output(frame, transform_events, reboot_stamps,
                             hold_timeout_s, max_output_dp_rate_mps):
    events = sorted(transform_events, key=lambda item: (int(item["header_stamp_ns"]),
                                                        float(item["receive_time_s"])))
    reboot_stamps = sorted(int(value) for value in reboot_stamps)
    output = []
    states = []
    hold_ages = []
    solution_ages = []
    rate_limited_flags = []
    current = np.zeros(2)
    last_accepted = None
    last_accepted_stamp = None
    previous_stamp = None
    valid = False
    generation = None
    event_index = 0
    reboot_index = 0
    for row in frame.itertuples():
        stamp = int(row.target_timestamp_ns)
        force_clear = False
        clear_reason = ""
        while reboot_index < len(reboot_stamps) and reboot_stamps[reboot_index] <= stamp:
            if previous_stamp is None or reboot_stamps[reboot_index] > previous_stamp:
                force_clear = True
                clear_reason = "reboot"
            reboot_index += 1
        while event_index < len(events) and int(events[event_index]["header_stamp_ns"]) <= stamp:
            event = events[event_index]
            new_valid = bool(int(event["valid"])) and bool(int(event["frozen"]))
            new_generation = int(event["generation"])
            if not new_valid:
                force_clear = True
                clear_reason = "d_invalid"
            elif generation is not None and new_generation != generation:
                force_clear = True
                clear_reason = "generation_changed"
            valid = new_valid
            generation = new_generation
            event_index += 1
        if force_clear:
            current = np.zeros(2)
            last_accepted = None
            last_accepted_stamp = None
        dt_s = 0.0 if previous_stamp is None else (stamp - previous_stamp) / 1e9
        if dt_s < 0.0:
            raise ValueError("diagnostic timestamps are not sorted")
        if force_clear or not valid or int(row.generation) != generation:
            current = np.zeros(2)
            last_accepted = None
            last_accepted_stamp = None
            state = "cleared_" + (clear_reason or "invalid_d")
            rate_limited = False
            hold_age = math.nan
            solution_age = math.nan
        else:
            if int(row.accepted) == 1:
                last_accepted = np.array([row.dp_vins_x, row.dp_vins_y], dtype=float)
                last_accepted_stamp = stamp
                target = last_accepted
                state = "accepted_rate_limited"
                hold_age = 0.0
            elif last_accepted is not None and (stamp - last_accepted_stamp) / 1e9 <= hold_timeout_s:
                target = last_accepted
                state = "holding_rejected"
                hold_age = (stamp - last_accepted_stamp) / 1e9
            else:
                target = np.zeros(2)
                state = "smooth_exit" if np.linalg.norm(current) > 1e-12 else "baseline_zero"
                hold_age = math.nan
            current, rate_limited = limit_vector_change(
                current, target, max(0.0, max_output_dp_rate_mps * dt_s))
            solution_age = (math.nan if last_accepted_stamp is None else
                            (stamp - last_accepted_stamp) / 1e9)
            if state == "smooth_exit" and np.linalg.norm(current) <= 1e-12:
                state = "baseline_zero"
        output.append(current.copy())
        states.append(state)
        hold_ages.append(hold_age)
        solution_ages.append(solution_age)
        rate_limited_flags.append(int(rate_limited))
        previous_stamp = stamp
    return np.asarray(output), states, hold_ages, solution_ages, rate_limited_flags


def quaternion_rotate(quaternion, vector):
    quaternion = np.asarray(quaternion, dtype=float)
    vector = np.asarray(vector, dtype=float)
    q_vector = quaternion[:3]
    return vector + 2.0 * np.cross(q_vector,
                                   np.cross(q_vector, vector) + quaternion[3] * vector)


def build_breaks(frame, transform_events, reboot_stamps, gap_threshold_s):
    event_stamps = {
        int(event["header_stamp_ns"]) for event in transform_events
        if int(event["header_stamp_ns"]) > 0
    }
    reboot_stamps = set(int(value) for value in reboot_stamps)
    breaks = np.zeros(len(frame), dtype=bool)
    breaks[0] = True
    timestamps = frame.target_timestamp_ns.astype(np.int64).to_numpy()
    for index in range(1, len(frame)):
        lo, hi = int(timestamps[index - 1]), int(timestamps[index])
        if (hi - lo) / 1e9 > gap_threshold_s:
            breaks[index] = True
        if any(lo < stamp <= hi for stamp in reboot_stamps | event_stamps):
            breaks[index] = True
        if int(frame.generation.iloc[index]) != int(frame.generation.iloc[index - 1]):
            breaks[index] = True
    return breaks


def plot_broken(axis, frame, x_column, y_column, breaks, **kwargs):
    segment = np.cumsum(breaks)
    first = True
    for value in np.unique(segment):
        mask = segment == value
        local = dict(kwargs)
        if not first:
            local.pop("label", None)
        axis.plot(frame.loc[mask, x_column], frame.loc[mask, y_column], **local)
        first = False


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latest-past-run", type=Path, required=True)
    parser.add_argument("--previous-replay", type=Path, required=True)
    parser.add_argument("--stops", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError("output directory already exists: {}".format(args.output_dir))
    args.output_dir.mkdir(parents=True)
    run = args.latest_past_run
    diagnostic_path = run / "runtime_output/uwb_internal_correction_diagnostic.csv"
    replay_path = args.previous_replay / "per_frame_replay.csv"
    consistency_path = run / "summary/baseline_consistency.csv"
    d_events_path = run / "summary/map_transform_events.csv"
    reboot_path = run / "dynamic_output/online_internal_reboot_events.csv"
    dynamic_summary_path = run / "dynamic_output/online_dynamic_map_summary.yaml"
    android_config_path = run / "runtime_config/android_config_runtime.yaml"
    uwb_config_path = run / "runtime_config/uwb_calib_runtime.yaml"

    frame = pd.read_csv(replay_path).sort_values("target_timestamp_ns").reset_index(drop=True)
    diagnostic = pd.read_csv(diagnostic_path).sort_values("target_timestamp_ns").reset_index(drop=True)
    consistency = pd.read_csv(consistency_path).set_index("timestamp_ns")
    stops = pd.read_csv(args.stops)
    transform_events = pd.read_csv(d_events_path).to_dict("records")
    reboot_stamps = pd.read_csv(reboot_path).reboot_stamp_ns.astype(np.int64).tolist()
    dynamic_summary = yaml.safe_load(dynamic_summary_path.read_text(encoding="utf-8"))
    controls = yaml.safe_load(args.controls.read_text(encoding="utf-8"))
    if not REQUIRED_REPLAY_COLUMNS <= set(frame.columns):
        raise ValueError("previous replay is missing required columns: {}".format(
            sorted(REQUIRED_REPLAY_COLUMNS - set(frame.columns))))
    if not REQUIRED_DIAGNOSTIC_COLUMNS <= set(diagnostic.columns):
        raise ValueError("diagnostic CSV is missing required columns")
    if not REQUIRED_STOP_COLUMNS <= set(stops.columns):
        raise ValueError("stop CSV is missing required columns")
    if not np.array_equal(frame.target_timestamp_ns, diagnostic.target_timestamp_ns):
        raise ValueError("previous replay and diagnostic timestamps differ")
    original_error = np.hypot(frame.strategy_a_x - diagnostic.preview_x,
                              frame.strategy_a_y - diagnostic.preview_y)
    if float(original_error.max()) > 2e-9:
        raise ValueError("strategy A does not reproduce the saved preview")

    initialization_groups = set(dynamic_summary["initialization_group_ids"])
    evaluation_groups = set(dynamic_summary["evaluation_group_ids"])
    groups = {item["group_id"]: item for item in controls["control_groups"]}
    if initialization_groups & evaluation_groups:
        raise ValueError("initialization and evaluation groups overlap")
    initialization_segments = {
        int(segment) for group_id in initialization_groups for segment in groups[group_id]["segment_ids"]
    }
    parameters = derive_parameters(
        frame, stops, initialization_segments,
        read_scalar_config(android_config_path, "uwb_time_association_max_age_s"),
        read_scalar_config(uwb_config_path, "max_adjacent_dp_change_m"))
    continuous_dp, output_states, hold_ages, solution_ages, rate_flags = replay_continuous_output(
        frame, transform_events, reboot_stamps,
        parameters["hold_timeout_s"], parameters["max_output_dp_rate_mps"])
    frame["continuous_dp_vins_x"] = continuous_dp[:, 0]
    frame["continuous_dp_vins_y"] = continuous_dp[:, 1]
    frame["continuous_preview_x"] = frame.baseline_x + continuous_dp[:, 0]
    frame["continuous_preview_y"] = frame.baseline_y + continuous_dp[:, 1]
    frame["continuous_preview_z"] = frame.baseline_z
    frame["continuous_output_state"] = output_states
    frame["continuous_hold_age_s"] = hold_ages
    frame["continuous_solution_age_s"] = solution_ages
    frame["continuous_rate_limited"] = rate_flags
    frame.to_csv(args.output_dir / "per_frame_continuous_preview.csv", index=False)

    gap_threshold_s = 3.0 * parameters["nominal_frame_interval_s"]
    breaks = build_breaks(frame, transform_events, reboot_stamps, gap_threshold_s)
    boundary_rows = []
    raw_dp = frame[["strategy_a_dp_x", "strategy_a_dp_y"]].to_numpy(float)
    for index in range(1, len(frame)):
        timestamp = int(frame.target_timestamp_ns.iloc[index])
        previous_timestamp = int(frame.target_timestamp_ns.iloc[index - 1])
        boundary_rows.append({
            "previous_timestamp_ns": previous_timestamp,
            "timestamp_ns": timestamp,
            "dt_s": (timestamp - previous_timestamp) / 1e9,
            "plot_break": int(breaks[index]),
            "baseline_position_change_m": float(np.linalg.norm(
                frame.loc[index, ["baseline_x", "baseline_y"]].to_numpy(float) -
                frame.loc[index - 1, ["baseline_x", "baseline_y"]].to_numpy(float))),
            "original_dp_change_m": float(np.linalg.norm(raw_dp[index] - raw_dp[index - 1])),
            "continuous_dp_change_m": float(np.linalg.norm(continuous_dp[index] - continuous_dp[index - 1])),
            "original_position_change_m": float(np.linalg.norm(
                frame.loc[index, ["strategy_a_x", "strategy_a_y"]].to_numpy(float) -
                frame.loc[index - 1, ["strategy_a_x", "strategy_a_y"]].to_numpy(float))),
            "continuous_position_change_m": float(np.linalg.norm(
                frame.loc[index, ["continuous_preview_x", "continuous_preview_y"]].to_numpy(float) -
                frame.loc[index - 1, ["continuous_preview_x", "continuous_preview_y"]].to_numpy(float))),
        })
    boundaries = pd.DataFrame(boundary_rows)
    boundaries.to_csv(args.output_dir / "boundary_continuity_comparison.csv", index=False)

    valid_boundaries = boundaries[boundaries.plot_break == 0]
    first_frozen_timestamp = min(
        int(event["header_stamp_ns"]) for event in transform_events
        if int(event["valid"]) and int(event["frozen"]))
    post_frozen_boundaries = valid_boundaries[
        valid_boundaries.timestamp_ns >= first_frozen_timestamp]
    baseline_change = valid_boundaries.baseline_position_change_m.to_numpy(float)
    post_frozen_baseline_change = post_frozen_boundaries.baseline_position_change_m.to_numpy(float)
    continuity_rows = []
    for name, prefix in (("A_original", "original"), ("C_rate_hold_exit", "continuous")):
        dp_change = valid_boundaries[prefix + "_dp_change_m"].to_numpy(float)
        position_change = valid_boundaries[prefix + "_position_change_m"].to_numpy(float)
        active = (np.linalg.norm(raw_dp, axis=1) > 1e-12 if prefix == "original" else
                  np.linalg.norm(continuous_dp, axis=1) > 1e-12)
        continuity_rows.append({
            "strategy": name,
            "total_frames": len(frame),
            "active_frames": int(active.sum()),
            "active_coverage": float(active.mean()),
            "active_to_zero_boundaries": int((active[:-1] & ~active[1:]).sum()),
            "zero_to_active_boundaries": int((~active[:-1] & active[1:]).sum()),
            "max_dp_change_m": float(dp_change.max()),
            "dp_change_gt_0_5_count": int((dp_change > 0.5).sum()),
            "dp_change_gt_1_count": int((dp_change > 1.0).sum()),
            "dp_change_gt_2_count": int((dp_change > 2.0).sum()),
            "max_position_change_m": float(position_change.max()),
            "position_change_gt_2_count": int((position_change > 2.0).sum()),
            "baseline_max_position_change_m": float(baseline_change.max()),
            "baseline_position_change_gt_2_count": int((baseline_change > 2.0).sum()),
            "post_frozen_baseline_max_position_change_m": float(post_frozen_baseline_change.max()),
            "post_frozen_baseline_position_change_gt_2_count": int(
                (post_frozen_baseline_change > 2.0).sum()),
        })
    write_csv(args.output_dir / "strategy_continuity_comparison.csv", continuity_rows)

    initial = dynamic_summary["initialization"]
    scale = float(initial["scale"])
    rotation = np.asarray(initial["rotation"], dtype=float)
    translation = np.asarray(initial["translation"], dtype=float)
    rotation3 = np.eye(3)
    rotation3[:2, :2] = rotation
    lever = np.asarray(controls["P_UWB_IMU"], dtype=float)
    stop_intervals = {
        int(row.segment_id): (int(row.start_timestamp), int(row.end_timestamp))
        for row in stops.itertuples()
    }

    def tag_position(stamp, body_xy):
        quaternion = consistency.loc[stamp, [
            "baseline_qx", "baseline_qy", "baseline_qz", "baseline_qw"]].to_numpy(float)
        body_map = scale * rotation.dot(np.asarray(body_xy, dtype=float)) + translation
        lever_map = rotation3.dot(quaternion_rotate(quaternion, lever))[:2]
        return body_map + lever_map

    sample_rows = []
    for group_id, group in groups.items():
        if group_id not in initialization_groups | evaluation_groups:
            continue
        role = "initialization" if group_id in initialization_groups else "evaluation"
        truth = np.asarray(group["map_xy_m"], dtype=float)
        for segment_id in group["segment_ids"]:
            start, end = stop_intervals[int(segment_id)]
            indices = np.flatnonzero((frame.target_timestamp_ns >= start) &
                                     (frame.target_timestamp_ns <= end))
            for index in indices:
                row = frame.iloc[index]
                for strategy, columns in (
                    ("A_original", ("strategy_a_x", "strategy_a_y")),
                    ("C_rate_hold_exit", ("continuous_preview_x", "continuous_preview_y")),
                ):
                    position = tag_position(int(row.target_timestamp_ns), row[list(columns)].to_numpy(float))
                    sample_rows.append({
                        "strategy": strategy, "group_id": group_id,
                        "segment_id": int(segment_id), "role": role,
                        "timestamp_ns": int(row.target_timestamp_ns),
                        "tag_error_m": float(np.linalg.norm(position - truth)),
                    })
    samples = pd.DataFrame(sample_rows)
    group_rows = []
    for (strategy, group_id, role), values in samples.groupby(["strategy", "group_id", "role"]):
        errors = values.tag_error_m.to_numpy(float)
        group_rows.append({
            "strategy": strategy, "group_id": group_id, "role": role,
            **finite_stats(errors), "rmse_m": float(np.sqrt(np.mean(errors ** 2))),
        })
    write_csv(args.output_dir / "group_stop_evaluation.csv", group_rows)
    role_rows = []
    for (strategy, role), values in samples.groupby(["strategy", "role"]):
        errors = values.tag_error_m.to_numpy(float)
        role_rows.append({
            "strategy": strategy, "role": role, "count": len(errors),
            "rmse_m": float(np.sqrt(np.mean(errors ** 2))),
            "mean_m": float(np.mean(errors)), "median_m": float(np.median(errors)),
            "maximum_m": float(np.max(errors)),
        })
    write_csv(args.output_dir / "role_stop_evaluation.csv", role_rows)

    def representative(group_id, strategy):
        positions = []
        for segment_id in groups[group_id]["segment_ids"]:
            start, end = stop_intervals[int(segment_id)]
            values = frame[(frame.target_timestamp_ns >= start) & (frame.target_timestamp_ns <= end)]
            columns = (("strategy_a_x", "strategy_a_y") if strategy == "A_original" else
                       ("continuous_preview_x", "continuous_preview_y"))
            for row in values.itertuples():
                positions.append(tag_position(int(row.target_timestamp_ns),
                                              [getattr(row, columns[0]), getattr(row, columns[1])]))
        return np.mean(positions, axis=0)

    closure_rows = []
    for initial_group in sorted(initialization_groups):
        for evaluation_group in sorted(evaluation_groups):
            if not np.allclose(groups[initial_group]["map_xy_m"],
                               groups[evaluation_group]["map_xy_m"], atol=1e-12):
                continue
            for strategy in ("A_original", "C_rate_hold_exit"):
                closure_rows.append({
                    "strategy": strategy,
                    "initialization_group_id": initial_group,
                    "evaluation_group_id": evaluation_group,
                    "closure_m": float(np.linalg.norm(
                        representative(initial_group, strategy) -
                        representative(evaluation_group, strategy))),
                })
    write_csv(args.output_dir / "closure_evaluation.csv", closure_rows)

    hold_rows = []
    holding = frame[frame.continuous_output_state == "holding_rejected"]
    for reason, values in holding.groupby("reason"):
        hold_rows.append({"reason": reason, **finite_stats(values.continuous_hold_age_s)})
    write_csv(args.output_dir / "hold_statistics.csv", hold_rows)
    state_rows = []
    for state, values in frame.groupby("continuous_output_state"):
        state_rows.append({
            "state": state, "frame_count": len(values),
            "maximum_hold_age_s": (None if not values.continuous_hold_age_s.notna().any()
                                    else float(values.continuous_hold_age_s.max())),
            "maximum_solution_age_s": (None if not values.continuous_solution_age_s.notna().any()
                                        else float(values.continuous_solution_age_s.max())),
        })
    write_csv(args.output_dir / "output_state_statistics.csv", state_rows)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    plot_broken(axes[0, 0], frame, "baseline_x", "baseline_y", breaks,
                color="tab:blue", lw=1.2, ls="--", label="saved VINS baseline")
    axes[0, 0].annotate("right-bottom anomaly is saved VINS baseline\nUWB dP = 0",
                        xy=(52, -16), xytext=(22, -25),
                        arrowprops={"arrowstyle": "->"}, fontsize=8)
    axes[0, 0].set_title("Saved baseline (segmented)")
    plot_broken(axes[0, 1], frame, "strategy_a_x", "strategy_a_y", breaks,
                color="tab:orange", lw=1.0, label="A original preview")
    axes[0, 1].set_title("A: original preview (segmented)")
    plot_broken(axes[1, 0], frame, "continuous_preview_x", "continuous_preview_y", breaks,
                color="tab:green", lw=1.0, label="C rate+hold+smooth-exit")
    axes[1, 0].set_title("C: continuous output candidate (segmented)")
    time_s = (frame.target_timestamp_ns - frame.target_timestamp_ns.iloc[0]) / 1e9
    axes[1, 1].plot(time_s, np.linalg.norm(raw_dp, axis=1), color="tab:orange", lw=0.8,
                    label="A |dP_vins|")
    axes[1, 1].plot(time_s, np.linalg.norm(continuous_dp, axis=1), color="tab:green", lw=0.8,
                    label="C |dP_vins|")
    for reboot in reboot_stamps:
        axes[1, 1].axvline((reboot - int(frame.target_timestamp_ns.iloc[0])) / 1e9,
                           color="red", ls="--", lw=0.8, label="reboot")
    for event in transform_events:
        if int(event["valid"]) and int(event["frozen"]):
            axes[1, 1].axvline(
                (int(event["header_stamp_ns"]) - int(frame.target_timestamp_ns.iloc[0])) / 1e9,
                color="purple", ls=":", lw=1.0, label="D frozen")
    for axis in axes.flat:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.2)
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.axis("equal")
        axis.set_xlabel("VINS x [m]")
        axis.set_ylabel("VINS y [m]")
    axes[1, 1].set_xlabel("time from first saved frame [s]")
    axes[1, 1].set_ylabel("correction norm [m]")
    fig.tight_layout()
    fig.savefig(args.output_dir / "segmented_continuous_preview_diagnostic.png", dpi=170)
    plt.close(fig)

    input_paths = [diagnostic_path, replay_path, consistency_path, d_events_path,
                   reboot_path, dynamic_summary_path, android_config_path,
                   uwb_config_path, args.stops, args.controls]
    write_csv(args.output_dir / "input_manifest.csv", [{
        "absolute_path": str(path.resolve()), "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    } for path in input_paths])
    write_csv(args.output_dir / "parameter_derivation.csv", [{
        **parameters,
        "hold_timeout_source": "saved runtime uwb_time_association_max_age_s",
        "rate_source": "saved 2m adjacent safety magnitude / S3-S21 median frame interval",
        "evaluation_groups_used_for_parameter_selection": 0,
    }])

    a_eval = next(row for row in role_rows if row["strategy"] == "A_original" and row["role"] == "evaluation")
    c_eval = next(row for row in role_rows if row["strategy"] == "C_rate_hold_exit" and row["role"] == "evaluation")
    a_cont = continuity_rows[0]
    c_cont = continuity_rows[1]
    summary = {
        "status": "completed",
        "policy": {
            "accepted_solution": "rate-limit current published dP_vins toward the saved accepted dP_vins",
            "short_rejection": "hold the last saved accepted dP target for hold_timeout_s",
            "after_timeout": "rate-limit current published dP_vins toward zero",
            "reset": "immediate zero on reboot, D invalid, or generation change",
            "causal": True,
        },
        "parameter_derivation": parameters,
        "parameter_selection_warning": (
            "S3-S21 contain zero accepted corrections; their timestamps determine cadence only. "
            "No S22-S31 truth was used to select parameters."),
        "strategy_a_reproduction_maximum_error_m": float(original_error.max()),
        "continuity": continuity_rows,
        "raw_accept_to_reject_boundaries": int(((frame.accepted.to_numpy()[:-1] == 1) &
                                                  (frame.accepted.to_numpy()[1:] == 0)).sum()),
        "raw_reject_to_accept_boundaries": int(((frame.accepted.to_numpy()[:-1] == 0) &
                                                  (frame.accepted.to_numpy()[1:] == 1)).sum()),
        "rate_limited_frame_count": int(frame.continuous_rate_limited.sum()),
        "maximum_actual_hold_age_s": (None if not frame.continuous_hold_age_s.notna().any()
                                       else float(frame.continuous_hold_age_s.max())),
        "maximum_nonzero_output_solution_age_s": float(frame.loc[
            np.hypot(frame.continuous_dp_vins_x, frame.continuous_dp_vins_y) > 1e-12,
            "continuous_solution_age_s"].max()),
        "output_state_statistics": state_rows,
        "role_evaluation": role_rows,
        "group_evaluation": group_rows,
        "closure": closure_rows,
        "independent_evaluation_rmse_change_m": c_eval["rmse_m"] - a_eval["rmse_m"],
        "independent_evaluation_rmse_change_fraction": c_eval["rmse_m"] / a_eval["rmse_m"] - 1.0,
        "large_dp_jump_count_reduced": c_cont["dp_change_gt_2_count"] < a_cont["dp_change_gt_2_count"],
        "independent_evaluation_not_degraded": c_eval["rmse_m"] <= a_eval["rmse_m"] + 1e-9,
        "online_integration_performed": False,
        "online_integration_reason": (
            "offline independent evaluation degraded" if c_eval["rmse_m"] > a_eval["rmse_m"] + 1e-9
            else "requires separate implementation stage"),
    }
    with (args.output_dir / "validation_summary.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(native(summary), stream, sort_keys=False, allow_unicode=True)
    print(yaml.safe_dump(native(summary), sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()
