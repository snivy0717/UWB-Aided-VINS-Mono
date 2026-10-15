#!/usr/bin/env python3
"""Cross-run validation of causal D-scheme map initialization and UWB dP."""

import argparse
import csv
import hashlib
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import evaluate_uwb_robust_dp_solver as dp_solver
import fit_vins_map_sim2_from_stop_controls as stop_fit
import validate_early_stop_map_initialization_and_uwb_dp as early


RUN_LABELS = ("replay_20260827", "rerun_20260831_161519", "rerun_20260901_095928")
D_GROUP_IDS = ("G01", "G02", "G03", "G04", "G05", "G06", "G07")
RULES = ("P03", "P04", "P04_scale_0.75", "P04_scale_0.50")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Validate D-scheme frozen Sim(2) and causal P03/P04 dP across three Replay runs."
    )
    parser.add_argument("--trajectory-replay-20260827", required=True, type=Path)
    parser.add_argument("--run-dir-replay-20260827", required=True, type=Path)
    parser.add_argument("--trajectory-rerun-20260831", required=True, type=Path)
    parser.add_argument("--run-dir-rerun-20260831", required=True, type=Path)
    parser.add_argument("--trajectory-rerun-20260901", required=True, type=Path)
    parser.add_argument("--run-dir-rerun-20260901", required=True, type=Path)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--stops", required=True, type=Path)
    parser.add_argument("--control-points", required=True, type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--tag-height-m", required=True, type=float)
    parser.add_argument("--max-age-s", required=True, type=float)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path, label):
    result = path.expanduser().resolve()
    if not result.is_file():
        raise ValueError(f"{label} does not exist: {result}")
    return result


def require_directory(path, label):
    result = path.expanduser().resolve()
    if not result.is_dir():
        raise ValueError(f"{label} does not exist: {result}")
    return result


def quaternion_angle_deg(first, second):
    first = first/np.linalg.norm(first); second = second/np.linalg.norm(second)
    return math.degrees(2*math.acos(float(np.clip(abs(np.dot(first, second)), -1, 1))))


def inspect_trajectory(path, label):
    rows, columns, bad_position, bad_quaternion, bad_velocity = [], Counter(), 0, 0, 0
    with path.open(newline="") as stream:
        raw_count = 0
        for line_number, raw in enumerate(csv.reader(stream), 1):
            raw_count += 1; columns[len(raw)] += 1
            row = raw[:-1] if len(raw) == 12 and raw[-1] == "" else raw
            if len(row) != 11:
                continue
            try:
                timestamp = int(row[0]); values = np.asarray([float(value) for value in row[1:]])
            except ValueError:
                continue
            bad_position += int(not np.all(np.isfinite(values[:3])))
            bad_quaternion += int(not np.all(np.isfinite(values[3:7])))
            bad_velocity += int(not np.all(np.isfinite(values[7:10])))
            rows.append((timestamp, values))
    if not rows:
        raise ValueError(f"{label} has no parseable rows")
    stamps = np.asarray([row[0] for row in rows], dtype=np.int64)
    values = np.asarray([row[1] for row in rows])
    intervals = np.diff(stamps)*1e-9
    positive = intervals[intervals > 0]
    median = float(np.median(positive))
    gap_indices = np.nonzero(intervals > max(0.2, 5*median))[0]
    gaps = []
    for index in gap_indices:
        gaps.append({"before_timestamp_ns": int(stamps[index]),
                     "after_timestamp_ns": int(stamps[index+1]),
                     "gap_s": float(intervals[index]),
                     "position_jump_m": float(np.linalg.norm(values[index+1, :3]-values[index, :3])),
                     "orientation_jump_deg": quaternion_angle_deg(values[index, 3:7], values[index+1, 3:7])})
    norms = np.linalg.norm(values[:, 3:7], axis=1)
    summary = {"run": label, "path": str(path), "size_bytes": path.stat().st_size,
               "sha256": sha256_file(path), "raw_line_count": raw_count,
               "parsed_line_count": len(rows),
               "column_count_distribution": ";".join(f"{key}:{value}" for key, value in sorted(columns.items())),
               "first_timestamp_ns": int(stamps[0]), "last_timestamp_ns": int(stamps[-1]),
               "duration_s": (int(stamps[-1])-int(stamps[0]))*1e-9,
               "interval_min_s": float(np.min(positive)), "interval_median_s": median,
               "interval_p95_s": float(np.percentile(positive, 95)),
               "interval_max_s": float(np.max(positive)),
               "duplicate_timestamp_count": int(np.sum(np.diff(stamps) == 0)),
               "out_of_order_timestamp_count": int(np.sum(np.diff(stamps) < 0)),
               "nonfinite_position_count": bad_position,
               "nonfinite_quaternion_count": bad_quaternion,
               "nonfinite_velocity_count": bad_velocity,
               "quaternion_norm_min": float(np.min(norms)), "quaternion_norm_max": float(np.max(norms)),
               "large_gap_count": len(gaps)}
    return summary, gaps, set(map(int, stamps))


def files_for_run(run_dir, label):
    del label
    # Runtime evidence belongs to the run directory itself.  Descending into
    # analysis/output directories would count copied summaries as ROS events.
    return sorted(path for path in run_dir.iterdir()
                  if path.is_file() and path.suffix.lower() in (".yaml", ".yml", ".log", ".txt"))


def scalar_from_yaml(data, key):
    if isinstance(data, dict):
        if key in data:
            return data[key]
        for value in data.values():
            found = scalar_from_yaml(value, key)
            if found is not None:
                return found
    return None


def inspect_runtime(run_dir, label, trajectory_path):
    files = files_for_run(run_dir, label)
    recursive_inventory = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".yaml", ".yml", ".log", ".txt"):
            continue
        relative = path.relative_to(run_dir)
        if label == "replay_20260827" and any(part.startswith("rerun_") for part in relative.parts):
            continue
        if "uwb_dp_cross_replay_validation" in relative.parts:
            continue
        recursive_inventory.append(str(path))
    yaml_files, log_files, config_values = [], [], {}
    combined = []
    for path in files:
        text = path.read_text(errors="replace")
        combined.append((path, text))
        if path.suffix.lower() in (".yaml", ".yml"):
            yaml_files.append(str(path))
        else:
            log_files.append(str(path))
    config_candidates = sorted(
        (path for path in files if path.suffix.lower() in (".yaml", ".yml")
         and "android_config" in path.name),
        key=lambda path: (path.name != "runtime_test_android_config_run.yaml", path.name))
    config_path = config_candidates[0] if config_candidates else None
    if config_path is not None:
        config_text = config_path.read_text(errors="replace")
        for key in ("output_path", "use_uwb", "uwb_external_correction_diagnostic_only",
                    "uwb_corrected_odometry_topic"):
            match = re.search(rf"^\s*{re.escape(key)}\s*:\s*(.*?)\s*$", config_text,
                              flags=re.MULTILINE)
            if match:
                raw = match.group(1).split("#", 1)[0].strip()
                try:
                    config_values[key] = yaml.safe_load(raw)
                except yaml.YAMLError as exc:
                    raise ValueError(f"cannot parse {key} in runtime config {config_path}: {exc}") from exc
    all_text = "\n".join(text for _, text in combined)
    patterns = {
        "initialization_finish_count": r"Initialization finish!",
        "failure_detection_count": r"failure detection!",
        "system_reboot_count": r"system reboot!",
        "uwb_reset_count": r"UWB.*reset|reset.*UWB",
        "bag_done_count": r"\bDone\b",
        "nan_count": r"\bnan\b",
        "inf_count": r"\binf\b",
        "segmentation_fault_count": r"segmentation fault",
        "corrected_publisher_mentions": r"uwb_corrected_odometry",
    }
    result = {"run": label, "run_dir": str(run_dir), "trajectory_path": str(trajectory_path),
              "trajectory_inside_run_dir": str(trajectory_path).startswith(str(run_dir)+"/"),
              "actual_config_path": str(config_path) if config_path is not None else "",
              "recursive_runtime_record_inventory": ";".join(recursive_inventory),
              "yaml_paths": ";".join(yaml_files), "log_and_status_paths": ";".join(log_files),
              "yaml_file_count": len(yaml_files), "log_and_status_file_count": len(log_files)}
    result.update(config_values)
    for key, pattern in patterns.items():
        result[key] = len(re.findall(pattern, all_text, flags=re.IGNORECASE))
    result["diagnostic_only_confirmed"] = (
        str(config_values.get("use_uwb")) in ("1", "True", "true")
        and str(config_values.get("uwb_external_correction_diagnostic_only")) in ("1", "True", "true")
    )
    result["explicit_original_vins_state_modification_evidence"] = bool(re.search(
        r"modified VINS state|write.*Ps\[|overwrite.*Estimator", all_text, flags=re.IGNORECASE))
    correction_matches = re.findall(
        r"UWB correction statistics:\s*requests=(\d+)\s+success=(\d+).*?published=(\d+)"
        r".*?(?:geometry_)?diagnostic_requests=(\d+)\s+"
        r"(?:geometry_)?diagnostic_success=(\d+)", all_text, flags=re.IGNORECASE)
    if correction_matches:
        (requests, success, published, diagnostic_requests,
         diagnostic_success) = correction_matches[-1]
        result.update({"corrector_requests": int(requests), "corrector_success": int(success),
                       "corrector_published": int(published),
                       "geometry_diagnostic_requests": int(diagnostic_requests),
                       "geometry_diagnostic_success": int(diagnostic_success)})
    else:
        result.update({"corrector_requests": "not_found", "corrector_success": "not_found",
                       "corrector_published": "not_found",
                       "geometry_diagnostic_requests": "not_found",
                       "geometry_diagnostic_success": "not_found"})
    rosbag_text = "\n".join(text for path, text in combined if "rosbag" in path.name.lower())
    result["bag_done_count"] = len(re.findall(r"^\s*Done\.\s*$", rosbag_text,
                                                flags=re.MULTILINE))
    result["bag_natural_completion_evidence"] = (
        "confirmed" if result["bag_done_count"] > 0
        else "unavailable_no_rosbag_log" if not rosbag_text else "not_confirmed")
    topic_check_text = "\n".join(text for path, text in combined if "topic" in path.name.lower())
    if re.search(r"Unknown topic /vins_estimator/uwb_corrected_odometry", topic_check_text):
        result["corrected_publisher_created_evidence"] = "not_created_confirmed_by_topic_check"
    else:
        result["corrected_publisher_created_evidence"] = "not_confirmed_no_topic_check_evidence"
    configured_output = str(config_values.get("output_path", ""))
    result["no_loop_generation_evidence"] = (
        "confirmed_path_inside_configured_output"
        if configured_output and str(trajectory_path).startswith(str(Path(configured_output).resolve())+"/")
        else "trajectory_present_under_run_dir_but_configured_output_differs"
        if str(trajectory_path).startswith(str(run_dir)+"/")
        else "not_confirmed")
    excerpts = []
    for path, text in combined:
        for line_number, line in enumerate(text.splitlines(), 1):
            if re.search(r"Initialization finish!|failure detection!|system reboot!|UWB.*reset|\bDone\b|terminate called|segmentation fault", line, re.I):
                excerpts.append({"run": label, "path": str(path), "line_number": line_number,
                                 "event_line": line.strip()})
    return result, excerpts


def contiguous_common_segments(common_stamps, trajectories):
    stamps = sorted(common_stamps)
    if not stamps: return []
    medians = []
    for trajectory in trajectories.values():
        intervals = np.diff(trajectory["timestamps_ns"])*1e-9
        medians.append(float(np.median(intervals[intervals > 0])))
    threshold_ns = int(max(0.2, 5*max(medians))*1e9)
    segments, start = [], stamps[0]
    for previous, current in zip(stamps, stamps[1:]):
        if current-previous > threshold_ns:
            segments.append((start, previous, previous-start)); start = current
    segments.append((start, stamps[-1], stamps[-1]-start))
    return segments


def write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields: fields.append(key)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def yaml_safe(value):
    if isinstance(value, dict): return {yaml_safe(key): yaml_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [yaml_safe(item) for item in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    return value


def fit_row(label, fit):
    return {"run": label, "scale": fit.scale,
            "yaw_deg": math.degrees(math.atan2(fit.rotation[1, 0], fit.rotation[0, 0])),
            "r00": fit.rotation[0, 0], "r01": fit.rotation[0, 1],
            "r10": fit.rotation[1, 0], "r11": fit.rotation[1, 1],
            "translation_x_m": fit.translation[0], "translation_y_m": fit.translation[1],
            "det_rotation": float(np.linalg.det(fit.rotation)), "centered_rank": fit.rank,
            "singular_values": ";".join(map(str, fit.singular_values)),
            "vins_baseline_m": fit.baseline_length_m,
            "fit_mean_m": float(np.mean(fit.errors)), "fit_median_m": float(np.median(fit.errors)),
            "fit_rmse_m": float(math.sqrt(np.mean(fit.errors*fit.errors))),
            "fit_p95_m": float(np.percentile(fit.errors, 95)), "fit_maximum_m": float(np.max(fit.errors)),
            "freeze_stamp_ns": fit.freeze_ns, "converged": fit.converged,
            "failure_reason": fit.failure_reason,
            "initialization_control_groups": ";".join(fit.group_ids),
            "initialization_segment_ids": ";".join(map(str, fit.segment_ids))}


def write_fit_yaml(path, label, fit, trajectory_hash, hashes):
    payload = {"transform_direction": "map_from_vins", "model": "Sim2",
               "scale": fit.scale if fit.converged else None,
               "rotation_matrix": fit.rotation.tolist() if fit.converged else None,
               "yaw_deg": math.degrees(math.atan2(fit.rotation[1, 0], fit.rotation[0, 0])) if fit.converged else None,
               "translation_xy_m": fit.translation.tolist() if fit.converged else None,
               "initialization_control_groups": list(fit.group_ids),
               "initialization_segment_ids": list(fit.segment_ids),
               "initialization_end_stamp_ns": fit.freeze_ns,
               "frozen_after_initialization": True, "centered_rank": fit.rank,
               "singular_values": fit.singular_values.tolist(),
               "fit_rmse_m": float(math.sqrt(np.mean(fit.errors*fit.errors))) if fit.errors.size else None,
               "converged": fit.converged, "failure_reason": fit.failure_reason,
               "trajectory_sha256": trajectory_hash, "input_hashes": hashes,
               "run_label": label}
    with path.open("w") as stream:
        yaml.safe_dump(yaml_safe(payload), stream, sort_keys=False, allow_unicode=True)


def attach_stop_evaluation(decisions, stops, segment_maps):
    rows = []
    for row in decisions:
        segment_id = early.segment_for_timestamp(row["target_stamp_ns"], stops)
        if segment_id is None or segment_id <= 21: continue
        actual = np.asarray(segment_maps[segment_id])
        baseline = np.asarray([row["baseline_tag_x"], row["baseline_tag_y"]])
        corrected = baseline+np.asarray([row["applied_dp_x_m"], row["applied_dp_y_m"]])
        item = dict(row)
        item.update({"segment_id": segment_id, "map_x": actual[0], "map_y": actual[1],
                     "location": f"{actual[0]},{actual[1]}",
                     "corrected_tag_x": corrected[0], "corrected_tag_y": corrected[1],
                     "baseline_error_x_m": baseline[0]-actual[0],
                     "baseline_error_y_m": baseline[1]-actual[1],
                     "corrected_error_x_m": corrected[0]-actual[0],
                     "corrected_error_y_m": corrected[1]-actual[1],
                     "baseline_error_m": float(np.linalg.norm(baseline-actual)),
                     "corrected_error_m": float(np.linalg.norm(corrected-actual))})
        item["improvement_m"] = item["baseline_error_m"]-item["corrected_error_m"]
        rows.append(item)
    return rows


def summarize_scopes(rows, common_start, common_end, exact_common):
    scopes = {"own_future_all": rows,
              "common_future_all": [row for row in rows if common_start <= row["target_stamp_ns"] <= common_end],
              "exact_common_timestamps": [row for row in rows if row["target_stamp_ns"] in exact_common]}
    for base_name in ("own_future", "common_future"):
        base = scopes[base_name+"_all"]
        if not base: continue
        start = min(row["target_stamp_ns"] for row in base); end = max(row["target_stamp_ns"] for row in base)
        split = start+int(0.6*(end-start))
        scopes[base_name+"_first_60_percent"] = [row for row in base if row["target_stamp_ns"] <= split]
        scopes[base_name+"_last_40_percent"] = [row for row in base if row["target_stamp_ns"] > split]
    output = []
    for scope, selected in scopes.items():
        grouped = defaultdict(list)
        for row in selected: grouped[(row["run"], row["rule"])].append(row)
        for (run, rule), group in sorted(grouped.items()):
            base = {"run": run, "rule": rule, "scope": scope}
            output.append({**base, "aggregation": "update_weighted", **early.summarize(group)})
            output.append({**base, "aggregation": "stop_segment_equal",
                           **early.equal_unit_summary(group, "segment_id")})
            output.append({**base, "aggregation": "map_location_equal",
                           **early.equal_unit_summary(group, "location")})
    return output


def common_timestamp_comparison(raw_by_run, common_stamps):
    rows, agreements = [], []
    labels = list(RUN_LABELS)
    lookups = {label: {(row["target_stamp_ns"], row["rule"]): row for row in raw_by_run[label]}
               for label in labels}
    for rule in RULES:
        decision_equal, combination_equal, usable = 0, 0, 0
        for stamp in sorted(common_stamps):
            values = [lookups[label].get((stamp, rule)) for label in labels]
            if any(value is None for value in values): continue
            usable += 1
            successes = [value["success"] for value in values]
            decision_equal += int(len(set(successes)) == 1)
            combinations = [value["solver_responder_ids"] for value in values]
            combination_equal += int(len(set(combinations)) == 1)
            baseline = [np.asarray([value["baseline_tag_x"], value["baseline_tag_y"]]) for value in values]
            corrected = [point+np.asarray([value["applied_dp_x_m"], value["applied_dp_y_m"]])
                         for point, value in zip(baseline, values)]
            pair_base, pair_corrected, pair_dp, angles = [], [], [], []
            for first in range(3):
                for second in range(first+1, 3):
                    pair_base.append(float(np.linalg.norm(baseline[first]-baseline[second])))
                    pair_corrected.append(float(np.linalg.norm(corrected[first]-corrected[second])))
                    if successes[first] and successes[second]:
                        first_dp = np.asarray([values[first]["estimated_dp_x_m"], values[first]["estimated_dp_y_m"]])
                        second_dp = np.asarray([values[second]["estimated_dp_x_m"], values[second]["estimated_dp_y_m"]])
                        pair_dp.append(float(np.linalg.norm(first_dp-second_dp)))
                        if np.linalg.norm(first_dp) > 1e-12 and np.linalg.norm(second_dp) > 1e-12:
                            angles.append(math.degrees(math.acos(float(np.clip(
                                np.dot(first_dp, second_dp)/(np.linalg.norm(first_dp)*np.linalg.norm(second_dp)), -1, 1)))))
            rows.append({"rule": rule, "target_stamp_ns": stamp,
                         "baseline_pairwise_mean_m": float(np.mean(pair_base)),
                         "corrected_pairwise_mean_m": float(np.mean(pair_corrected)),
                         "all_accept_decisions_equal": len(set(successes)) == 1,
                         "all_solver_combinations_equal": len(set(combinations)) == 1,
                         "all_three_success": all(successes),
                         "successful_dp_pairwise_mean_m": float(np.mean(pair_dp)) if pair_dp else math.nan,
                         "dp_direction_pairwise_mean_deg": float(np.mean(angles)) if angles else math.nan,
                         "support_count_range": max(value["support_count"] for value in values)
                         - min(value["support_count"] for value in values),
                         "uwb_after_residual_range_m": max(value["residual_after_rmse_m"] for value in values)
                         - min(value["residual_after_rmse_m"] for value in values)})
        agreements.append({"rule": rule, "common_timestamp_count": usable,
                           "acceptance_decision_agreement_fraction": decision_equal/usable if usable else math.nan,
                           "solver_combination_agreement_fraction": combination_equal/usable if usable else math.nan})
    return rows, agreements


def main():
    args = build_parser().parse_args()
    trajectory_paths = {
        "replay_20260827": require_file(args.trajectory_replay_20260827, "replay_20260827 trajectory"),
        "rerun_20260831_161519": require_file(args.trajectory_rerun_20260831, "rerun_20260831 trajectory"),
        "rerun_20260901_095928": require_file(args.trajectory_rerun_20260901, "rerun_20260901 trajectory"),
    }
    run_dirs = {
        "replay_20260827": require_directory(args.run_dir_replay_20260827, "replay_20260827 run directory"),
        "rerun_20260831_161519": require_directory(args.run_dir_rerun_20260831, "rerun_20260831 run directory"),
        "rerun_20260901_095928": require_directory(args.run_dir_rerun_20260901, "rerun_20260901 run directory"),
    }
    paths = {"measurements": require_file(args.measurements, "measurements"),
             "stops": require_file(args.stops, "stops"),
             "control_points": require_file(args.control_points, "control points"),
             "anchors": require_file(args.anchors, "anchors")}
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists(): raise ValueError(f"output directory exists; refusing overwrite: {output_dir}")
    if not math.isfinite(args.tag_height_m) or not math.isfinite(args.max_age_s) or args.max_age_s <= 0:
        raise ValueError("tag height must be finite and max age finite positive")
    hashes = {key: sha256_file(path) for key, path in paths.items()}
    hashes.update({"trajectory_"+label: sha256_file(path) for label, path in trajectory_paths.items()})

    integrity_rows, gap_rows, stamp_sets = [], [], {}
    trajectories, fit_trajectories = {}, {}
    for label, path in trajectory_paths.items():
        integrity, gaps, stamp_set = inspect_trajectory(path, label)
        integrity_rows.append(integrity); stamp_sets[label] = stamp_set
        for gap in gaps: gap_rows.append({"run": label, **gap})
        trajectories[label] = dp_solver.load_trajectory(path, label)
        fit_trajectories[label] = stop_fit.read_trajectory(path)

    runtime_rows, event_rows = [], []
    for label in RUN_LABELS:
        runtime, events = inspect_runtime(run_dirs[label], label, trajectory_paths[label])
        if runtime["explicit_original_vins_state_modification_evidence"]:
            raise ValueError(f"{label} contains explicit evidence of original VINS state modification")
        runtime_rows.append(runtime); event_rows.extend(events)

    common_stamps = set.intersection(*(stamp_sets[label] for label in RUN_LABELS))
    pair_rows = []
    for first_index, first in enumerate(RUN_LABELS):
        for second in RUN_LABELS[first_index+1:]:
            intersection = stamp_sets[first] & stamp_sets[second]
            pair_rows.append({"first_run": first, "second_run": second,
                              "matched_count": len(intersection),
                              "first_coverage": len(intersection)/len(stamp_sets[first]),
                              "second_coverage": len(intersection)/len(stamp_sets[second]),
                              "first_only_count": len(stamp_sets[first]-stamp_sets[second]),
                              "second_only_count": len(stamp_sets[second]-stamp_sets[first])})
    common_segments = [{"segment_index": index, "start_timestamp_ns": start,
                        "end_timestamp_ns": end, "duration_s": duration*1e-9}
                       for index, (start, end, duration) in enumerate(
                           contiguous_common_segments(common_stamps, trajectories), 1)]

    stops = stop_fit.read_stops(paths["stops"])
    lever, groups, excluded = stop_fit.read_controls(paths["control_points"])
    anchor_lever, anchors = dp_solver.load_anchors(paths["anchors"])
    if excluded != [1, 2] or not np.array_equal(lever, anchor_lever):
        raise ValueError("control and anchor lever definitions disagree")
    by_group = {group.group_id: group for group in groups}
    expected_segments = tuple(range(3, 22))
    actual_segments = tuple(segment for group_id in D_GROUP_IDS for segment in by_group[group_id].segment_ids)
    if actual_segments != expected_segments or tuple(by_group["G07"].map_xy) != (45.373, 6.346):
        raise ValueError("actual D control definition differs from required G01-G07/S3-S21")
    segment_maps = early.map_for_segment(groups)
    fair_end_ns = min(int(trajectories[label]["timestamps_ns"][-1]) for label in RUN_LABELS)
    measurement_end_ns = max(int(trajectories[label]["timestamps_ns"][-1]) for label in RUN_LABELS)

    fits, fit_rows, observation_rows = {}, [], []
    for label in RUN_LABELS:
        segments = stop_fit.extract_segments(fit_trajectories[label], stops, range(3, 32), lever)
        observations = stop_fit.combine_groups(groups, segments)
        observation_lookup = {item.group.group_id: item for item in observations}
        fit = early.fit_transform([observation_lookup[group_id] for group_id in D_GROUP_IDS],
                                  "first_noncollinear", "Sim2", stops)
        fits[label] = fit; fit_rows.append(fit_row(label, fit))
        for group_id in D_GROUP_IDS:
            item = observation_lookup[group_id]
            observation_rows.append({"run": label, "group_id": group_id,
                                     "segment_ids": ";".join(map(str, item.group.segment_ids)),
                                     "sample_count": item.sample_count,
                                     "first_timestamp_ns": item.first_timestamp,
                                     "last_timestamp_ns": item.last_timestamp,
                                     "tag_vins_x": item.tag_mean_xy[0], "tag_vins_y": item.tag_mean_xy[1],
                                     "tag_vins_std_x": item.tag_std_xy[0], "tag_vins_std_y": item.tag_std_xy[1],
                                     "map_x": item.group.map_xy[0], "map_y": item.group.map_xy[1]})
    common_start = max(fit.freeze_ns for fit in fits.values())
    raw_measurements, actual_measurement_header = early.read_raw_measurements(
        paths["measurements"], min(fit.freeze_ns for fit in fits.values())
        - int(math.ceil(args.max_age_s*1e9)), measurement_end_ns, anchors)

    raw_by_run, evaluated_rows, reuse_stats, timeline_stats = {}, [], {}, {}
    for label in RUN_LABELS:
        updates, reuse = early.build_updates(trajectories[label], fits[label], lever,
                                             raw_measurements, anchors,
                                             int(trajectories[label]["timestamps_ns"][-1]),
                                             args.tag_height_m, args.max_age_s)
        decisions = early.apply_fixed_rules(updates, anchors, args.tag_height_m)
        for row in decisions: row["run"] = label
        raw_by_run[label] = decisions; reuse_stats[label] = reuse
        timeline_profile = [row for row in decisions if row["rule"] == "P03"]
        timeline_stats[label] = {
            "freeze_stamp_ns": fits[label].freeze_ns,
            "last_timestamp_ns": int(trajectories[label]["timestamps_ns"][-1]),
            "update_count": len(timeline_profile),
            "associated_anchor_count_distribution": {
                count: sum(row["associated_anchor_count"] == count for row in timeline_profile)
                for count in range(7)},
            "rule_success_count": {
                rule: sum(row["success"] for row in decisions if row["rule"] == rule)
                for rule in RULES}}
        evaluated_rows.extend(attach_stop_evaluation(decisions, stops, segment_maps))
    available_segments = {label: {row["segment_id"] for row in evaluated_rows if row["run"] == label}
                          for label in RUN_LABELS}
    common_stop_segments = set.intersection(*(available_segments[label] for label in RUN_LABELS))
    fair_rows = [row for row in evaluated_rows if common_start <= row["target_stamp_ns"] <= fair_end_ns
                 and row["segment_id"] in common_stop_segments]
    exact_stop_common = common_stamps & {row["target_stamp_ns"] for row in fair_rows}
    rule_rows = summarize_scopes(evaluated_rows, common_start, fair_end_ns, exact_stop_common)
    baseline_source = []
    for row in evaluated_rows:
        if row["rule"] == "P03":
            item = dict(row); item.update({"success": False, "attempted": False,
                                          "corrected_error_m": row["baseline_error_m"],
                                          "improvement_m": 0.0, "applied_dp_norm_m": 0.0,
                                          "associated_anchor_count": row["associated_anchor_count"]})
            baseline_source.append(item)
    baseline_rows = early.grouped_statistics(baseline_source, ("run", "segment_id"))
    stop_rows = early.grouped_statistics(evaluated_rows, ("run", "rule", "segment_id"))
    location_rows = early.grouped_statistics(evaluated_rows, ("run", "rule", "location"))
    serious = sorted([row for row in evaluated_rows if row["improvement_m"] < -0.25],
                     key=lambda row: row["improvement_m"])
    common_comparison, agreement_rows = common_timestamp_comparison(raw_by_run, common_stamps)

    output_dir.mkdir(parents=True)
    write_csv(output_dir/"cross_replay_input_integrity.csv", integrity_rows+gap_rows)
    write_csv(output_dir/"cross_replay_runtime_evidence.csv", runtime_rows+event_rows)
    write_csv(output_dir/"cross_replay_timestamp_matching.csv", pair_rows)
    write_csv(output_dir/"cross_replay_common_segments.csv", common_segments)
    write_csv(output_dir/"cross_replay_d_sim2_fits.csv", fit_rows)
    write_csv(output_dir/"cross_replay_d_initialization_observations.csv", observation_rows)
    write_csv(output_dir/"cross_replay_baseline_statistics.csv", baseline_rows)
    write_csv(output_dir/"cross_replay_dp_per_update.csv", evaluated_rows)
    write_csv(output_dir/"cross_replay_dp_rule_comparison.csv", rule_rows)
    write_csv(output_dir/"cross_replay_dp_per_stop.csv", stop_rows)
    write_csv(output_dir/"cross_replay_dp_per_location.csv", location_rows)
    write_csv(output_dir/"cross_replay_common_timestamp_comparison.csv", common_comparison)
    write_csv(output_dir/"cross_replay_acceptance_agreement.csv", agreement_rows)
    write_csv(output_dir/"cross_replay_serious_degradation_records.csv", serious)
    for label in RUN_LABELS:
        write_fit_yaml(output_dir/f"map_from_vins_d_{label}.yaml", label, fits[label],
                       hashes["trajectory_"+label], hashes)

    summary = {"inputs": {**{key: str(value) for key, value in paths.items()},
                           **{"trajectory_"+key: str(value) for key, value in trajectory_paths.items()},
                           **{"run_dir_"+key: str(value) for key, value in run_dirs.items()}},
               "input_hashes": hashes, "trajectory_fields": list(dp_solver.TRAJECTORY_FIELDS),
               "trajectory_timestamp_unit": "nanoseconds", "quaternion_order": "Qw,Qx,Qy,Qz",
               "stop_fields": list(stop_fit.STOP_FIELDS),
               "control_yaml_keys": ["coordinate_frame", "coordinate_dimension", "point_definition",
                                     "excluded_segments", "P_UWB_IMU", "control_groups"],
               "d_scheme_control_groups": list(D_GROUP_IDS),
               "d_scheme_segment_ids": list(expected_segments),
               "measurement_csv_actual_header": list(actual_measurement_header),
               "measurement_fields_read": list(early.RAW_UWB_FIELDS),
               "prohibited_derived_fields_used": [],
               "transform_equation": dp_solver.EXPECTED_TRANSFORM_EQUATION,
               "lever_convention": "body/IMU origin to UWB tag in body; rotated and not Sim2-scaled",
               "rule_profiles": [item for item in dp_solver.RULE_PROFILES if item["name"] in ("P03", "P04")],
               "time_compensation": "measured_at_source + predicted_at_target - predicted_at_source",
               "association": {"history_size": dp_solver.HISTORY_SIZE, "latest_past": True,
                               "max_age_s": args.max_age_s, "source_reuse_allowed": True},
               "common_timestamp_count": len(common_stamps),
               "common_timestamp_start_ns": min(common_stamps) if common_stamps else None,
               "common_timestamp_end_ns": max(common_stamps) if common_stamps else None,
               "fair_common_start_ns": common_start, "fair_common_end_ns": fair_end_ns,
               "common_stop_segments": sorted(common_stop_segments),
               "fits": fit_rows, "timeline_statistics": timeline_stats,
               "reuse_statistics": reuse_stats,
               "runtime_evidence": runtime_rows, "rule_comparison": rule_rows,
               "acceptance_agreement": agreement_rows,
               "reference_trajectory_used": False, "other_replay_state_used_for_decisions": False,
               "full_control_fit_used": False}
    with (output_dir/"cross_replay_validation_summary.yaml").open("w") as stream:
        yaml.safe_dump(yaml_safe(summary), stream, sort_keys=False, allow_unicode=True)

    # Compact post-decision plots.
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    labels = list(RUN_LABELS)
    axes[0].bar(labels, [fits[label].scale for label in labels]); axes[0].set_title("D Sim(2) scale")
    axes[1].bar(labels, [math.degrees(math.atan2(fits[label].rotation[1, 0], fits[label].rotation[0, 0])) for label in labels]); axes[1].set_title("Yaw (deg)")
    axes[2].scatter([fits[label].translation[0] for label in labels], [fits[label].translation[1] for label in labels])
    for label in labels: axes[2].annotate(label, fits[label].translation)
    axes[2].set_title("Translation");
    for axis in axes: axis.tick_params(axis="x", rotation=30); axis.grid(True)
    figure.tight_layout(); figure.savefig(output_dir/"cross_replay_d_sim2_parameters.png", dpi=160); plt.close(figure)

    selected = [row for row in rule_rows if row["scope"] == "common_future_all" and row["aggregation"] == "update_weighted"]
    figure, axis = plt.subplots(figsize=(11, 5)); x = np.arange(len(selected))
    axis.bar(x-.2, [row["baseline_error_m_rmse"] for row in selected], .4, label="baseline")
    axis.bar(x+.2, [row["corrected_error_m_rmse"] for row in selected], .4, label="corrected")
    axis.set_xticks(x); axis.set_xticklabels([row["run"]+"\n"+row["rule"] for row in selected], rotation=70, ha="right", fontsize=6)
    axis.legend(); axis.grid(True, axis="y"); figure.tight_layout(); figure.savefig(output_dir/"cross_replay_baseline_vs_corrected_rmse.png", dpi=160); plt.close(figure)
    figure, axis = plt.subplots(figsize=(8, 6))
    for rule in RULES:
        values = [row for row in selected if row["rule"] == rule]
        axis.scatter([row["coverage"] for row in values], [row["corrected_error_m_rmse"] for row in values], label=rule)
    axis.legend(); axis.grid(True); axis.set_xlabel("coverage"); axis.set_ylabel("RMSE (m)")
    figure.tight_layout(); figure.savefig(output_dir/"cross_replay_coverage_vs_rmse.png", dpi=160); plt.close(figure)
    figure, axis = plt.subplots(figsize=(11, 5))
    for label in labels:
        values = [row for row in evaluated_rows if row["run"] == label and row["rule"] == "P04_scale_0.75"]
        axis.scatter([(row["target_stamp_ns"]-common_start)*1e-9 for row in values][::10],
                     [row["corrected_error_m"] for row in values][::10], s=4, label=label)
    axis.legend(); axis.grid(True); axis.set_ylabel("corrected error (m)"); figure.tight_layout()
    figure.savefig(output_dir/"cross_replay_error_vs_time.png", dpi=160); plt.close(figure)
    return_rows = [row for row in stop_rows if int(row["segment_id"]) in (29, 30, 31)]
    figure, axis = plt.subplots(figsize=(12, 5)); x=np.arange(len(return_rows))
    axis.bar(x, [row["corrected_error_m_rmse"] for row in return_rows]); axis.set_xticks(x)
    axis.set_xticklabels([row["run"]+"\n"+row["rule"]+" S"+str(row["segment_id"])
                          for row in return_rows], rotation=80, ha="right", fontsize=5)
    axis.grid(True, axis="y"); figure.tight_layout(); figure.savefig(output_dir/"cross_replay_return_point_error.png", dpi=160); plt.close(figure)
    figure, axis=plt.subplots(figsize=(11,5))
    for rule in RULES:
        values=[row for row in common_comparison if row["rule"]==rule]
        axis.plot(range(len(values)), [row["baseline_pairwise_mean_m"] for row in values], alpha=.5, label=rule+" baseline")
        axis.plot(range(len(values)), [row["corrected_pairwise_mean_m"] for row in values], alpha=.5, linestyle="--", label=rule+" corrected")
    axis.legend(ncol=2, fontsize=7); axis.grid(True); figure.tight_layout(); figure.savefig(output_dir/"cross_replay_common_timestamp_distance.png", dpi=160); plt.close(figure)
    figure, axis=plt.subplots(figsize=(9,5))
    counts=Counter((row["run"],row["rule"]) for row in serious)
    names=[label+"\n"+rule for label in labels for rule in RULES]
    axis.bar(names,[counts[(label,rule)] for label in labels for rule in RULES]); axis.tick_params(axis="x",rotation=70)
    axis.grid(True,axis="y"); figure.tight_layout(); figure.savefig(output_dir/"cross_replay_degradation_comparison.png",dpi=160); plt.close(figure)

    print("Input hashes:")
    for key, value in hashes.items(): print(f"  {key}: {value}")
    print("Common exact timestamps:", len(common_stamps), "range:", min(common_stamps), max(common_stamps))
    for row in fit_rows:
        print(row["run"], "scale=", row["scale"], "yaw=", row["yaw_deg"],
              "t=", (row["translation_x_m"], row["translation_y_m"]),
              "rank=", row["centered_rank"], "singular=", row["singular_values"],
              "fit_rmse=", row["fit_rmse_m"])
    print("Output directory:", output_dir)


if __name__ == "__main__":
    main()
