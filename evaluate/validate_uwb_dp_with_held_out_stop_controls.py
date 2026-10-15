#!/usr/bin/env python3
"""Validate causal UWB XY corrections with held-out physical stop locations."""

import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

import evaluate_uwb_robust_dp_solver as dp_solver
import fit_vins_map_sim2_from_stop_controls as stop_fit


EXPECTED_STOP_FIELDS = stop_fit.STOP_FIELDS
TRAJECTORY_FIELDS = dp_solver.TRAJECTORY_FIELDS
REQUIRED_MEASUREMENT_FIELDS = dp_solver.MEASUREMENT_FIELDS


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Leave one physical map location out of Replay Sim(2) fitting, recompute "
            "all causal UWB dP decisions, and evaluate only the held-out stop samples."
        )
    )
    parser.add_argument("--stops", required=True, type=Path)
    parser.add_argument("--control-points", required=True, type=Path)
    parser.add_argument("--replay-trajectory", required=True, type=Path)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--original-dp-tool", required=True, type=Path)
    parser.add_argument("--tag-height-m", type=float, default=0.3)
    parser.add_argument("--max-age-s", type=float, default=0.24)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path, label):
    result = path.expanduser().resolve()
    if not result.is_file():
        raise ValueError(f"{label} is not a file: {result}")
    return result


def inspect_csv_header(path):
    with path.open(newline="") as stream:
        return tuple(next(csv.reader(stream)))


def map_key(point):
    point = np.asarray(point, dtype=float)
    return tuple(float(value) for value in point)


def location_name(point):
    return f"map_{point[0]:.6f}_{point[1]:.6f}"


def fit_held_out_sim2(group_observations, held_out_key):
    training = [item for item in group_observations
                if map_key(item.group.map_xy) != held_out_key]
    distinct_locations = {map_key(item.group.map_xy) for item in training}
    try:
        fit = stop_fit.fit_transform(training, "sim2")
    except (ValueError, np.linalg.LinAlgError) as error:
        return None, training, distinct_locations, str(error)
    valid = (fit.input_rank >= 2 and math.isfinite(fit.scale) and fit.scale > 0
             and np.all(np.isfinite(fit.rotation))
             and np.all(np.isfinite(fit.translation))
             and np.linalg.det(fit.rotation) > 0)
    if not valid:
        return None, training, distinct_locations, "non-finite or invalid Sim(2) result"
    return fit, training, distinct_locations, ""


def sim2_dictionary(fit):
    rotation_3d = np.eye(3)
    rotation_3d[:2, :2] = fit.rotation
    return {"scale": fit.scale, "rotation": fit.rotation,
            "translation": fit.translation, "rotation_3d": rotation_3d}


def causal_interpolated_pose(trajectory, source_ns, target_ns):
    stamps = trajectory["timestamps_ns"]
    right = int(np.searchsorted(stamps, source_ns, side="left"))
    if right < len(stamps) and int(stamps[right]) == source_ns:
        if int(stamps[right]) > target_ns:
            return None
        return (trajectory["positions"][right].copy(),
                trajectory["quaternions"][right].copy())
    if right == 0 or right == len(stamps) or int(stamps[right]) > target_ns:
        return None
    left = right - 1
    fraction = ((source_ns - int(stamps[left]))
                / float(int(stamps[right]) - int(stamps[left])))
    position = ((1.0 - fraction) * trajectory["positions"][left]
                + fraction * trajectory["positions"][right])
    quaternion = dp_solver.slerp(
        trajectory["quaternions"][left], trajectory["quaternions"][right], fraction
    )
    return position, quaternion


def build_updates(replay, sim2, lever, measurements, anchors, start_ns, end_ns,
                  tag_height, max_age):
    indices = np.nonzero((replay["timestamps_ns"] >= start_ns)
                         & (replay["timestamps_ns"] <= end_ns))[0]
    histories = {responder_id: deque(maxlen=dp_solver.HISTORY_SIZE)
                 for responder_id in dp_solver.RESPONDER_IDS}
    pointer = 0
    last_used = {}
    use_counts = Counter()
    repeated_use_count = 0
    updates = []
    for update_index, trajectory_index in enumerate(indices):
        target_ns = int(replay["timestamps_ns"][trajectory_index])
        target_s = target_ns * 1e-9
        while pointer < len(measurements) and measurements[pointer]["stamp_ns"] <= target_ns:
            measurement = measurements[pointer]
            histories[measurement["responder_id"]].append(measurement)
            pointer += 1
        position = replay["positions"][trajectory_index]
        quaternion = replay["quaternions"][trajectory_index]
        replay_tag = dp_solver.tag_xy_map(position, quaternion, sim2, lever)
        associated = []
        for responder_id in dp_solver.RESPONDER_IDS:
            latest = None
            for measurement in histories[responder_id]:
                if measurement["stamp_ns"] <= target_ns and (
                    latest is None or measurement["stamp_ns"] >= latest["stamp_ns"]
                ):
                    latest = measurement
            if latest is None:
                continue
            age_s = target_s - latest["stamp_s"]
            if not math.isfinite(age_s) or age_s < 0 or age_s > max_age:
                continue
            target_prediction = float(dp_solver.predicted_ranges(
                replay_tag, tag_height, (responder_id,), anchors
            )[0])
            source_pose = causal_interpolated_pose(replay, latest["stamp_ns"], target_ns)
            source_prediction = None
            adjusted = None
            if source_pose is not None:
                source_tag = dp_solver.tag_xy_map(source_pose[0], source_pose[1], sim2, lever)
                source_prediction = float(dp_solver.predicted_ranges(
                    source_tag, tag_height, (responder_id,), anchors
                )[0])
                adjusted = (latest["measured_range_m"] + target_prediction
                            - source_prediction)
            repeated = last_used.get(responder_id) == latest["source_index"]
            if repeated:
                repeated_use_count += 1
            last_used[responder_id] = latest["source_index"]
            use_counts[latest["source_index"]] += 1
            item = dict(latest)
            item.update({"age_s": age_s,
                         "target_predicted_range_m": target_prediction,
                         "source_predicted_range_m": source_prediction,
                         "adjusted_range_m": adjusted,
                         "repeated_from_previous_update": repeated})
            associated.append(item)
        updates.append({"update_index": update_index, "target_stamp_ns": target_ns,
                        "target_stamp_s": target_s, "replay_tag": replay_tag,
                        "reference_tag": None, "associated": associated})
    return updates, {
        "repeated_use_occurrence_count": repeated_use_count,
        "distinct_measurements_used_more_than_once": sum(
            count > 1 for count in use_counts.values()),
        "maximum_use_count_of_one_measurement": max(use_counts.values(), default=0),
        "distinct_used_measurement_count": len(use_counts),
    }


def solution_candidates_allow_missing_causal(update, compensation, anchors, tag_height):
    if compensation == "causal_predicted_change":
        valid = [item for item in update["associated"]
                 if item["adjusted_range_m"] is not None
                 and math.isfinite(item["adjusted_range_m"])]
        candidate_update = dict(update)
        candidate_update["associated"] = valid
    else:
        candidate_update = update
    return candidate_update, dp_solver.solution_candidates(
        candidate_update, compensation, anchors, tag_height
    )


def apply_rules(updates, anchors, tag_height):
    bundles = {}
    for compensation in dp_solver.COMPENSATIONS:
        pairs = [solution_candidates_allow_missing_causal(
            update, compensation, anchors, tag_height) for update in updates]
        bundles[compensation] = [pair[1] for pair in pairs]
    return dp_solver.apply_rule_combinations(updates, bundles, anchors, tag_height)


def segment_for_stamp(stamp_ns, segments):
    matches = [segment_id for segment_id, window in segments.items()
               if window.start_timestamp <= stamp_ns <= window.end_timestamp]
    if len(matches) > 1:
        raise ValueError(f"timestamp {stamp_ns} belongs to multiple stop segments: {matches}")
    return matches[0] if matches else None


def attach_map_evaluation(rows, updates, held_out_segments, actual_map_xy, location):
    update_lookup = {item["update_index"]: item for item in updates}
    output = []
    previous_success_by_rule = {}
    for row in rows:
        segment_id = segment_for_stamp(row["target_stamp_ns"], held_out_segments)
        if segment_id is None:
            continue
        update = update_lookup[row["update_index"]]
        baseline = float(np.linalg.norm(update["replay_tag"] - actual_map_xy))
        dp = np.array([row["estimated_dp_x_m"], row["estimated_dp_y_m"]])
        corrected_xy = update["replay_tag"] + dp
        corrected = float(np.linalg.norm(corrected_xy - actual_map_xy))
        item = dict(row)
        item.update({
            "held_out_location": location,
            "actual_map_x_m": float(actual_map_xy[0]),
            "actual_map_y_m": float(actual_map_xy[1]),
            "segment_id": segment_id,
            "replay_tag_map_x_m": float(update["replay_tag"][0]),
            "replay_tag_map_y_m": float(update["replay_tag"][1]),
            "corrected_tag_map_x_m": float(corrected_xy[0]),
            "corrected_tag_map_y_m": float(corrected_xy[1]),
            "baseline_error_m": baseline,
            "corrected_error_m": corrected,
            "improvement_m": baseline - corrected,
            "successful_dp_interval_s": None,
        })
        if item["success"]:
            previous = previous_success_by_rule.get(item["rule_name"])
            if previous is not None:
                item["successful_dp_interval_s"] = (
                    item["target_stamp_ns"] - previous) * 1e-9
            previous_success_by_rule[item["rule_name"]] = item["target_stamp_ns"]
        output.append(item)
    return output


def finite_values(rows, key, predicate=None):
    values = []
    for row in rows:
        if predicate is not None and not predicate(row):
            continue
        value = row.get(key)
        if value is not None and math.isfinite(float(value)):
            values.append(float(value))
    return np.asarray(values, dtype=float)


def error_stats(values, prefix):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {f"{prefix}_count": 0}
    return {
        f"{prefix}_count": int(values.size),
        f"{prefix}_mean_m": float(np.mean(values)),
        f"{prefix}_median_m": float(np.median(values)),
        f"{prefix}_rmse_m": float(np.sqrt(np.mean(values * values))),
        f"{prefix}_p90_m": float(np.percentile(values, 90)),
        f"{prefix}_p95_m": float(np.percentile(values, 95)),
        f"{prefix}_maximum_m": float(np.max(values)),
    }


def statistics(rows):
    baseline = finite_values(rows, "baseline_error_m")
    corrected = finite_values(rows, "corrected_error_m")
    improvement = finite_values(rows, "improvement_m")
    successful = [row for row in rows if row["success"]]
    dp_norm = finite_values(successful, "estimated_dp_norm_m")
    intervals = finite_values(successful, "successful_dp_interval_s")
    better = int(np.sum(improvement > 1e-12))
    equal = int(np.sum(np.abs(improvement) <= 1e-12))
    worse = int(np.sum(improvement < -1e-12))
    count = len(rows)
    result = {
        "update_count": count,
        "dp_success_count": len(successful),
        "vins_fallback_count": count - len(successful),
        "dp_success_fraction": len(successful) / count if count else math.nan,
        **error_stats(baseline, "baseline_error"),
        **error_stats(corrected, "corrected_error"),
        "improvement_mean_m": float(np.mean(improvement)) if improvement.size else math.nan,
        "improvement_median_m": float(np.median(improvement)) if improvement.size else math.nan,
        "improvement_p10_m": float(np.percentile(improvement, 10)) if improvement.size else math.nan,
        "improvement_p90_m": float(np.percentile(improvement, 90)) if improvement.size else math.nan,
        "corrected_better_count": better,
        "corrected_better_fraction": better / count if count else math.nan,
        "corrected_equal_count": equal,
        "corrected_equal_fraction": equal / count if count else math.nan,
        "corrected_worse_count": worse,
        "corrected_worse_fraction": worse / count if count else math.nan,
    }
    for threshold in (0.25, 0.50, 1.00):
        label = f"degradation_over_{threshold:.2f}m".replace(".", "p")
        amount = int(np.sum(improvement < -threshold))
        result[f"{label}_count"] = amount
        result[f"{label}_fraction"] = amount / count if count else math.nan
    result.update(error_stats(dp_norm, "successful_dp_norm"))
    result.update(error_stats(intervals, "success_interval_s"))
    result["three_anchor_without_independent_validation_count"] = sum(
        row["success"] and row["associated_anchor_count"] == 3
        and row["independent_validation_anchor_count"] == 0 for row in rows)
    result["at_least_four_with_independent_validation_count"] = sum(
        row["success"] and row["associated_anchor_count"] >= 4
        and row["independent_validation_anchor_count"] > 0 for row in rows)
    return result


def grouped_statistics(rows, group_keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in group_keys)].append(row)
    output = []
    for key, selected in sorted(grouped.items()):
        entry = dict(zip(group_keys, key))
        example = selected[0]
        entry.update({name: example[name] for name in (
            "compensation", "mode", "profile") if name not in entry})
        entry.update(statistics(selected))
        output.append(entry)
    return output


def weighted_quantile(values, weights, quantile):
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights) - 0.5 * weights
    cumulative /= np.sum(weights)
    return float(np.interp(quantile, cumulative, values))


def weighted_statistics(rows, unit_key):
    counts = Counter(row[unit_key] for row in rows)
    weights = np.asarray([1.0 / counts[row[unit_key]] for row in rows], dtype=float)
    weights /= np.sum(weights)
    baseline = np.asarray([row["baseline_error_m"] for row in rows])
    corrected = np.asarray([row["corrected_error_m"] for row in rows])
    improvement = np.asarray([row["improvement_m"] for row in rows])
    success = np.asarray([bool(row["success"]) for row in rows])
    result = {
        "weighting_unit_count": len(counts), "update_count": len(rows),
        "dp_success_count": int(np.sum(success)),
        "vins_fallback_count": int(len(rows) - np.sum(success)),
        "dp_success_fraction": float(np.sum(weights * success)),
    }
    for name, values in (("baseline_error", baseline), ("corrected_error", corrected)):
        result.update({
            f"{name}_mean_m": float(np.sum(weights * values)),
            f"{name}_median_m": weighted_quantile(values, weights, 0.5),
            f"{name}_rmse_m": float(np.sqrt(np.sum(weights * values * values))),
            f"{name}_p90_m": weighted_quantile(values, weights, 0.9),
            f"{name}_p95_m": weighted_quantile(values, weights, 0.95),
            f"{name}_maximum_m": float(np.max(values)),
        })
    result.update({
        "improvement_mean_m": float(np.sum(weights * improvement)),
        "improvement_median_m": weighted_quantile(improvement, weights, 0.5),
        "improvement_p10_m": weighted_quantile(improvement, weights, 0.1),
        "improvement_p90_m": weighted_quantile(improvement, weights, 0.9),
    })
    for label, mask in (("better", improvement > 1e-12),
                        ("equal", np.abs(improvement) <= 1e-12),
                        ("worse", improvement < -1e-12)):
        result[f"corrected_{label}_count"] = int(np.sum(mask))
        result[f"corrected_{label}_fraction"] = float(np.sum(weights * mask))
    for threshold in (0.25, 0.50, 1.00):
        label = f"degradation_over_{threshold:.2f}m".replace(".", "p")
        mask = improvement < -threshold
        result[f"{label}_count"] = int(np.sum(mask))
        result[f"{label}_fraction"] = float(np.sum(weights * mask))
    successful_rows = [row for row in rows if row["success"]]
    result.update(error_stats(finite_values(successful_rows, "estimated_dp_norm_m"),
                              "successful_dp_norm"))
    result.update(error_stats(finite_values(successful_rows, "successful_dp_interval_s"),
                              "success_interval_s"))
    result["three_anchor_without_independent_validation_count"] = sum(
        row["success"] and row["associated_anchor_count"] == 3
        and row["independent_validation_anchor_count"] == 0 for row in rows)
    result["at_least_four_with_independent_validation_count"] = sum(
        row["success"] and row["associated_anchor_count"] >= 4
        and row["independent_validation_anchor_count"] > 0 for row in rows)
    return result


def build_rule_comparison(rows, start_ns, end_ns):
    split_ns = start_ns + int(0.60 * (end_ns - start_ns))
    output = []
    by_rule = defaultdict(list)
    for row in rows:
        by_rule[row["rule_name"]].append(row)
    for rule_name, rule_rows in sorted(by_rule.items()):
        for period, selected in (
            ("all", rule_rows),
            ("first_60_percent", [row for row in rule_rows
                                  if row["target_stamp_ns"] <= split_ns]),
            ("last_40_percent", [row for row in rule_rows
                                 if row["target_stamp_ns"] > split_ns]),
        ):
            if not selected:
                continue
            example = selected[0]
            for weighting, unit in (("update_weighted", None),
                                    ("stop_segment_equal", "segment_id"),
                                    ("map_location_equal", "held_out_location")):
                result = statistics(selected) if unit is None else weighted_statistics(selected, unit)
                output.append({"rule_name": rule_name,
                               "compensation": example["compensation"],
                               "mode": example["mode"], "profile": example["profile"],
                               "period": period, "weighting": weighting, **result})
    return output


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path.name}")
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def degradation_records(rows):
    successful = [row for row in rows if row["success"] and row["improvement_m"] < 0]
    top = sorted(successful, key=lambda row: row["improvement_m"])[:100]
    medians = {}
    for rule_name in {row["rule_name"] for row in successful}:
        values = [row["estimated_dp_norm_m"] for row in successful
                  if row["rule_name"] == rule_name]
        medians[rule_name] = float(np.median(values)) if values else math.nan
    small_material = [row for row in successful
                      if row["improvement_m"] < -0.25
                      and row["estimated_dp_norm_m"] <= medians[row["rule_name"]]]
    output = []
    for category, selected in (("largest_100_degradation", top),
                               ("dp_at_or_below_rule_median_and_degradation_over_0p25m",
                                small_material)):
        for rank, row in enumerate(selected, start=1):
            item = dict(row)
            item.update({"diagnostic_category": category, "category_rank": rank,
                         "rule_success_dp_norm_median": medians[row["rule_name"]]})
            output.append(item)
    return output


def make_plots(rows, segment_statistics, location_statistics, rule_comparison, output_dir):
    focus_names = {
        "causal_predicted_change__three_nearest__P03",
        "causal_predicted_change__three_nearest__P04",
        "causal_predicted_change__subset_consensus__P03",
        "causal_predicted_change__robust_all__P03",
        "uncompensated__three_nearest__P03",
    }
    focused = [row for row in rows if row["rule_name"] in focus_names]

    p03 = [row for row in segment_statistics
           if row["rule_name"] == "causal_predicted_change__three_nearest__P03"]
    labels = [f"S{int(row['segment_id']):02d}" for row in p03]
    figure, axis = plt.subplots(figsize=(16, 7))
    x = np.arange(len(p03)); width = .38
    axis.bar(x-width/2, [row["baseline_error_rmse_m"] for row in p03], width,
             label="Replay baseline")
    axis.bar(x+width/2, [row["corrected_error_rmse_m"] for row in p03], width,
             label="After accepted dP/fallback")
    axis.set_xticks(x, labels, rotation=60); axis.set_ylabel("Position RMSE (m)")
    axis.set_title("Held-out stop error: causal three_nearest P03")
    axis.grid(True, axis="y", alpha=.3); axis.legend(); figure.tight_layout()
    figure.savefig(output_dir / "baseline_vs_corrected_error_by_stop.png", dpi=160)
    plt.close(figure)

    loc = [row for row in location_statistics
           if row["rule_name"] == "causal_predicted_change__three_nearest__P03"]
    figure, axis = plt.subplots(figsize=(14, 7))
    axis.bar(np.arange(len(loc)), [row["improvement_mean_m"] for row in loc], color="teal")
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xticks(np.arange(len(loc)), [row["held_out_location"] for row in loc], rotation=60)
    axis.set_ylabel("Mean baseline - corrected error (m)")
    axis.set_title("Mean P03 improvement by held-out physical map location")
    axis.grid(True, axis="y", alpha=.3); figure.tight_layout()
    figure.savefig(output_dir / "improvement_by_map_location.png", dpi=160)
    plt.close(figure)

    comparison = [row for row in rule_comparison
                  if row["period"] == "all" and row["weighting"] == "map_location_equal"]
    figure, axis = plt.subplots(figsize=(18, 7))
    axis.bar(np.arange(len(comparison)),
             [row["corrected_better_fraction"] for row in comparison], color="steelblue")
    axis.set_xticks(np.arange(len(comparison)), [row["rule_name"] for row in comparison],
                    rotation=90)
    axis.set_ylabel("Corrected-better fraction"); axis.set_ylim(0, 1)
    axis.set_title("Held-out corrected-better fraction, locations equally weighted")
    axis.grid(True, axis="y", alpha=.3); figure.tight_layout()
    figure.savefig(output_dir / "corrected_better_fraction_by_rule.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(18, 8))
    for rule_name in sorted(focus_names):
        selected = sorted((row for row in focused if row["rule_name"] == rule_name),
                          key=lambda row: row["target_stamp_ns"])
        axis.plot([(row["target_stamp_ns"] - min(item["target_stamp_ns"] for item in focused))*1e-9
                   for row in selected],
                  [row["corrected_error_m"] for row in selected], linewidth=.8,
                  alpha=.7, label=rule_name)
    baseline_rows = sorted((row for row in focused
                            if row["rule_name"] == "causal_predicted_change__three_nearest__P03"),
                           key=lambda row: row["target_stamp_ns"])
    axis.plot([(row["target_stamp_ns"]-min(item["target_stamp_ns"] for item in focused))*1e-9
               for row in baseline_rows], [row["baseline_error_m"] for row in baseline_rows],
              color="black", linewidth=1.2, label="Replay baseline")
    axis.set_xlabel("Time from validation start (s)"); axis.set_ylabel("Map XY error (m)")
    axis.set_title("Held-out position error before and after dP")
    axis.grid(True, alpha=.3); axis.legend(fontsize=8); figure.tight_layout()
    figure.savefig(output_dir / "position_error_before_after_vs_time.png", dpi=160)
    plt.close(figure)

    successful = [row for row in focused if row["success"]]
    figure, axis = plt.subplots(figsize=(12, 8))
    for rule_name in sorted(focus_names):
        selected = [row for row in successful if row["rule_name"] == rule_name]
        axis.scatter([row["estimated_dp_norm_m"] for row in selected],
                     [row["improvement_m"] for row in selected], s=5, alpha=.25,
                     label=rule_name)
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xlabel("Accepted dP norm (m)"); axis.set_ylabel("Actual stop improvement (m)")
    axis.set_title("Accepted dP magnitude versus held-out actual improvement")
    axis.grid(True, alpha=.3); axis.legend(fontsize=8); figure.tight_layout()
    figure.savefig(output_dir / "dp_norm_vs_actual_improvement.png", dpi=160)
    plt.close(figure)


def yaml_safe(value):
    if isinstance(value, dict):
        return {str(key): yaml_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [yaml_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def main():
    args = build_parser().parse_args()
    paths = {
        "stops": require_file(args.stops, "stops CSV"),
        "control_points": require_file(args.control_points, "control-point YAML"),
        "replay_trajectory": require_file(args.replay_trajectory, "Replay trajectory"),
        "measurements": require_file(args.measurements, "UWB measurements"),
        "anchors": require_file(args.anchors, "map anchors YAML"),
        "original_dp_tool": require_file(args.original_dp_tool, "original dP tool"),
    }
    expected_tool = Path(dp_solver.__file__).resolve()
    if paths["original_dp_tool"] != expected_tool:
        raise ValueError(f"imported dP tool differs from --original-dp-tool: {expected_tool}")
    if not hasattr(dp_solver, "main") or dp_solver.__name__ == "__main__":
        raise ValueError("dP module import/main guard validation failed")
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise ValueError(f"output directory exists; refusing overwrite: {output_dir}")
    if not math.isfinite(args.tag_height_m):
        raise ValueError("tag-height-m must be finite")
    if not math.isfinite(args.max_age_s) or args.max_age_s <= 0:
        raise ValueError("max-age-s must be finite and positive")

    stop_header = inspect_csv_header(paths["stops"])
    measurement_header = inspect_csv_header(paths["measurements"])
    if stop_header != EXPECTED_STOP_FIELDS:
        raise ValueError("stop CSV header does not exactly match the source tool")
    missing = [field for field in REQUIRED_MEASUREMENT_FIELDS
               if field not in measurement_header]
    if missing:
        raise ValueError("measurement CSV missing exact fields: " + ", ".join(missing))
    with paths["control_points"].open() as stream:
        control_yaml = yaml.safe_load(stream)
    with paths["anchors"].open() as stream:
        anchor_yaml = yaml.safe_load(stream)

    stops = stop_fit.read_stops(paths["stops"])
    lever, groups, excluded = stop_fit.read_controls(paths["control_points"])
    replay_fit_trajectory = stop_fit.read_trajectory(paths["replay_trajectory"])
    replay = dp_solver.load_trajectory(paths["replay_trajectory"], "Replay")
    segment_ids = [value for group in groups for value in group.segment_ids]
    stop_fit.validate_segment_coverage(replay_fit_trajectory, stops, segment_ids, "Replay")
    segment_observations = stop_fit.extract_segments(
        replay_fit_trajectory, stops, segment_ids, lever
    )
    group_observations = stop_fit.combine_groups(groups, segment_observations)
    locations = defaultdict(list)
    for group in groups:
        locations[map_key(group.map_xy)].extend(group.segment_ids)
    if sorted(value for values in locations.values() for value in values) != list(range(3, 32)):
        raise ValueError("physical map locations do not cover exactly S3 through S31")
    if sorted(locations.get((2.0, 3.0), [])) != [3, 4, 29, 30, 31]:
        raise ValueError("map location (2,3) does not jointly contain S3,S4,S29,S30,S31")

    start_ns = min(stops[value].start_timestamp for value in segment_ids)
    end_ns = max(stops[value].end_timestamp for value in segment_ids)
    measurements = dp_solver.load_measurements(paths["measurements"], start_ns, end_ns)
    anchor_lever, anchors = dp_solver.load_anchors(paths["anchors"])
    if not np.array_equal(lever, anchor_lever):
        raise ValueError("control-point and anchor lever arms differ")

    fit_rows = []
    all_evaluation_rows = []
    reuse_by_location = {}
    failed_fits = []
    for held_out_key, held_out_ids in sorted(locations.items()):
        fit, training, distinct_training, failure = fit_held_out_sim2(
            group_observations, held_out_key
        )
        name = location_name(held_out_key)
        fit_row = {
            "held_out_location": name, "held_out_map_x_m": held_out_key[0],
            "held_out_map_y_m": held_out_key[1],
            "held_out_segment_ids": ";".join(map(str, sorted(held_out_ids))),
            "fit_success": fit is not None, "failure_reason": failure,
            "training_distinct_map_location_count": len(distinct_training),
            "training_control_group_count": len(training),
        }
        if fit is None:
            fit_rows.append(fit_row)
            failed_fits.append({"location": name, "reason": failure})
            continue
        fit_statistics = stop_fit.error_statistics(fit.errors)
        fit_row.update({
            "centered_input_rank": fit.input_rank,
            "singular_value_1": fit.input_singular_values[0],
            "singular_value_2": fit.input_singular_values[1],
            "scale_map_per_vins": fit.scale,
            "yaw_map_vins_deg": math.degrees(math.atan2(fit.rotation[1, 0], fit.rotation[0, 0])),
            "r00": fit.rotation[0, 0], "r01": fit.rotation[0, 1],
            "r10": fit.rotation[1, 0], "r11": fit.rotation[1, 1],
            "translation_x_m": fit.translation[0], "translation_y_m": fit.translation[1],
            **fit_statistics,
        })
        fit_rows.append(fit_row)
        updates, reuse = build_updates(
            replay, sim2_dictionary(fit), lever, measurements, anchors,
            start_ns, end_ns, args.tag_height_m, args.max_age_s
        )
        reuse_by_location[name] = reuse
        decision_rows = apply_rules(updates, anchors, args.tag_height_m)
        held_out_windows = {segment_id: stops[segment_id] for segment_id in held_out_ids}
        all_evaluation_rows.extend(attach_map_evaluation(
            decision_rows, updates, held_out_windows,
            np.asarray(held_out_key, dtype=float), name
        ))
        print(f"Completed {name}: held out {sorted(held_out_ids)}, "
              f"fit groups={len(training)}, evaluation rows={len(all_evaluation_rows)}")

    if failed_fits:
        raise ValueError("one or more held-out Sim(2) fits failed: " + str(failed_fits))
    segment_statistics = grouped_statistics(
        all_evaluation_rows, ("rule_name", "segment_id")
    )
    location_statistics = grouped_statistics(
        all_evaluation_rows, ("rule_name", "held_out_location")
    )
    rule_comparison = build_rule_comparison(all_evaluation_rows, start_ns, end_ns)
    degradation = degradation_records(all_evaluation_rows)

    if output_dir.exists():
        raise ValueError(f"output directory appeared; refusing overwrite: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "held_out_sim2_fits.csv", fit_rows)
    write_csv(output_dir / "held_out_dp_per_update.csv", all_evaluation_rows)
    write_csv(output_dir / "held_out_stop_segment_statistics.csv", segment_statistics)
    write_csv(output_dir / "held_out_map_location_statistics.csv", location_statistics)
    write_csv(output_dir / "held_out_rule_comparison.csv", rule_comparison)
    write_csv(output_dir / "largest_position_degradation_records.csv", degradation)
    make_plots(all_evaluation_rows, segment_statistics, location_statistics,
               rule_comparison, output_dir)

    input_hashes = {key: sha256_file(path) for key, path in paths.items()}
    summary = {
        "inputs": {key: {"path": str(path), "sha256": input_hashes[key]}
                   for key, path in paths.items()},
        "actual_headers_and_yaml_keys": {
            "stops_csv_header": list(stop_header),
            "measurement_csv_header": list(measurement_header),
            "trajectory_format": list(TRAJECTORY_FIELDS),
            "trajectory_has_header": False,
            "control_yaml_top_level_keys": list(control_yaml.keys()),
            "anchor_yaml_top_level_keys": list(anchor_yaml.keys()),
        },
        "module_import_guard": {
            "imported_module": dp_solver.__name__,
            "imported_file": str(expected_tool),
            "main_not_executed_on_import": True,
        },
        "validation_interval": {"start_stamp_ns": start_ns, "end_stamp_ns": end_ns,
                                "first_60_percent_split_stamp_ns": (
                                    start_ns + int(.60 * (end_ns - start_ns)))},
        "excluded_segments": excluded,
        "held_out_physical_location_count": len(locations),
        "held_out_method": (
            "All visits sharing exact map XY are removed together; remaining control visits "
            "are equally weighted by the source Sim(2) SVD implementation. (2,3) removes "
            "S3,S4,S29,S30,S31 together."
        ),
        "fit_rows": fit_rows,
        "source_dp_logic": {
            "modes": list(dp_solver.MODES),
            "compensations": list(dp_solver.COMPENSATIONS),
            "profiles": list(dp_solver.RULE_PROFILES),
            "history_size": dp_solver.HISTORY_SIZE,
            "association": "latest past per responder with age <= max_age_s",
            "measurement_reuse_allowed": True,
            "failed_or_rejected_dp": [0.0, 0.0],
            "causal_compensation": (
                "measured_at_source + held-out-Sim2 Replay prediction at target - "
                "held-out-Sim2 Replay prediction at source"
            ),
        },
        "tag_height_m": args.tag_height_m,
        "max_age_s": args.max_age_s,
        "reuse_statistics_by_held_out_location": reuse_by_location,
        "evaluation_record_count": len(all_evaluation_rows),
        "interpretation_limits": {
            "actual_stop_coordinates_are_xy_only": True,
            "no_LOS_or_NLOS_labels": True,
            "no_final_threshold_selected": True,
            "no_VINS_state_modified": True,
            "UWB_residual_reduction_is_not_position_accuracy_proof": True,
            "held_out_validation_does_not_solve_online_coordinate_initialization": True,
        },
        "focused_rule_results": [row for row in rule_comparison
                                 if row["period"] == "all"
                                 and row["weighting"] in (
                                     "update_weighted", "stop_segment_equal",
                                     "map_location_equal")
                                 and row["rule_name"] in (
                                     "causal_predicted_change__three_nearest__P03",
                                     "causal_predicted_change__three_nearest__P04",
                                     "causal_predicted_change__subset_consensus__P03",
                                     "causal_predicted_change__robust_all__P03",
                                     "uncompensated__three_nearest__P03")],
    }
    with (output_dir / "held_out_validation_summary.yaml").open("x") as stream:
        yaml.safe_dump(yaml_safe(summary), stream, sort_keys=False, allow_unicode=True)

    print(f"Stop header: {stop_header}")
    print(f"Measurement header: {measurement_header}")
    print(f"Control YAML keys: {tuple(control_yaml.keys())}")
    print(f"Anchor YAML keys: {tuple(anchor_yaml.keys())}")
    print(f"Held-out physical locations: {len(locations)}")
    print(f"Evaluation rows: {len(all_evaluation_rows)}")
    print(f"Output: {output_dir}")
    print("No threshold was selected; actual stops were used only after dP decisions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
