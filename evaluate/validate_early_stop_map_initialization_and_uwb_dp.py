#!/usr/bin/env python3
"""Validate causal early-stop map initialization and later UWB dP corrections."""

import argparse
import csv
import hashlib
import math
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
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
import validate_uwb_dp_with_held_out_stop_controls as heldout


RAW_UWB_FIELDS = ("header_stamp_s", "responder_id", "measured_range_m")
SCHEMES = {
    "two_locations": ("G01", "G02"),
    "three_locations": ("G01", "G02", "G03"),
    "bottom_edge": ("G01", "G02", "G03", "G04", "G05", "G06"),
    "first_noncollinear": ("G01", "G02", "G03", "G04", "G05", "G06", "G07"),
}
RULE_VARIANTS = (
    ("P03", "P03", 1.0),
    ("P04", "P04", 1.0),
    ("P04_scale_0.75", "P04", 0.75),
    ("P04_scale_0.50", "P04", 0.50),
)


@dataclass
class FrozenFit:
    scheme: str
    model: str
    group_ids: tuple
    segment_ids: tuple
    map_locations: tuple
    freeze_ns: int
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    rank: int
    singular_values: np.ndarray
    baseline_length_m: float
    residuals: np.ndarray
    errors: np.ndarray
    converged: bool
    failure_reason: str


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Causally initialize map_from_vins from early known stop locations, freeze it, "
            "and evaluate later P03/P04 causal three-nearest UWB dP corrections."
        )
    )
    parser.add_argument("--replay-trajectory", required=True, type=Path)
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


def read_raw_measurements(path, start_ns, end_ns, anchors):
    rows = []
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        missing = [field for field in RAW_UWB_FIELDS if field not in header]
        if missing:
            raise ValueError("measurement CSV missing exact raw fields: " + ", ".join(missing))
        indices = {field: header.index(field) for field in RAW_UWB_FIELDS}
        for source_index, raw in enumerate(reader):
            stamp_s = float(raw[indices["header_stamp_s"]])
            stamp_ns = int(round(stamp_s*1e9))
            responder_id = int(raw[indices["responder_id"]])
            measured = float(raw[indices["measured_range_m"]])
            if (responder_id not in anchors or not math.isfinite(stamp_s)
                    or not math.isfinite(measured) or measured <= 0.0):
                continue
            if start_ns <= stamp_ns <= end_ns:
                rows.append({"source_index": source_index, "stamp_s": stamp_s,
                             "stamp_ns": stamp_ns, "responder_id": responder_id,
                             "measured_range_m": measured,
                             "range_error_estimate_m": math.nan})
    rows.sort(key=lambda row: (row["stamp_ns"], row["source_index"]))
    return rows, tuple(header)


def fit_transform(observations, scheme, model, stops):
    vins = np.asarray([item.tag_mean_xy for item in observations])
    map_points = np.asarray([item.group.map_xy for item in observations])
    vins_mean, map_mean = np.mean(vins, axis=0), np.mean(map_points, axis=0)
    vins_centered, map_centered = vins-vins_mean, map_points-map_mean
    singular_values = np.linalg.svd(vins_centered, compute_uv=False)
    rank = int(np.linalg.matrix_rank(vins_centered))
    pairwise = [float(np.linalg.norm(vins[first]-vins[second]))
                for first in range(len(vins)) for second in range(first+1, len(vins))]
    baseline = max(pairwise, default=0.0)
    group_ids = tuple(item.group.group_id for item in observations)
    segment_ids = tuple(segment_id for item in observations for segment_id in item.group.segment_ids)
    freeze_ns = max(stops[segment_id].end_timestamp for segment_id in segment_ids)
    locations = tuple(tuple(map(float, item.group.map_xy)) for item in observations)
    if len(observations) < 2 or baseline <= 1e-9:
        return FrozenFit(scheme, model, group_ids, segment_ids, locations, freeze_ns,
                         math.nan, np.full((2, 2), math.nan), np.full(2, math.nan),
                         rank, singular_values, baseline, np.empty((0, 2)), np.empty(0),
                         False, "fewer than two distinct VINS control locations")
    covariance = map_centered.T @ vins_centered / len(vins)
    u_matrix, covariance_singular, vt_matrix = np.linalg.svd(covariance)
    correction = np.eye(2)
    if np.linalg.det(u_matrix @ vt_matrix) < 0:
        correction[-1, -1] = -1
    rotation = u_matrix @ correction @ vt_matrix
    if model == "SE2":
        scale = 1.0
    else:
        denominator = float(np.mean(np.sum(vins_centered*vins_centered, axis=1)))
        scale = float(np.sum(covariance_singular*np.diag(correction))/denominator)
    translation = map_mean-scale*(rotation @ vins_mean)
    predicted = scale*(vins @ rotation.T)+translation
    residuals = predicted-map_points
    errors = np.linalg.norm(residuals, axis=1)
    valid = (math.isfinite(scale) and scale > 0 and np.all(np.isfinite(rotation))
             and np.all(np.isfinite(translation)) and np.linalg.det(rotation) > 0)
    reason = "" if valid else "non-finite or improper similarity transform"
    return FrozenFit(scheme, model, group_ids, segment_ids, locations, freeze_ns,
                     scale, rotation, translation, rank, singular_values, baseline,
                     residuals, errors, valid, reason)


def sim2_dict(fit):
    rotation_3d = np.eye(3)
    rotation_3d[:2, :2] = fit.rotation
    return {"scale": fit.scale, "rotation": fit.rotation,
            "translation": fit.translation, "rotation_3d": rotation_3d}


def build_updates(replay, fit, lever, measurements, anchors, end_ns, tag_height, max_age):
    sim2 = sim2_dict(fit)
    indices = np.nonzero((replay["timestamps_ns"] > fit.freeze_ns)
                         & (replay["timestamps_ns"] <= end_ns))[0]
    histories = {responder_id: deque(maxlen=dp_solver.HISTORY_SIZE)
                 for responder_id in dp_solver.RESPONDER_IDS}
    pointer = 0
    while pointer < len(measurements) and measurements[pointer]["stamp_ns"] <= fit.freeze_ns:
        measurement = measurements[pointer]
        histories[measurement["responder_id"]].append(measurement)
        pointer += 1
    last_used, use_counts = {}, Counter()
    repeated_occurrences = 0
    updates = []
    for update_index, trajectory_index in enumerate(indices):
        target_ns = int(replay["timestamps_ns"][trajectory_index])
        while pointer < len(measurements) and measurements[pointer]["stamp_ns"] <= target_ns:
            measurement = measurements[pointer]
            histories[measurement["responder_id"]].append(measurement)
            pointer += 1
        position, quaternion = replay["positions"][trajectory_index], replay["quaternions"][trajectory_index]
        tag_xy = dp_solver.tag_xy_map(position, quaternion, sim2, lever)
        associated = []
        for responder_id in dp_solver.RESPONDER_IDS:
            if not histories[responder_id]:
                continue
            source = histories[responder_id][-1]
            age_s = (target_ns-source["stamp_ns"])*1e-9
            if age_s < 0 or age_s > max_age:
                continue
            source_pose = heldout.causal_interpolated_pose(replay, source["stamp_ns"], target_ns)
            if source_pose is None:
                continue
            source_tag = dp_solver.tag_xy_map(source_pose[0], source_pose[1], sim2, lever)
            target_prediction = float(dp_solver.predicted_ranges(
                tag_xy, tag_height, (responder_id,), anchors)[0])
            source_prediction = float(dp_solver.predicted_ranges(
                source_tag, tag_height, (responder_id,), anchors)[0])
            repeated = last_used.get(responder_id) == source["source_index"]
            repeated_occurrences += int(repeated)
            last_used[responder_id] = source["source_index"]
            use_counts[source["source_index"]] += 1
            item = dict(source)
            item.update({"age_s": age_s, "target_predicted_range_m": target_prediction,
                         "source_predicted_range_m": source_prediction,
                         "adjusted_range_m": source["measured_range_m"]
                         + target_prediction-source_prediction,
                         "repeated_from_previous_update": repeated})
            associated.append(item)
        updates.append({"update_index": update_index, "target_stamp_ns": target_ns,
                        "target_stamp_s": target_ns*1e-9, "replay_tag": tag_xy,
                        "associated": associated})
    reuse = {"repeated_use_occurrence_count": repeated_occurrences,
             "distinct_measurements_used_more_than_once": sum(value > 1 for value in use_counts.values()),
             "maximum_use_count_of_one_measurement": max(use_counts.values(), default=0),
             "distinct_used_measurement_count": len(use_counts)}
    return updates, reuse


def apply_fixed_rules(updates, anchors, tag_height):
    profiles = {item["name"]: item for item in dp_solver.RULE_PROFILES}
    previous = {"P03": np.zeros(2), "P04": np.zeros(2)}
    rows = []
    for update in updates:
        candidate_update, bundle = heldout.solution_candidates_allow_missing_causal(
            update, "causal_predicted_change", anchors, tag_height)
        associated_count = len(bundle["anchor_ids"])
        for profile_name in ("P03", "P04"):
            profile = profiles[profile_name]
            solution = dp_solver.choose_solution(candidate_update, bundle, "three_nearest",
                                                 profile, anchors, tag_height)
            accepted, reason, estimated = False, "solver_unavailable", np.zeros(2)
            support, condition, gdop, candidate_change = 0, math.nan, math.nan, math.nan
            solver_ids = ()
            before = (dp_solver.predicted_ranges(update["replay_tag"], tag_height,
                                                  bundle["anchor_ids"], anchors)-bundle["ranges"]
                      if associated_count else np.empty(0))
            after = before.copy()
            if solution is not None:
                candidate = solution["dp"]
                support, condition, gdop = solution["support_count"], solution["condition"], solution["gdop"]
                solver_ids = solution["solver_anchor_ids"]
                candidate_change = float(np.linalg.norm(candidate-previous[profile_name]))
                if support < profile["minimum_support"]:
                    reason = "insufficient_support"
                elif np.linalg.norm(candidate) > profile["max_dp_norm_m"]:
                    reason = "dp_norm_limit"
                elif candidate_change > profile["max_adjacent_dp_change_m"]:
                    reason = "dp_change_limit"
                else:
                    accepted, reason, estimated = True, "accepted", candidate.copy()
                    previous[profile_name] = candidate.copy()
                    after = solution["residuals"]
            for rule_name, source_profile, alpha in RULE_VARIANTS:
                if source_profile != profile_name:
                    continue
                applied = alpha*estimated if accepted else np.zeros(2)
                rows.append({
                    "rule": rule_name, "profile": profile_name, "alpha": alpha,
                    "update_index": update["update_index"], "target_stamp_ns": update["target_stamp_ns"],
                    "associated_anchor_count": associated_count, "attempted": associated_count >= 3,
                    "success": accepted, "reason": reason, "support_count": support,
                    "solver_responder_ids": ";".join(map(str, solver_ids)),
                    "condition": condition, "gdop": gdop,
                    "candidate_change_m": candidate_change,
                    "estimated_dp_x_m": float(estimated[0]), "estimated_dp_y_m": float(estimated[1]),
                    "applied_dp_x_m": float(applied[0]), "applied_dp_y_m": float(applied[1]),
                    "applied_dp_norm_m": float(np.linalg.norm(applied)),
                    "residual_before_rmse_m": float(math.sqrt(np.mean(before*before))) if before.size else math.nan,
                    "residual_after_rmse_m": float(math.sqrt(np.mean(after*after))) if after.size else math.nan,
                    "baseline_tag_x": update["replay_tag"][0], "baseline_tag_y": update["replay_tag"][1],
                })
    return rows


def map_for_segment(groups):
    return {segment_id: tuple(map(float, group.map_xy))
            for group in groups for segment_id in group.segment_ids}


def segment_for_timestamp(timestamp, stops):
    for segment_id in range(3, 32):
        window = stops[segment_id]
        if window.start_timestamp <= timestamp <= window.end_timestamp:
            return segment_id
    return None


def attach_evaluation(rows, stops, segment_maps, common_start_ns):
    output = []
    for row in rows:
        segment_id = segment_for_timestamp(row["target_stamp_ns"], stops)
        if segment_id is None:
            continue
        actual = np.asarray(segment_maps[segment_id])
        baseline = np.asarray([row["baseline_tag_x"], row["baseline_tag_y"]])
        corrected = baseline+np.asarray([row["applied_dp_x_m"], row["applied_dp_y_m"]])
        baseline_error = float(np.linalg.norm(baseline-actual))
        corrected_error = float(np.linalg.norm(corrected-actual))
        item = dict(row)
        item.update({"segment_id": segment_id, "map_x": actual[0], "map_y": actual[1],
                     "corrected_tag_x": corrected[0], "corrected_tag_y": corrected[1],
                     "baseline_error_m": baseline_error, "corrected_error_m": corrected_error,
                     "baseline_error_x_m": baseline[0]-actual[0],
                     "baseline_error_y_m": baseline[1]-actual[1],
                     "corrected_error_x_m": corrected[0]-actual[0],
                     "corrected_error_y_m": corrected[1]-actual[1],
                     "improvement_m": baseline_error-corrected_error,
                     "common_future": row["target_stamp_ns"] > common_start_ns})
        output.append(item)
    return output


def distribution(values, prefix):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {f"{prefix}_{key}": math.nan for key in
                ("mean", "median", "rmse", "p90", "p95", "p99", "maximum")}
    return {f"{prefix}_mean": float(np.mean(values)),
            f"{prefix}_median": float(np.median(values)),
            f"{prefix}_rmse": float(math.sqrt(np.mean(values*values))),
            f"{prefix}_p90": float(np.percentile(values, 90)),
            f"{prefix}_p95": float(np.percentile(values, 95)),
            f"{prefix}_p99": float(np.percentile(values, 99)),
            f"{prefix}_maximum": float(np.max(values))}


def summarize(rows):
    baseline = [row["baseline_error_m"] for row in rows]
    corrected = [row["corrected_error_m"] for row in rows]
    improvement = np.asarray([row["improvement_m"] for row in rows])
    success = [row for row in rows if row["success"]]
    counts = Counter(row["associated_anchor_count"] for row in rows)
    result = {"update_count": len(rows), "dp_attempt_count": sum(row["attempted"] for row in rows),
              "dp_success_count": len(success), "fallback_count": len(rows)-len(success),
              "coverage": len(success)/len(rows) if rows else math.nan,
              "improved_count": int(np.sum(improvement > 1e-12)),
              "equal_count": int(np.sum(np.abs(improvement) <= 1e-12)),
              "degraded_count": int(np.sum(improvement < -1e-12)),
              "degraded_over_0_25_count": int(np.sum(improvement < -0.25)),
              "degraded_over_0_50_count": int(np.sum(improvement < -0.50)),
              "degraded_over_1_00_count": int(np.sum(improvement < -1.00)),
              "improved_fraction": float(np.mean(improvement > 1e-12)) if len(improvement) else math.nan,
              "equal_fraction": float(np.mean(np.abs(improvement) <= 1e-12)) if len(improvement) else math.nan,
              "degraded_fraction": float(np.mean(improvement < -1e-12)) if len(improvement) else math.nan,
              "mean_improvement_m": float(np.mean(improvement)) if len(improvement) else math.nan,
              "mean_baseline_error_x_m": float(np.mean([row.get("baseline_error_x_m", math.nan) for row in rows])) if rows else math.nan,
              "mean_baseline_error_y_m": float(np.mean([row.get("baseline_error_y_m", math.nan) for row in rows])) if rows else math.nan,
              "mean_corrected_error_x_m": float(np.mean([row.get("corrected_error_x_m", math.nan) for row in rows])) if rows else math.nan,
              "mean_corrected_error_y_m": float(np.mean([row.get("corrected_error_y_m", math.nan) for row in rows])) if rows else math.nan,
              **{f"associated_{index}_count": counts[index] for index in range(7)}}
    result.update(distribution(baseline, "baseline_error_m"))
    result.update(distribution(corrected, "corrected_error_m"))
    result.update(distribution([row["applied_dp_norm_m"] for row in success], "dp_norm_m"))
    result.update(distribution([row.get("candidate_change_m", math.nan) for row in success
                                if math.isfinite(row.get("candidate_change_m", math.nan))], "successful_dp_change_m"))
    result.update(distribution([row.get("residual_before_rmse_m", math.nan) for row in rows
                                if math.isfinite(row.get("residual_before_rmse_m", math.nan))], "uwb_residual_before_rmse_m"))
    result.update(distribution([row.get("residual_after_rmse_m", math.nan) for row in rows
                                if math.isfinite(row.get("residual_after_rmse_m", math.nan))], "uwb_residual_after_rmse_m"))
    return result


def grouped_statistics(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return [{**dict(zip(keys, key)), **summarize(group)} for key, group in sorted(groups.items())]


def equal_unit_summary(rows, unit_key):
    units = defaultdict(list)
    for row in rows:
        units[row[unit_key]].append(row)
    unit_stats = [summarize(group) for group in units.values()]
    keys = ("coverage", "improved_fraction", "equal_fraction", "degraded_fraction",
            "baseline_error_m_rmse", "corrected_error_m_rmse", "mean_improvement_m")
    result = {"equal_unit_count": len(unit_stats)}
    for key in keys:
        values = [item[key] for item in unit_stats if math.isfinite(item[key])]
        result[key] = float(np.mean(values)) if values else math.nan
    return result


def write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def yaml_safe(value):
    if isinstance(value, dict):
        return {yaml_safe(key): yaml_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [yaml_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_fit_yaml(path, fit, hashes):
    payload = {"transform_direction": "map_from_vins", "model": fit.model,
               "scale": fit.scale if fit.converged else None,
               "rotation_matrix": fit.rotation.tolist() if fit.converged else None,
               "yaw_deg": math.degrees(math.atan2(fit.rotation[1, 0], fit.rotation[0, 0])) if fit.converged else None,
               "translation_xy_m": fit.translation.tolist() if fit.converged else None,
               "initialization_segment_ids": list(fit.segment_ids),
               "initialization_map_locations": [list(item) for item in fit.map_locations],
               "initialization_end_stamp_ns": fit.freeze_ns,
               "frozen_after_initialization": True, "causal": True,
               "centered_rank": fit.rank, "singular_values": fit.singular_values.tolist(),
               "baseline_length_m": fit.baseline_length_m,
               "fit_rmse_m": float(math.sqrt(np.mean(fit.errors*fit.errors))) if fit.errors.size else None,
               "converged": fit.converged, "failure_reason": fit.failure_reason,
               "input_hashes": hashes}
    with path.open("w") as stream:
        yaml.safe_dump(yaml_safe(payload), stream, sort_keys=False, allow_unicode=True)


def main():
    args = build_parser().parse_args()
    if not math.isfinite(args.tag_height_m) or not math.isfinite(args.max_age_s) or args.max_age_s <= 0:
        raise ValueError("tag height must be finite and max age finite positive")
    paths = {"replay_trajectory": require_file(args.replay_trajectory, "Replay trajectory"),
             "measurements": require_file(args.measurements, "UWB measurements"),
             "stops": require_file(args.stops, "stops"),
             "control_points": require_file(args.control_points, "control points"),
             "anchors": require_file(args.anchors, "anchors")}
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise ValueError(f"output directory exists; refusing overwrite: {output_dir}")
    hashes = {key: sha256_file(path) for key, path in paths.items()}
    replay_fit = stop_fit.read_trajectory(paths["replay_trajectory"])
    replay = dp_solver.load_trajectory(paths["replay_trajectory"], "Replay")
    stops = stop_fit.read_stops(paths["stops"])
    lever, groups, excluded = stop_fit.read_controls(paths["control_points"])
    anchor_lever, anchors = dp_solver.load_anchors(paths["anchors"])
    if not np.array_equal(lever, anchor_lever) or excluded != [1, 2]:
        raise ValueError("control and anchor lever definitions disagree")
    expected = {"G01": ((3, 4), (2.0, 3.0)), "G02": ((5, 6, 7, 8), (5.0, 3.0)),
                "G03": ((9, 10), (9.5, 3.0)), "G06": ((17, 18), (32.0, 3.0)),
                "G07": ((19, 20, 21), (45.373, 6.346))}
    by_group = {group.group_id: group for group in groups}
    for group_id, (segments_expected, map_expected) in expected.items():
        group = by_group[group_id]
        if group.segment_ids != segments_expected or not np.array_equal(group.map_xy, map_expected):
            raise ValueError(f"control YAML does not match required definition for {group_id}")
    all_segments = stop_fit.extract_segments(replay_fit, stops, range(3, 32), lever)
    all_observations = stop_fit.combine_groups(groups, all_segments)
    observations_by_group = {item.group.group_id: item for item in all_observations}
    group_by_segment = {segment_id: group for group in groups for segment_id in group.segment_ids}

    observation_rows = []
    for segment_id, segment in sorted(all_segments.items()):
        window = stops[segment_id]
        begin = int(np.searchsorted(replay_fit.timestamps, window.start_timestamp, side="left"))
        end = int(np.searchsorted(replay_fit.timestamps, window.end_timestamp, side="right"))
        body_samples = replay_fit.positions[begin:end]
        group = group_by_segment[segment_id]
        observation_rows.append({"segment_id": segment_id, "group_id": group.group_id,
                                 "map_x": group.map_xy[0], "map_y": group.map_xy[1],
                                 "sample_count": segment.sample_count,
                                 "start_timestamp": segment.actual_first_timestamp,
                                 "end_timestamp": segment.actual_last_timestamp,
                                 "body_vins_mean_x": float(np.mean(body_samples[:, 0])),
                                 "body_vins_mean_y": float(np.mean(body_samples[:, 1])),
                                 "body_vins_mean_z": float(np.mean(body_samples[:, 2])),
                                 "body_vins_median_x": float(np.median(body_samples[:, 0])),
                                 "body_vins_median_y": float(np.median(body_samples[:, 1])),
                                 "body_vins_median_z": float(np.median(body_samples[:, 2])),
                                 "body_vins_std_x": float(np.std(body_samples[:, 0])),
                                 "body_vins_std_y": float(np.std(body_samples[:, 1])),
                                 "body_vins_std_z": float(np.std(body_samples[:, 2])),
                                 "tag_vins_mean_x": float(np.mean(segment.tag_samples_xy[:, 0])),
                                 "tag_vins_mean_y": float(np.mean(segment.tag_samples_xy[:, 1])),
                                 "tag_vins_median_x": float(np.median(segment.tag_samples_xy[:, 0])),
                                 "tag_vins_median_y": float(np.median(segment.tag_samples_xy[:, 1])),
                                 "tag_vins_std_x": float(np.std(segment.tag_samples_xy[:, 0])),
                                 "tag_vins_std_y": float(np.std(segment.tag_samples_xy[:, 1]))})

    fits = []
    for scheme, group_ids in SCHEMES.items():
        observations = [observations_by_group[group_id] for group_id in group_ids]
        for model in ("SE2", "Sim2"):
            fits.append(fit_transform(observations, scheme, model, stops))
    common_start_ns = next(fit.freeze_ns for fit in fits
                           if fit.scheme == "first_noncollinear" and fit.model == "Sim2")
    end_ns = stops[31].end_timestamp
    measurements, measurement_header = read_raw_measurements(
        paths["measurements"],
        min(fit.freeze_ns for fit in fits)-int(math.ceil(args.max_age_s*1e9)),
        end_ns, anchors)

    fit_rows, residual_rows, raw_decisions, reuse_by_fit = [], [], [], {}
    for fit in fits:
        fit_rows.append({"scheme": fit.scheme, "model": fit.model,
                         "group_ids": ";".join(fit.group_ids),
                         "segment_ids": ";".join(map(str, fit.segment_ids)),
                         "map_locations": ";".join(f"{x},{y}" for x, y in fit.map_locations),
                         "freeze_stamp_ns": fit.freeze_ns, "scale": fit.scale,
                         "yaw_deg": math.degrees(math.atan2(fit.rotation[1, 0], fit.rotation[0, 0])),
                         "translation_x": fit.translation[0], "translation_y": fit.translation[1],
                         "det_rotation": np.linalg.det(fit.rotation), "centered_rank": fit.rank,
                         "singular_values": ";".join(map(str, fit.singular_values)),
                         "baseline_length_m": fit.baseline_length_m,
                         "fit_rmse_m": math.sqrt(np.mean(fit.errors*fit.errors)),
                         "converged": fit.converged, "failure_reason": fit.failure_reason})
        for index, group_id in enumerate(fit.group_ids):
            residual_rows.append({"scheme": fit.scheme, "model": fit.model,
                                  "group_id": group_id, "residual_x_m": fit.residuals[index, 0],
                                  "residual_y_m": fit.residuals[index, 1], "error_norm_m": fit.errors[index]})
        if not fit.converged:
            continue
        updates, reuse = build_updates(replay, fit, lever, measurements, anchors, end_ns,
                                       args.tag_height_m, args.max_age_s)
        reuse_by_fit[f"{fit.scheme}_{fit.model}"] = reuse
        decisions = apply_fixed_rules(updates, anchors, args.tag_height_m)
        own_split_ns = fit.freeze_ns+int(0.6*(end_ns-fit.freeze_ns))
        common_split_ns = common_start_ns+int(0.6*(end_ns-common_start_ns))
        for row in decisions:
            row.update({"scheme": fit.scheme, "model": fit.model,
                        "freeze_stamp_ns": fit.freeze_ns,
                        "own_time_phase": "first_60_percent" if row["target_stamp_ns"] <= own_split_ns else "last_40_percent",
                        "common_time_phase": "first_60_percent" if row["target_stamp_ns"] <= common_split_ns else "last_40_percent"})
        raw_decisions.extend(decisions)

    # Only after every transform is frozen and every UWB/dP decision is complete,
    # attach the held-out stop coordinates for independent evaluation.
    segment_maps = map_for_segment(groups)
    all_decisions = attach_evaluation(raw_decisions, stops, segment_maps, common_start_ns)

    baseline_rows = []
    for fit in fits:
        selected = [row for row in all_decisions if row["scheme"] == fit.scheme
                    and row["model"] == fit.model and row["rule"] == "P03"]
        seen = set()
        for row in selected:
            key = row["target_stamp_ns"]
            if key in seen:
                continue
            seen.add(key)
            baseline_rows.append({"scheme": fit.scheme, "model": fit.model,
                                  "target_stamp_ns": key, "segment_id": row["segment_id"],
                                  "map_x": row["map_x"], "map_y": row["map_y"],
                                  "baseline_tag_x": row["baseline_tag_x"],
                                  "baseline_tag_y": row["baseline_tag_y"],
                                  "baseline_error_m": row["baseline_error_m"],
                                  "common_future": row["common_future"]})

    rule_comparison = []
    scopes = {
        "own_future_all": all_decisions,
        "own_future_first_60_percent": [row for row in all_decisions if row["own_time_phase"] == "first_60_percent"],
        "own_future_last_40_percent": [row for row in all_decisions if row["own_time_phase"] == "last_40_percent"],
        "common_future_all": [row for row in all_decisions if row["common_future"]],
        "common_future_first_60_percent": [row for row in all_decisions if row["common_future"] and row["common_time_phase"] == "first_60_percent"],
        "common_future_last_40_percent": [row for row in all_decisions if row["common_future"] and row["common_time_phase"] == "last_40_percent"],
    }
    for scope, scope_rows in scopes.items():
        grouped = defaultdict(list)
        for row in scope_rows:
            grouped[(row["scheme"], row["model"], row["rule"])].append(row)
        for key, group in sorted(grouped.items()):
            base = {"scheme": key[0], "model": key[1], "rule": key[2], "scope": scope}
            rule_comparison.append({**base, "aggregation": "update_weighted", **summarize(group)})
            rule_comparison.append({**base, "aggregation": "stop_segment_equal",
                                    **equal_unit_summary(group, "segment_id")})
            location_group = []
            for item in group:
                copied = dict(item); copied["location"] = f"{item['map_x']},{item['map_y']}"
                location_group.append(copied)
            rule_comparison.append({**base, "aggregation": "map_location_equal",
                                    **equal_unit_summary(location_group, "location")})
    baseline_stop = grouped_statistics(
        [{**row, "corrected_error_m": row["baseline_error_m"], "improvement_m": 0.0,
          "success": False, "attempted": False, "applied_dp_norm_m": 0.0,
          "associated_anchor_count": 0} for row in baseline_rows],
        ("scheme", "model", "segment_id"))
    baseline_location = grouped_statistics(
        [{**row, "corrected_error_m": row["baseline_error_m"], "improvement_m": 0.0,
          "success": False, "attempted": False, "applied_dp_norm_m": 0.0,
          "associated_anchor_count": 0, "location": f"{row['map_x']},{row['map_y']}"}
         for row in baseline_rows], ("scheme", "model", "location"))
    dp_stop = grouped_statistics(all_decisions, ("scheme", "model", "rule", "segment_id"))
    for row in all_decisions:
        row["location"] = f"{row['map_x']},{row['map_y']}"
    dp_location = grouped_statistics(all_decisions, ("scheme", "model", "rule", "location"))
    common_rows = [row for row in rule_comparison if row["scope"] == "common_future_all"]

    output_dir.mkdir(parents=True)
    write_csv(output_dir/"early_stop_initialization_observations.csv", observation_rows)
    write_csv(output_dir/"early_stop_initialization_fits.csv", fit_rows)
    write_csv(output_dir/"early_stop_initialization_residuals.csv", residual_rows)
    write_csv(output_dir/"early_stop_baseline_per_stop.csv", baseline_stop)
    write_csv(output_dir/"early_stop_baseline_per_location.csv", baseline_location)
    write_csv(output_dir/"early_stop_dp_per_update.csv", all_decisions)
    write_csv(output_dir/"early_stop_dp_rule_comparison.csv", rule_comparison)
    write_csv(output_dir/"early_stop_dp_per_stop.csv", dp_stop)
    write_csv(output_dir/"early_stop_dp_per_location.csv", dp_location)
    write_csv(output_dir/"early_stop_common_future_comparison.csv", common_rows)
    for fit in fits:
        write_fit_yaml(output_dir/f"map_from_vins_{fit.scheme}_{fit.model.lower()}.yaml", fit, hashes)

    summary = {"inputs": {key: str(path) for key, path in paths.items()},
               "input_hashes": hashes, "trajectory_fields": list(dp_solver.TRAJECTORY_FIELDS),
               "stop_fields": list(stop_fit.STOP_FIELDS),
               "measurement_csv_actual_header": list(measurement_header),
               "measurement_fields_read": list(RAW_UWB_FIELDS),
               "prohibited_derived_fields_used": [],
               "control_point_definition": "uwb_tag_antenna_ground_projection",
               "lever_convention": "P_UWB_IMU is IMU/body origin to UWB tag expressed in body; rotated, never Sim2-scaled",
               "transform_equation": dp_solver.EXPECTED_TRANSFORM_EQUATION,
               "schemes": fit_rows, "common_future_start_ns": common_start_ns,
               "rule_profiles": [item for item in dp_solver.RULE_PROFILES if item["name"] in ("P03", "P04")],
               "rule_variants": [list(item) for item in RULE_VARIANTS],
               "reuse_statistics": reuse_by_fit,
               "control_points_loaded_before_fit_but_only_scheme-listed_early_groups_used": True,
               "later_controls_never_used_to_update_frozen_fit": True,
               "reference_trajectory_used": False,
               "old_replay_sim2_used": False,
               "uwb_estimated_sim2_used": False,
               "rule_comparison": rule_comparison}
    comparison_path = Path("/media/pc/snivy/data/output/2026_07_24_16_22_28_restore_test/evaluate/updated/stop_control_sim2_reference_and_replay/map_from_replay_vins_sim2.yaml")
    if comparison_path.is_file():
        with comparison_path.open() as stream:
            comparison = yaml.safe_load(stream)
        summary["posthoc_full_control_fit_path"] = str(comparison_path)
        summary["posthoc_full_control_fit_sha256"] = sha256_file(comparison_path)
        summary["posthoc_full_control_fit"] = comparison
        summary["posthoc_full_control_fit_used_by_initialization_or_dp"] = False
    with (output_dir/"early_stop_initialization_summary.yaml").open("w") as stream:
        yaml.safe_dump(yaml_safe(summary), stream, sort_keys=False, allow_unicode=True)

    # Plots are post-decision diagnostics only.
    figure, axis = plt.subplots(figsize=(10, 7))
    for fit in fits:
        if fit.model != "Sim2": continue
        points = np.asarray([observations_by_group[group_id].tag_mean_xy for group_id in fit.group_ids])
        mapped = fit.scale*(points @ fit.rotation.T)+fit.translation
        axis.plot(mapped[:, 0], mapped[:, 1], "o-", label=fit.scheme)
    map_points = np.asarray([item.group.map_xy for item in all_observations])
    axis.scatter(map_points[:, 0], map_points[:, 1], marker="x", color="black", label="map controls")
    axis.set_aspect("equal", adjustable="box"); axis.grid(True); axis.legend(); axis.set_title("Causal initialization controls")
    figure.tight_layout(); figure.savefig(output_dir/"early_stop_initialization_trajectory_map.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 5))
    for scheme in SCHEMES:
        rows = [row for row in baseline_stop if row["scheme"] == scheme and row["model"] == "Sim2"]
        axis.plot([row["segment_id"] for row in rows], [row["baseline_error_m_rmse"] for row in rows], "o-", label=scheme)
    axis.grid(True); axis.legend(); axis.set_xlabel("segment"); axis.set_ylabel("baseline RMSE (m)")
    figure.tight_layout(); figure.savefig(output_dir/"early_stop_initialization_error_by_stop.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 6))
    selected = [row for row in common_rows
                if row["model"] == "Sim2" and row["aggregation"] == "update_weighted"]
    labels = [row["scheme"]+"\n"+row["rule"] for row in selected]
    axis.bar(range(len(selected)), [row["corrected_error_m_rmse"] for row in selected])
    axis.set_xticks(range(len(labels))); axis.set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
    axis.set_ylabel("common-future corrected RMSE (m)"); axis.grid(True, axis="y")
    figure.tight_layout(); figure.savefig(output_dir/"early_stop_common_future_rmse.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 8))
    sample = [row for row in all_decisions if row["common_future"] and row["model"] == "Sim2"]
    for rule in ("P03", "P04", "P04_scale_0.75", "P04_scale_0.50"):
        values = [row for row in sample if row["rule"] == rule]
        axis.scatter([row["baseline_error_m"] for row in values][::20],
                     [row["corrected_error_m"] for row in values][::20], s=4, alpha=.4, label=rule)
    limit = axis.get_xlim()[1]; axis.plot([0, limit], [0, limit], "k--"); axis.legend(); axis.grid(True)
    axis.set_xlabel("baseline error (m)"); axis.set_ylabel("corrected error (m)")
    figure.tight_layout(); figure.savefig(output_dir/"early_stop_dp_before_after.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 5))
    for rule in ("P03", "P04", "P04_scale_0.75", "P04_scale_0.50"):
        values = [row for row in sample if row["rule"] == rule and row["scheme"] == "first_noncollinear"]
        axis.scatter([(row["target_stamp_ns"]-common_start_ns)*1e-9 for row in values][::10],
                     [row["improvement_m"] for row in values][::10], s=4, alpha=.5, label=rule)
    axis.axhline(0, color="black"); axis.grid(True); axis.legend(); axis.set_ylabel("improvement (m)")
    axis.set_xlabel("time after common future start (s)"); figure.tight_layout()
    figure.savefig(output_dir/"early_stop_dp_improvement_vs_time.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5))
    returns = [row for row in dp_stop if int(row["segment_id"]) in (29, 30, 31) and row["model"] == "Sim2"]
    labels = [row["scheme"]+"\n"+row["rule"]+f"\nS{row['segment_id']}" for row in returns]
    axis.bar(range(len(returns)), [row["corrected_error_m_rmse"] for row in returns])
    axis.set_xticks(range(len(labels))); axis.set_xticklabels(labels, rotation=80, ha="right", fontsize=6)
    axis.set_ylabel("return corrected RMSE (m)"); axis.grid(True, axis="y"); figure.tight_layout()
    figure.savefig(output_dir/"early_stop_return_position_error.png", dpi=160); plt.close(figure)

    print("Input hashes:")
    for key, value in hashes.items(): print(f"  {key}: {value}")
    print("Raw UWB fields read:", ", ".join(RAW_UWB_FIELDS))
    for row in fit_rows:
        print(row["scheme"], row["model"], "segments=", row["segment_ids"],
              "freeze=", row["freeze_stamp_ns"], "rank=", row["centered_rank"],
              "singular=", row["singular_values"], "scale=", row["scale"],
              "yaw=", row["yaw_deg"], "rmse=", row["fit_rmse_m"])
    print("Output directory:", output_dir)


if __name__ == "__main__":
    main()
