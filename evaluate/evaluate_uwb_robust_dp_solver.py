#!/usr/bin/env python3
"""Offline evaluation of causal 2-D UWB corrections for Replay VINS."""

import argparse
import csv
import hashlib
import itertools
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
import yaml


TRAJECTORY_FIELDS = (
    "timestamp_ns", "Px", "Py", "Pz", "Qw", "Qx", "Qy", "Qz", "Vx", "Vy", "Vz"
)
MEASUREMENT_FIELDS = (
    "header_stamp_s", "responder_id", "measured_range_m",
    "replay_predicted_range_m", "range_error_estimate_m",
)
RESPONDER_IDS = (101, 103, 104, 105, 106, 107)
HISTORY_SIZE = 4
MODES = ("three_nearest", "subset_consensus", "robust_all")
COMPENSATIONS = ("uncompensated", "causal_predicted_change")
EXPECTED_TRANSFORM_EQUATION = (
    "map_xy = scale_map_per_vins * R_map_vins * vins_xy + t_map_vins"
)

# Explicit comparison profiles only. No profile is selected or recommended.
RULE_PROFILES = (
    {"name": "P01", "validation_residual_threshold_m": 0.25,
     "max_dp_norm_m": 0.50, "max_adjacent_dp_change_m": 0.25, "minimum_support": 3},
    {"name": "P02", "validation_residual_threshold_m": 0.50,
     "max_dp_norm_m": 1.00, "max_adjacent_dp_change_m": 0.50, "minimum_support": 3},
    {"name": "P03", "validation_residual_threshold_m": 1.00,
     "max_dp_norm_m": 2.00, "max_adjacent_dp_change_m": 1.00, "minimum_support": 3},
    {"name": "P04", "validation_residual_threshold_m": 2.00,
     "max_dp_norm_m": 5.00, "max_adjacent_dp_change_m": 2.00, "minimum_support": 3},
    {"name": "P05", "validation_residual_threshold_m": 0.50,
     "max_dp_norm_m": 2.00, "max_adjacent_dp_change_m": 1.00, "minimum_support": 4},
    {"name": "P06", "validation_residual_threshold_m": 1.00,
     "max_dp_norm_m": 5.00, "max_adjacent_dp_change_m": 2.00, "minimum_support": 4},
)


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Simulate causal two-dimensional UWB dP solutions at Replay VINS update times. "
            "Reference is attached only after all acceptance decisions for consistency evaluation."
        )
    )
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--reference-trajectory", required=True, type=Path)
    parser.add_argument("--reference-sim2", required=True, type=Path)
    parser.add_argument("--replay-trajectory", required=True, type=Path)
    parser.add_argument("--replay-sim2", required=True, type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--start-stamp-ns", required=True, type=int)
    parser.add_argument("--end-stamp-ns", required=True, type=int)
    parser.add_argument("--tag-height-m", required=True, type=float)
    parser.add_argument("--max-age-s", required=True, type=float)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_equation(value):
    return "".join(str(value).split())


def normalize_quaternion(quaternion, label):
    quaternion = np.asarray(quaternion, dtype=float)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError(f"{label} must contain four finite WXYZ values")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError(f"{label} has zero norm")
    return quaternion / norm


def quaternion_to_rotation(quaternion):
    w, x, y, z = normalize_quaternion(quaternion, "quaternion")
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ], dtype=float)


def slerp(first, second, fraction):
    first = normalize_quaternion(first, "SLERP first quaternion")
    second = normalize_quaternion(second, "SLERP second quaternion")
    dot = float(np.dot(first, second))
    if dot < 0:
        second = -second
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return normalize_quaternion(first + fraction * (second - first), "SLERP result")
    theta = math.acos(dot)
    sine = math.sin(theta)
    return (math.sin((1-fraction)*theta) / sine * first
            + math.sin(fraction*theta) / sine * second)


def load_trajectory(path, label):
    timestamps, positions, quaternions = [], [], []
    with path.open(newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream), start=1):
            if len(row) == 12 and row[-1] == "":
                row = row[:-1]
            if len(row) != 11:
                raise ValueError(f"{label} line {line_number} does not have 11 fields")
            timestamp = int(row[0])
            values = np.asarray([float(value) for value in row[1:]], dtype=float)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{label} line {line_number} contains non-finite data")
            timestamps.append(timestamp)
            positions.append(values[:3])
            quaternions.append(normalize_quaternion(values[3:7], f"{label} line {line_number}"))
    timestamps = np.asarray(timestamps, dtype=np.int64)
    if len(timestamps) < 2 or np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"{label} timestamps must be strictly increasing")
    return {
        "timestamps_ns": timestamps,
        "positions": np.asarray(positions),
        "quaternions": np.asarray(quaternions),
    }


def load_sim2(path, label):
    with path.open() as stream:
        data = yaml.safe_load(stream)
    if data.get("transform_direction") != "map_from_vins":
        raise ValueError(f"{label} Sim(2) has wrong transform_direction")
    if normalize_equation(data.get("transform_equation", "")) != normalize_equation(
        EXPECTED_TRANSFORM_EQUATION
    ):
        raise ValueError(f"{label} Sim(2) has wrong transform equation")
    scale = float(data["scale_map_per_vins"])
    rotation = np.asarray(data["R_map_vins"], dtype=float)
    translation = np.asarray(data["t_map_vins"], dtype=float)
    if (not math.isfinite(scale) or scale <= 0 or rotation.shape != (2, 2)
            or translation.shape != (2,) or not np.all(np.isfinite(rotation))
            or not np.all(np.isfinite(translation))):
        raise ValueError(f"{label} Sim(2) is invalid")
    if np.linalg.det(rotation) <= 0 or not np.allclose(rotation.T @ rotation, np.eye(2), atol=1e-8):
        raise ValueError(f"{label} R_map_vins is not a proper rotation")
    rotation_3d = np.eye(3)
    rotation_3d[:2, :2] = rotation
    return {"scale": scale, "rotation": rotation, "translation": translation,
            "rotation_3d": rotation_3d}


def load_anchors(path):
    with path.open() as stream:
        data = yaml.safe_load(stream)
    if data.get("anchor_frame") != "map":
        raise ValueError("anchors must use anchor_frame: map")
    lever = np.asarray(data["P_UWB_IMU"], dtype=float)
    if lever.shape != (3,) or not np.array_equal(lever, np.array([-0.3, 0.0, 0.0])):
        raise ValueError("P_UWB_IMU must be exactly [-0.3, 0.0, 0.0]")
    anchors = {}
    for responder_id in RESPONDER_IDS:
        raw = data["anchors"].get(responder_id, data["anchors"].get(str(responder_id)))
        anchor = np.asarray(raw, dtype=float)
        if anchor.shape != (3,) or not np.all(np.isfinite(anchor)):
            raise ValueError(f"anchor {responder_id} is invalid")
        anchors[responder_id] = anchor
    return lever, anchors


def load_measurements(path, start_ns, end_ns):
    rows = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = [field for field in MEASUREMENT_FIELDS if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError("measurement CSV missing exact fields: " + ", ".join(missing))
        for source_index, raw in enumerate(reader):
            stamp_s = float(raw["header_stamp_s"])
            stamp_ns = int(round(stamp_s * 1e9))
            responder_id = int(raw["responder_id"])
            measured = float(raw["measured_range_m"])
            predicted = float(raw["replay_predicted_range_m"])
            error_estimate = float(raw["range_error_estimate_m"])
            if not all(math.isfinite(value) for value in (stamp_s, measured, predicted, error_estimate)):
                raise ValueError(f"measurement row {source_index + 2} has non-finite required values")
            if responder_id not in RESPONDER_IDS or measured <= 0:
                raise ValueError(f"measurement row {source_index + 2} is not a valid known responder range")
            if start_ns <= stamp_ns <= end_ns:
                rows.append({"source_index": source_index, "stamp_s": stamp_s,
                             "stamp_ns": stamp_ns, "responder_id": responder_id,
                             "measured_range_m": measured,
                             "source_predicted_range_m": predicted,
                             "range_error_estimate_m": error_estimate})
    rows.sort(key=lambda row: (row["stamp_ns"], row["source_index"]))
    if not rows:
        raise ValueError("no measurement lies in the requested interval")
    return rows


def interpolate_pose(trajectory, target_ns):
    stamps = trajectory["timestamps_ns"]
    index = int(np.searchsorted(stamps, target_ns, side="left"))
    if index < len(stamps) and int(stamps[index]) == target_ns:
        return trajectory["positions"][index].copy(), trajectory["quaternions"][index].copy()
    if index == 0 or index == len(stamps):
        return None
    left, right = index - 1, index
    fraction = (target_ns - int(stamps[left])) / float(int(stamps[right]) - int(stamps[left]))
    position = ((1-fraction) * trajectory["positions"][left]
                + fraction * trajectory["positions"][right])
    quaternion = slerp(trajectory["quaternions"][left],
                       trajectory["quaternions"][right], fraction)
    return position, quaternion


def tag_xy_map(position, quaternion, sim2, lever):
    body_map = sim2["scale"] * (sim2["rotation"] @ position[:2]) + sim2["translation"]
    lever_map = sim2["rotation_3d"] @ quaternion_to_rotation(quaternion) @ lever
    return body_map + lever_map[:2]


def predicted_ranges(tag_xy, tag_height, anchor_ids, anchors, dp=None):
    if dp is None:
        dp = np.zeros(2)
    values = []
    for responder_id in anchor_ids:
        anchor = anchors[responder_id]
        horizontal = tag_xy + dp - anchor[:2]
        values.append(math.sqrt(float(horizontal @ horizontal)
                                + (tag_height - anchor[2]) ** 2))
    return np.asarray(values)


def geometry_metrics(tag_xy, tag_height, anchor_ids, anchors, dp):
    jacobian = []
    for responder_id in anchor_ids:
        anchor = anchors[responder_id]
        difference = tag_xy + dp - anchor[:2]
        distance = math.sqrt(float(difference @ difference) + (tag_height-anchor[2])**2)
        if distance <= 1e-12:
            return math.inf, math.inf, 0
        jacobian.append(difference / distance)
    jacobian = np.asarray(jacobian)
    information = jacobian.T @ jacobian
    rank = int(np.linalg.matrix_rank(information, tol=1e-10))
    if rank < 2:
        return math.inf, math.inf, rank
    condition = float(np.linalg.cond(information))
    gdop = float(math.sqrt(np.trace(np.linalg.inv(information))))
    return condition, gdop, rank


def solve_dp(tag_xy, tag_height, anchor_ids, ranges, anchors, robust=False,
             error_estimates=None):
    anchor_ids = tuple(anchor_ids)
    ranges = np.asarray(ranges, dtype=float)

    def residual(dp):
        return predicted_ranges(tag_xy, tag_height, anchor_ids, anchors, dp) - ranges

    initial_residual = residual(np.zeros(2))
    robust_scale = None
    loss = "linear"
    if robust:
        median = float(np.median(initial_residual))
        mad = float(np.median(np.abs(initial_residual - median)))
        estimate_scale = 0.0
        if error_estimates is not None:
            finite_positive = [value for value in error_estimates
                               if math.isfinite(value) and value > 0]
            if finite_positive:
                estimate_scale = float(np.median(finite_positive))
        robust_scale = max(1.4826 * mad, estimate_scale, 1e-6)
        loss = "soft_l1"
    result = least_squares(residual, np.zeros(2), method="trf", loss=loss,
                           f_scale=1.0 if robust_scale is None else robust_scale,
                           max_nfev=100, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    dp = np.asarray(result.x, dtype=float)
    success = bool(result.success and np.all(np.isfinite(dp)))
    condition, gdop, rank = geometry_metrics(tag_xy, tag_height, anchor_ids, anchors, dp)
    if rank < 2:
        success = False
    return {"success": success, "dp": dp, "solver_anchor_ids": anchor_ids,
            "condition": condition, "gdop": gdop, "rank": rank,
            "cost": float(result.cost), "nfev": int(result.nfev),
            "robust_scale_m": robust_scale}


def build_replay_updates(replay, replay_sim2, lever, measurements, anchors,
                         start_ns, end_ns, tag_height, max_age):
    indices = np.nonzero((replay["timestamps_ns"] >= start_ns)
                         & (replay["timestamps_ns"] <= end_ns))[0]
    histories = {responder_id: deque(maxlen=HISTORY_SIZE) for responder_id in RESPONDER_IDS}
    pointer = 0
    last_used = {}
    use_counts = Counter()
    repeated_use_count = 0
    decisions = []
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
        replay_tag = tag_xy_map(position, quaternion, replay_sim2, lever)
        associated = []
        for responder_id in RESPONDER_IDS:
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
            target_predicted = float(predicted_ranges(
                replay_tag, tag_height, (responder_id,), anchors
            )[0])
            adjusted = (latest["measured_range_m"] + target_predicted
                        - latest["source_predicted_range_m"])
            repeated = last_used.get(responder_id) == latest["source_index"]
            if repeated:
                repeated_use_count += 1
            last_used[responder_id] = latest["source_index"]
            use_counts[latest["source_index"]] += 1
            item = dict(latest)
            item.update({"age_s": age_s, "target_predicted_range_m": target_predicted,
                         "adjusted_range_m": adjusted, "repeated_from_previous_update": repeated})
            associated.append(item)
        nearest_ids = {
            item["source_index"] for item in sorted(
                associated, key=lambda item: (item["measured_range_m"], item["responder_id"])
            )[:3]
        }
        for item in associated:
            decisions.append({
                "update_index": update_index, "target_stamp_ns": target_ns,
                "target_stamp_s": target_s, "source_measurement_index": item["source_index"],
                "source_stamp_s": item["stamp_s"], "responder_id": item["responder_id"],
                "age_s": item["age_s"], "measured_range_m": item["measured_range_m"],
                "source_replay_predicted_range_m": item["source_predicted_range_m"],
                "target_replay_predicted_range_m": item["target_predicted_range_m"],
                "causal_adjusted_range_m": item["adjusted_range_m"],
                "repeated_from_previous_update": item["repeated_from_previous_update"],
                "selected_by_realtime_three_nearest_logic": item["source_index"] in nearest_ids,
            })
        updates.append({"update_index": update_index, "target_stamp_ns": target_ns,
                        "target_stamp_s": target_s, "replay_tag": replay_tag,
                        "reference_tag": None, "associated": associated})
    repeated_distinct = sum(count > 1 for count in use_counts.values())
    return updates, decisions, {
        "repeated_use_occurrence_count": repeated_use_count,
        "distinct_measurements_used_more_than_once": repeated_distinct,
        "maximum_use_count_of_one_measurement": max(use_counts.values(), default=0),
        "distinct_used_measurement_count": len(use_counts),
    }


def solution_candidates(update, compensation, anchors, tag_height):
    associated = update["associated"]
    ids = tuple(item["responder_id"] for item in associated)
    range_key = "measured_range_m" if compensation == "uncompensated" else "adjusted_range_m"
    ranges = np.asarray([item[range_key] for item in associated])
    errors = [item["range_error_estimate_m"] for item in associated]
    candidates = {"three_nearest": None, "subset_candidates": [], "robust_all": None,
                  "anchor_ids": ids, "ranges": ranges}
    if len(ids) >= 3:
        selected_indices = sorted(
            range(len(associated)),
            key=lambda index: (associated[index]["measured_range_m"], ids[index])
        )[:3]
        selected_ids = tuple(ids[index] for index in selected_indices)
        selected_ranges = [ranges[index] for index in selected_indices]
        candidates["three_nearest"] = solve_dp(
            update["replay_tag"], tag_height, selected_ids, selected_ranges, anchors
        )
        candidates["robust_all"] = solve_dp(
            update["replay_tag"], tag_height, ids, ranges, anchors, robust=True,
            error_estimates=errors
        )
    if len(ids) >= 4:
        for subset_indices in itertools.combinations(range(len(ids)), 3):
            subset_ids = tuple(ids[index] for index in subset_indices)
            subset_ranges = [ranges[index] for index in subset_indices]
            candidate = solve_dp(update["replay_tag"], tag_height, subset_ids,
                                 subset_ranges, anchors)
            candidate["held_out_anchor_ids"] = tuple(
                ids[index] for index in range(len(ids)) if index not in subset_indices
            )
            candidates["subset_candidates"].append(candidate)
    return candidates


def residuals_for_solution(update, candidate_bundle, solution, anchors, tag_height):
    predictions = predicted_ranges(update["replay_tag"], tag_height,
                                   candidate_bundle["anchor_ids"], anchors, solution["dp"])
    return predictions - candidate_bundle["ranges"]


def choose_solution(update, bundle, mode, profile, anchors, tag_height):
    threshold = profile["validation_residual_threshold_m"]
    if mode == "three_nearest":
        candidates = [] if bundle["three_nearest"] is None else [bundle["three_nearest"]]
    elif mode == "robust_all":
        candidates = [] if bundle["robust_all"] is None else [bundle["robust_all"]]
    else:
        candidates = bundle["subset_candidates"]
    ranked = []
    all_ids = bundle["anchor_ids"]
    for solution in candidates:
        if not solution["success"]:
            continue
        residuals = residuals_for_solution(update, bundle, solution, anchors, tag_height)
        support = int(np.sum(np.abs(residuals) <= threshold))
        held_out_indices = [index for index, responder_id in enumerate(all_ids)
                            if responder_id not in solution["solver_anchor_ids"]]
        validation = np.abs(residuals[held_out_indices]) if held_out_indices else np.asarray([])
        validation_rmse = (float(np.sqrt(np.mean(validation * validation)))
                           if validation.size else math.nan)
        all_rmse = float(np.sqrt(np.mean(residuals * residuals)))
        ranked.append((-support,
                       validation_rmse if math.isfinite(validation_rmse) else all_rmse,
                       all_rmse, float(np.linalg.norm(solution["dp"])),
                       solution["solver_anchor_ids"], solution, residuals, support,
                       validation_rmse))
    if not ranked:
        return None
    ranked.sort(key=lambda entry: entry[:5])
    best = ranked[0]
    result = dict(best[5])
    result.update({"residuals": best[6], "support_count": best[7],
                   "validation_rmse_m": best[8],
                   "independent_validation_anchor_count": (
                       len(all_ids) - len(result["solver_anchor_ids"])
                   )})
    return result


def attach_reference_evaluation(rows, updates):
    update_lookup = {update["update_index"]: update for update in updates}
    for row in rows:
        update = update_lookup[row["update_index"]]
        reference_tag = update["reference_tag"]
        if reference_tag is None:
            row.update({"reference_available": False,
                        "reference_expected_dp_x_m": None,
                        "reference_expected_dp_y_m": None,
                        "dp_error_x_m": None, "dp_error_y_m": None,
                        "dp_error_norm_m": None, "dp_direction_error_deg": None,
                        "position_difference_before_m": None,
                        "position_difference_after_m": None})
            continue
        expected = reference_tag - update["replay_tag"]
        estimated = np.array([row["estimated_dp_x_m"], row["estimated_dp_y_m"]])
        error = estimated - expected
        angle = None
        if np.linalg.norm(estimated) > 1e-12 and np.linalg.norm(expected) > 1e-12:
            cosine = float(np.clip(np.dot(estimated, expected)
                                   / (np.linalg.norm(estimated)*np.linalg.norm(expected)), -1, 1))
            angle = math.degrees(math.acos(cosine))
        row.update({"reference_available": True,
                    "reference_expected_dp_x_m": float(expected[0]),
                    "reference_expected_dp_y_m": float(expected[1]),
                    "dp_error_x_m": float(error[0]), "dp_error_y_m": float(error[1]),
                    "dp_error_norm_m": float(np.linalg.norm(error)),
                    "dp_direction_error_deg": angle,
                    "position_difference_before_m": float(np.linalg.norm(expected)),
                    "position_difference_after_m": float(np.linalg.norm(error))})


def populate_reference_tags(updates, reference, reference_sim2, lever):
    for update in updates:
        reference_pose = interpolate_pose(reference, update["target_stamp_ns"])
        if reference_pose is not None:
            update["reference_tag"] = tag_xy_map(
                reference_pose[0], reference_pose[1], reference_sim2, lever
            )


def apply_rule_combinations(updates, bundles, anchors, tag_height):
    output = []
    for compensation in COMPENSATIONS:
        for mode in MODES:
            for profile in RULE_PROFILES:
                previous_accepted_dp = np.zeros(2)
                rule_name = f"{compensation}__{mode}__{profile['name']}"
                for update, bundle in zip(updates, bundles[compensation]):
                    solution = choose_solution(update, bundle, mode, profile, anchors, tag_height)
                    associated_count = len(bundle["anchor_ids"])
                    attempted = ((mode in ("three_nearest", "robust_all") and associated_count >= 3)
                                 or (mode == "subset_consensus" and associated_count >= 4))
                    reason = "solver_unavailable"
                    accepted = False
                    estimated = np.zeros(2)
                    support = 0
                    condition = math.nan
                    gdop = math.nan
                    validation_rmse = math.nan
                    solver_ids = ()
                    independent_count = 0
                    candidate_change = None
                    residual_before = bundle["ranges"] - bundle["ranges"]
                    if associated_count:
                        residual_before = predicted_ranges(
                            update["replay_tag"], tag_height, bundle["anchor_ids"], anchors
                        ) - bundle["ranges"]
                    residual_after = residual_before.copy()
                    if solution is not None:
                        candidate_dp = solution["dp"]
                        candidate_change = float(
                            np.linalg.norm(candidate_dp - previous_accepted_dp)
                        )
                        support = solution["support_count"]
                        condition, gdop = solution["condition"], solution["gdop"]
                        validation_rmse = solution["validation_rmse_m"]
                        solver_ids = solution["solver_anchor_ids"]
                        independent_count = solution["independent_validation_anchor_count"]
                        if support < profile["minimum_support"]:
                            reason = "insufficient_support"
                        elif np.linalg.norm(candidate_dp) > profile["max_dp_norm_m"]:
                            reason = "dp_norm_limit"
                        elif candidate_change > profile["max_adjacent_dp_change_m"]:
                            reason = "dp_change_limit"
                        else:
                            accepted = True
                            reason = "accepted"
                            estimated = candidate_dp
                            previous_accepted_dp = candidate_dp.copy()
                            residual_after = solution["residuals"]
                    row = {
                        "rule_name": rule_name, "compensation": compensation, "mode": mode,
                        "profile": profile["name"], "update_index": update["update_index"],
                        "target_stamp_ns": update["target_stamp_ns"],
                        "target_stamp_s": update["target_stamp_s"],
                        "associated_anchor_count": associated_count,
                        "associated_responder_ids": ";".join(map(str, bundle["anchor_ids"])),
                        "attempted": attempted, "success": accepted,
                        "fallback_to_vins": not accepted, "decision_reason": reason,
                        "support_count": support,
                        "solver_anchor_ids": ";".join(map(str, solver_ids)),
                        "independent_validation_anchor_count": independent_count,
                        "validation_rmse_m": validation_rmse,
                        "geometry_condition_number": condition, "gdop": gdop,
                        "estimated_dp_x_m": float(estimated[0]),
                        "estimated_dp_y_m": float(estimated[1]),
                        "estimated_dp_norm_m": float(np.linalg.norm(estimated)),
                        "estimated_dp_direction_deg": (
                            math.degrees(math.atan2(estimated[1], estimated[0]))
                            if np.linalg.norm(estimated) > 0 else None
                        ),
                        "candidate_dp_change_from_previous_accepted_m": (
                            candidate_change
                        ),
                        "uwb_residual_before_rmse_m": (
                            float(np.sqrt(np.mean(residual_before**2)))
                            if residual_before.size else None
                        ),
                        "uwb_residual_after_rmse_m": (
                            float(np.sqrt(np.mean(residual_after**2)))
                            if residual_after.size else None
                        ),
                        **{key: value for key, value in profile.items() if key != "name"},
                    }
                    output.append(row)
    return output


def metric_statistics(values, prefix):
    values = np.asarray([value for value in values if value is not None and math.isfinite(value)])
    if not values.size:
        return {f"{prefix}_count": 0}
    return {f"{prefix}_count": int(values.size), f"{prefix}_mean": float(np.mean(values)),
            f"{prefix}_median": float(np.median(values)),
            f"{prefix}_rmse": float(np.sqrt(np.mean(values**2))),
            f"{prefix}_p90": float(np.percentile(values, 90)),
            f"{prefix}_p95": float(np.percentile(values, 95)),
            f"{prefix}_p99": float(np.percentile(values, 99)),
            f"{prefix}_maximum": float(np.max(values))}


def summarize_rules(rows, start_ns, end_ns):
    split_ns = start_ns + int(0.60 * (end_ns - start_ns))
    periods = (("all", None), ("first_60_percent", True), ("last_40_percent", False))
    summaries = []
    for rule_name in sorted({row["rule_name"] for row in rows}):
        rule_rows = [row for row in rows if row["rule_name"] == rule_name]
        for period, first in periods:
            selected = rule_rows
            if first is True:
                selected = [row for row in rule_rows if row["target_stamp_ns"] <= split_ns]
            elif first is False:
                selected = [row for row in rule_rows if row["target_stamp_ns"] > split_ns]
            successful = [row for row in selected if row["success"]]
            example = selected[0]
            entry = {"rule_name": rule_name, "period": period,
                     "compensation": example["compensation"], "mode": example["mode"],
                     "profile": example["profile"], "vins_update_count": len(selected),
                     "attempt_count": sum(row["attempted"] for row in selected),
                     "success_count": len(successful),
                     "fallback_to_vins_count": len(selected)-len(successful),
                     "three_anchor_without_independent_validation_count": sum(
                         row["success"] and row["associated_anchor_count"] == 3 for row in selected),
                     "at_least_four_with_independent_validation_count": sum(
                         row["success"] and row["associated_anchor_count"] >= 4
                         and row["independent_validation_anchor_count"] > 0 for row in selected),
                     "associated_anchor_count_distribution": str(dict(sorted(Counter(
                         row["associated_anchor_count"] for row in selected).items()))),
                     "support_count_distribution_success": str(dict(sorted(Counter(
                         row["support_count"] for row in successful).items()))),
                     "decision_reason_distribution": str(dict(sorted(Counter(
                         row["decision_reason"] for row in selected).items())))}
            for field in ("estimated_dp_norm_m", "candidate_dp_change_from_previous_accepted_m",
                          "geometry_condition_number", "gdop", "dp_error_norm_m",
                          "dp_direction_error_deg", "position_difference_before_m",
                          "position_difference_after_m", "uwb_residual_before_rmse_m",
                          "uwb_residual_after_rmse_m"):
                source = successful if field not in ("position_difference_before_m",) else selected
                entry.update(metric_statistics([row[field] for row in source], field))
            entry["dp_error_x_bias_m"] = (float(np.mean([row["dp_error_x_m"] for row in successful
                                                         if row["dp_error_x_m"] is not None]))
                                          if successful else None)
            entry["dp_error_y_bias_m"] = (float(np.mean([row["dp_error_y_m"] for row in successful
                                                         if row["dp_error_y_m"] is not None]))
                                          if successful else None)
            entry["mean_position_difference_reduction_m"] = (
                float(np.mean([row["position_difference_before_m"]
                               - row["position_difference_after_m"] for row in successful
                               if row["position_difference_before_m"] is not None]))
                if successful else None
            )
            summaries.append(entry)
    return summaries


def build_per_anchor(rows, updates, bundles, anchors, tag_height):
    output = []
    update_lookup = {update["update_index"]: update for update in updates}
    for rule_name in sorted({row["rule_name"] for row in rows}):
        rule_rows = [row for row in rows if row["rule_name"] == rule_name]
        example = rule_rows[0]
        compensation = example["compensation"]
        bundle_lookup = {update["update_index"]: bundle
                         for update, bundle in zip(updates, bundles[compensation])}
        for responder_id in RESPONDER_IDS:
            before, after = [], []
            associated_count = supported_count = solver_count = 0
            for row in rule_rows:
                bundle = bundle_lookup[row["update_index"]]
                if responder_id not in bundle["anchor_ids"]:
                    continue
                associated_count += 1
                index = bundle["anchor_ids"].index(responder_id)
                update = update_lookup[row["update_index"]]
                zero_prediction = predicted_ranges(update["replay_tag"], tag_height,
                                                   (responder_id,), anchors)[0]
                before_residual = zero_prediction - bundle["ranges"][index]
                dp = np.array([row["estimated_dp_x_m"], row["estimated_dp_y_m"]])
                after_residual = predicted_ranges(update["replay_tag"], tag_height,
                                                  (responder_id,), anchors, dp)[0] - bundle["ranges"][index]
                before.append(before_residual); after.append(after_residual)
                if row["success"] and abs(after_residual) <= row["validation_residual_threshold_m"]:
                    supported_count += 1
                if responder_id in [int(value) for value in row["solver_anchor_ids"].split(";") if value]:
                    solver_count += 1
            entry = {"rule_name": rule_name, "compensation": compensation,
                     "mode": example["mode"], "profile": example["profile"],
                     "responder_id": responder_id, "associated_use_count": associated_count,
                     "selected_as_solver_anchor_count": solver_count,
                     "supported_after_success_count": supported_count}
            entry.update(metric_statistics(before, "residual_before_m"))
            entry.update(metric_statistics(after, "residual_after_m"))
            output.append(entry)
    return output


def condition_bin(value):
    if not math.isfinite(value): return "nonfinite"
    if value < 10: return "lt_10"
    if value < 100: return "10_to_100"
    if value < 1000: return "100_to_1000"
    return "ge_1000"


def build_geometry_statistics(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["success"]:
            grouped[(row["rule_name"], condition_bin(row["geometry_condition_number"]))].append(row)
    output = []
    for (rule_name, geometry_bin), selected in sorted(grouped.items()):
        entry = {"rule_name": rule_name, "geometry_condition_bin": geometry_bin,
                 "sample_count": len(selected)}
        for field in ("geometry_condition_number", "gdop", "estimated_dp_norm_m",
                      "dp_error_norm_m", "dp_direction_error_deg"):
            entry.update(metric_statistics([row[field] for row in selected], field))
        output.append(entry)
    return output


def write_csv(path, rows):
    if not rows: raise ValueError(f"cannot write empty {path.name}")
    fields, seen = [], set()
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field); seen.add(field)
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader(); writer.writerows(rows)


def make_plots(rows, updates, output_dir):
    successful = [row for row in rows if row["success"] and row["reference_available"]]
    colors = {"three_nearest": "tab:blue", "subset_consensus": "tab:orange",
              "robust_all": "tab:green"}
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    for mode in MODES:
        selected = [row for row in successful if row["mode"] == mode]
        axes[0].scatter([row["reference_expected_dp_x_m"] for row in selected],
                        [row["estimated_dp_x_m"] for row in selected], s=3, alpha=.2,
                        color=colors[mode], label=mode)
        axes[1].scatter([row["reference_expected_dp_y_m"] for row in selected],
                        [row["estimated_dp_y_m"] for row in selected], s=3, alpha=.2,
                        color=colors[mode], label=mode)
    for axis, component in zip(axes, ("X", "Y")):
        low, high = axis.get_xlim(); axis.plot([low, high], [low, high], "k--")
        axis.set_xlabel(f"Reference-expected dP {component} (m)")
        axis.set_ylabel(f"Estimated dP {component} (m)"); axis.grid(True, alpha=.3)
    axes[0].legend(); figure.tight_layout()
    figure.savefig(output_dir / "dp_estimated_vs_reference_expected.png", dpi=160); plt.close(figure)

    start = min(update["target_stamp_s"] for update in updates)
    by_update = defaultdict(list)
    for row in successful: by_update[row["update_index"]].append(row["dp_error_norm_m"])
    figure, axis = plt.subplots(figsize=(14, 6))
    axis.plot([updates[index]["target_stamp_s"]-start for index in sorted(by_update)],
              [np.median(by_update[index]) for index in sorted(by_update)], linewidth=.8)
    axis.set_title("Median dP error across successful comparison rules")
    axis.set_xlabel("Time from start (s)"); axis.set_ylabel("dP XY error (m)"); axis.grid(True, alpha=.3)
    figure.tight_layout(); figure.savefig(output_dir / "dp_error_vs_time.png", dpi=160); plt.close(figure)

    names = sorted({row["rule_name"] for row in rows})
    before = [row["position_difference_before_m"] for row in rows[:len(updates)]
              if row["position_difference_before_m"] is not None]
    after_data = [[row["position_difference_after_m"] for row in rows
                   if row["rule_name"] == name and row["position_difference_after_m"] is not None]
                  for name in names]
    figure, axis = plt.subplots(figsize=(18, 7))
    axis.boxplot([before] + after_data, labels=["before"] + names, showfliers=True)
    axis.tick_params(axis="x", rotation=90); axis.set_ylabel("Replay-Reference map position difference (m)")
    axis.set_title("Position difference before/after dP; Reference is not map truth")
    axis.grid(True, axis="y", alpha=.3); figure.tight_layout()
    figure.savefig(output_dir / "position_difference_before_after_dp.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(14, 6))
    axis.step([update["target_stamp_s"]-start for update in updates],
              [len(update["associated"]) for update in updates], where="post", label="associated anchors")
    success_counts = Counter(
        row["update_index"] for row in rows if row["success"]
    )
    rule_count = len(COMPENSATIONS) * len(MODES) * len(RULE_PROFILES)
    success_fraction = [
        success_counts[update["update_index"]] / rule_count for update in updates
    ]
    axis.plot([update["target_stamp_s"]-start for update in updates],
              np.asarray(success_fraction)*6, linewidth=.8, label="successful rule fraction x 6")
    axis.axhline(3, color="black", linestyle="--", label="3 anchors")
    axis.set_xlabel("Time from start (s)"); axis.set_ylabel("Count / scaled fraction")
    axis.set_title("Associated anchor count and comparison-rule availability")
    axis.grid(True, alpha=.3); axis.legend(); figure.tight_layout()
    figure.savefig(output_dir / "accepted_anchor_count_vs_time.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 7))
    for mode in MODES:
        selected = [row for row in successful if row["mode"] == mode]
        axis.scatter([row["geometry_condition_number"] for row in selected],
                     [row["dp_error_norm_m"] for row in selected], s=4, alpha=.25,
                     color=colors[mode], label=mode)
    axis.set_xscale("log"); axis.set_xlabel("Geometry condition number")
    axis.set_ylabel("dP XY error (m)"); axis.set_title("Geometry condition versus dP error")
    axis.grid(True, alpha=.3); axis.legend(); figure.tight_layout()
    figure.savefig(output_dir / "geometry_condition_vs_dp_error.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(18, 7))
    before_residual = [row["uwb_residual_before_rmse_m"] for row in rows[:len(updates)]
                       if row["uwb_residual_before_rmse_m"] is not None]
    after_residual = [[row["uwb_residual_after_rmse_m"] for row in rows
                       if row["rule_name"] == name and row["uwb_residual_after_rmse_m"] is not None]
                      for name in names]
    axis.boxplot([before_residual] + after_residual, labels=["before"] + names, showfliers=True)
    axis.tick_params(axis="x", rotation=90); axis.set_ylabel("Per-update UWB residual RMSE (m)")
    axis.set_title("UWB residual before/after dP (full distribution)"); axis.grid(True, axis="y", alpha=.3)
    figure.tight_layout(); figure.savefig(output_dir / "residual_before_after_dp.png", dpi=160); plt.close(figure)


def main():
    args = build_parser().parse_args()
    paths = {name: getattr(args, name).resolve() for name in (
        "measurements", "reference_trajectory", "reference_sim2", "replay_trajectory",
        "replay_sim2", "anchors")}
    for name, path in paths.items():
        if not path.is_file(): raise ValueError(f"{name} is not a file: {path}")
    output_dir = args.output_dir.resolve()
    if output_dir.exists(): raise ValueError(f"output directory exists: {output_dir}")
    if args.start_stamp_ns > args.end_stamp_ns: raise ValueError("invalid timestamp interval")
    if not math.isfinite(args.tag_height_m): raise ValueError("tag-height-m must be finite")
    if not math.isfinite(args.max_age_s) or args.max_age_s <= 0:
        raise ValueError("max-age-s must be finite and positive")

    measurements = load_measurements(paths["measurements"], args.start_stamp_ns, args.end_stamp_ns)
    replay = load_trajectory(paths["replay_trajectory"], "Replay")
    replay_sim2 = load_sim2(paths["replay_sim2"], "Replay")
    lever, anchors = load_anchors(paths["anchors"])

    updates, measurement_decisions, reuse_statistics = build_replay_updates(
        replay, replay_sim2, lever, measurements, anchors,
        args.start_stamp_ns, args.end_stamp_ns, args.tag_height_m, args.max_age_s)
    bundles = {compensation: [solution_candidates(update, compensation, anchors,
                                                   args.tag_height_m) for update in updates]
               for compensation in COMPENSATIONS}
    per_update = apply_rule_combinations(updates, bundles, anchors, args.tag_height_m)
    # Reference inputs are first parsed here, after every Replay/UWB decision is complete.
    reference = load_trajectory(paths["reference_trajectory"], "Reference")
    reference_sim2 = load_sim2(paths["reference_sim2"], "Reference")
    populate_reference_tags(updates, reference, reference_sim2, lever)
    attach_reference_evaluation(per_update, updates)
    rule_comparison = summarize_rules(per_update, args.start_stamp_ns, args.end_stamp_ns)
    per_anchor = build_per_anchor(per_update, updates, bundles, anchors, args.tag_height_m)
    geometry_statistics = build_geometry_statistics(per_update)
    input_hashes = {name: sha256_file(path) for name, path in paths.items()}

    if output_dir.exists(): raise ValueError(f"output directory appeared: {output_dir}")
    output_dir.mkdir(parents=True)
    write_csv(output_dir / "uwb_dp_per_update.csv", per_update)
    write_csv(output_dir / "uwb_dp_measurement_decisions.csv", measurement_decisions)
    write_csv(output_dir / "uwb_dp_rule_comparison.csv", rule_comparison)
    write_csv(output_dir / "uwb_dp_per_anchor.csv", per_anchor)
    write_csv(output_dir / "uwb_dp_geometry_statistics.csv", geometry_statistics)
    summary = {
        "inputs": {name: {"path": str(path), "sha256": input_hashes[name]}
                   for name, path in paths.items()},
        "requested_interval": {"start_stamp_ns": args.start_stamp_ns,
                               "end_stamp_ns": args.end_stamp_ns},
        "tag_height_m": args.tag_height_m,
        "tag_height_source": "user-provided approximate 30 cm estimate, not precision truth",
        "max_age_s": args.max_age_s,
        "source_logic_reproduced": {
            "target_updates": "Replay trajectory timestamp_ns",
            "history_size_per_responder": HISTORY_SIZE,
            "selection": "latest source_stamp <= target_stamp, then age <= max_age_s",
            "age_equation": "target_stamp - source_stamp",
            "same_measurement_may_be_reused": True,
            "realtime_three_id_rule": "three smallest raw measured ranges, ID tie break",
            "dynamic_estimator_td_limit": (
                "Runtime uses image_header.stamp + estimator.td; per-frame td is not stored in "
                "the trajectory CSV, so this task follows the required Replay timestamp_ns updates."
            ),
            "wall_timer_interleaving_limit": (
                "Offline CSV cannot reproduce ROS WallTimer/callback scheduling; all measurements "
                "with source_stamp <= target_stamp are considered available."
            ),
        },
        "measurement_reuse_statistics": reuse_statistics,
        "vins_update_count": len(updates),
        "associated_anchor_count_distribution": dict(sorted(Counter(
            len(update["associated"]) for update in updates).items())),
        "compensation_variants": {
            "uncompensated": "raw source measurement",
            "causal_predicted_change": (
                "measured_at_source + Replay_predicted_at_target - Replay_predicted_at_source"
            ),
        },
        "solver_modes": {
            "three_nearest": "runtime-compatible three nearest raw measured ranges",
            "subset_consensus": "at least four anchors; enumerate all three-anchor subsets",
            "robust_all": (
                "all associated anchors with soft-L1; scale=max(1.4826*MAD of current Replay "
                "innovations, median positive reported range error, 1e-6)"
            ),
        },
        "rule_profiles": list(RULE_PROFILES),
        "no_final_threshold_selected": True,
        "safety": {
            "failed_or_rejected_dp": [0.0, 0.0],
            "no_measurement_replacement": True,
            "no_future_UWB_or_trajectory_used_for_decisions": True,
            "reference_used_only_after_decisions": True,
            "reference_is_not_map_truth": True,
            "no_LOS_or_NLOS_labels": True,
            "correction_dimension": "map XY only; z is fixed and never solved",
        },
        "rule_comparison": rule_comparison,
    }
    with (output_dir / "uwb_dp_solver_summary.yaml").open("x") as stream:
        yaml.safe_dump(summary, stream, sort_keys=False, allow_unicode=True)
    make_plots(per_update, updates, output_dir)

    print(f"Replay VINS updates: {len(updates)}")
    print(f"Associated anchor count distribution: {summary['associated_anchor_count_distribution']}")
    print(f"Measurement reuse: {reuse_statistics}")
    print(f"Rule combinations: {len(COMPENSATIONS)*len(MODES)*len(RULE_PROFILES)}")
    print(f"Output: {output_dir}")
    print("No final real-time threshold was selected. Reference was not used for decisions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
