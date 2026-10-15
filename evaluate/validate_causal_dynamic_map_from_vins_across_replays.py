#!/usr/bin/env python3
"""Causal cross-Replay validation of slowly updated map_from_vins transforms."""

import argparse
import csv
import hashlib
import math
import sys
from collections import Counter, defaultdict, deque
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
import validate_uwb_dp_across_replays as cross
import validate_uwb_dp_with_held_out_stop_controls as heldout


RAW_UWB_FIELDS = ("header_stamp_s", "responder_id", "measured_range_m")
RUNS = ("run1", "run2", "run3")
D_GROUP_IDS = ("G01", "G02", "G03", "G04", "G05", "G06", "G07")
PROFILE_DEFINITIONS = (
    {"profile": "F00", "kind": "frozen", "instant_dp": False},
    {"profile": "F01", "kind": "frozen", "instant_dp": True},
    {"profile": "T01", "kind": "translation", "beta": 0.01, "max_step_m": 0.02,
     "min_interval_s": 0.5, "source": "current"},
    {"profile": "T02", "kind": "translation", "beta": 0.025, "max_step_m": 0.03,
     "min_interval_s": 0.5, "source": "current"},
    {"profile": "T03", "kind": "translation", "beta": 0.05, "max_step_m": 0.05,
     "min_interval_s": 0.5, "source": "current"},
    {"profile": "T04", "kind": "translation", "beta": 0.05, "max_step_m": 0.03,
     "min_interval_s": 1.0, "source": "median", "window_s": 3.0,
     "minimum_distinct_combinations": 5},
    {"profile": "R01", "kind": "se2", "window_s": 10.0,
     "minimum_distinct_combinations": 20, "minimum_span_m": 3.0,
     "max_yaw_step_deg": 0.05, "max_step_m": 0.03, "min_interval_s": 1.0},
    {"profile": "R02", "kind": "se2", "window_s": 30.0,
     "minimum_distinct_combinations": 40, "minimum_span_m": 5.0,
     "max_yaw_step_deg": 0.05, "max_step_m": 0.03, "min_interval_s": 1.0},
    {"profile": "R03", "kind": "se2", "window_s": 60.0,
     "minimum_distinct_combinations": 80, "minimum_span_m": 10.0,
     "max_yaw_step_deg": 0.05, "max_step_m": 0.03, "min_interval_s": 1.0},
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Validate causal translation/limited-yaw map_from_vins updates across three Replays.")
    parser.add_argument("--trajectory-run1", required=True, type=Path)
    parser.add_argument("--trajectory-run2", required=True, type=Path)
    parser.add_argument("--trajectory-run3", required=True, type=Path)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--stops", required=True, type=Path)
    parser.add_argument("--control-points", required=True, type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--tag-height-m", required=True, type=float)
    parser.add_argument("--max-age-s", required=True, type=float)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def require_file(path, label):
    result = path.expanduser().resolve()
    if not result.is_file():
        raise ValueError(f"{label} does not exist: {result}")
    return result


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rotation_2d(yaw):
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return np.asarray([[cosine, -sine], [sine, cosine]], dtype=float)


def sim2(scale, rotation, translation):
    rotation_3d = np.eye(3)
    rotation_3d[:2, :2] = rotation
    return {"scale": scale, "rotation": rotation, "translation": translation,
            "rotation_3d": rotation_3d}


def clip_vector(vector, maximum):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return vector if norm <= maximum or norm <= 1e-15 else maximum * vector / norm


def fit_huber_rigid_increment(points, targets):
    points, targets = np.asarray(points), np.asarray(targets)
    weights = np.ones(len(points))
    rotation = np.eye(2)
    center = np.mean(points, axis=0)
    translation_at_center = np.zeros(2)
    # IRLS for a Huber loss on each 2-D point residual.  This is the weighted
    # proper-rotation Procrustes solution at every iteration, not a scale fit.
    for _ in range(12):
        weight_sum = float(np.sum(weights))
        if weight_sum <= 1e-12:
            return False, np.full(3, math.nan), center, "zero Huber weight"
        source_mean = np.sum(points * weights[:, None], axis=0) / weight_sum
        target_mean = np.sum(targets * weights[:, None], axis=0) / weight_sum
        source_centered = points - source_mean
        target_centered = targets - target_mean
        covariance = (target_centered * weights[:, None]).T @ source_centered
        u_matrix, _, vt_matrix = np.linalg.svd(covariance)
        correction = np.eye(2)
        if np.linalg.det(u_matrix @ vt_matrix) < 0:
            correction[-1, -1] = -1
        new_rotation = u_matrix @ correction @ vt_matrix
        predicted = source_centered @ new_rotation.T + target_mean
        residual_norms = np.linalg.norm(predicted - targets, axis=1)
        new_weights = np.ones(len(points))
        large = residual_norms > 1.0
        new_weights[large] = 1.0 / residual_norms[large]
        rotation = new_rotation
        center = source_mean
        translation_at_center = target_mean - source_mean
        if np.max(np.abs(new_weights - weights)) < 1e-8:
            break
        weights = new_weights
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    parameters = np.asarray([yaw, translation_at_center[0], translation_at_center[1]])
    valid = bool(np.all(np.isfinite(parameters)) and np.linalg.det(rotation) > 0)
    return valid, parameters, center, "Huber IRLS completed"


def spatial_span(points):
    points = np.asarray(points)
    if len(points) < 2:
        return 0.0
    # Causal-window XY span is defined as its axis-aligned bounding-box
    # diagonal.  This is deterministic and avoids an O(N^2) pair scan.
    return float(np.linalg.norm(np.max(points, axis=0) - np.min(points, axis=0)))


def p04_decision(update, previous_dp, anchors, tag_height):
    profile = next(item for item in dp_solver.RULE_PROFILES if item["name"] == "P04")
    candidate_update, bundle = heldout.solution_candidates_allow_missing_causal(
        update, "causal_predicted_change", anchors, tag_height)
    associated_count = len(bundle["anchor_ids"])
    solution = dp_solver.choose_solution(candidate_update, bundle, "three_nearest",
                                         profile, anchors, tag_height)
    result = {"attempted": associated_count >= 3, "success": False,
              "reason": "solver_unavailable", "associated_count": associated_count,
              "dp": np.zeros(2), "candidate_change_m": math.nan, "support_count": 0,
              "condition": math.nan, "gdop": math.nan, "solver_ids": (),
              "residual_before_rmse_m": math.nan, "residual_after_rmse_m": math.nan,
              "bundle_ids": bundle["anchor_ids"]}
    if associated_count:
        before = dp_solver.predicted_ranges(update["replay_tag"], tag_height,
                                            bundle["anchor_ids"], anchors) - bundle["ranges"]
        result["residual_before_rmse_m"] = float(math.sqrt(np.mean(before * before)))
    if solution is None:
        return result
    candidate = np.asarray(solution["dp"])
    result.update({"candidate_change_m": float(np.linalg.norm(candidate - previous_dp)),
                   "support_count": solution["support_count"],
                   "condition": solution["condition"], "gdop": solution["gdop"],
                   "solver_ids": tuple(solution["solver_anchor_ids"]),
                   "residual_after_rmse_m": float(math.sqrt(np.mean(
                       solution["residuals"] * solution["residuals"])))})
    if solution["support_count"] < profile["minimum_support"]:
        result["reason"] = "insufficient_support"
    elif np.linalg.norm(candidate) > profile["max_dp_norm_m"]:
        result["reason"] = "dp_norm_limit"
    elif result["candidate_change_m"] > profile["max_adjacent_dp_change_m"]:
        result["reason"] = "dp_change_limit"
    else:
        result.update({"success": True, "reason": "accepted", "dp": candidate})
    return result


def build_associated(target_ns, trajectory_index, trajectory, state_sim2, histories,
                     anchors, lever, tag_height, max_age, last_used, source_use_counts):
    position = trajectory["positions"][trajectory_index]
    quaternion = trajectory["quaternions"][trajectory_index]
    target_tag = dp_solver.tag_xy_map(position, quaternion, state_sim2, lever)
    associated, repeated_count = [], 0
    for responder_id in dp_solver.RESPONDER_IDS:
        if not histories[responder_id]:
            continue
        source = histories[responder_id][-1]
        age = (target_ns - source["stamp_ns"]) * 1e-9
        if age < 0 or age > max_age:
            continue
        source_pose = heldout.causal_interpolated_pose(trajectory, source["stamp_ns"], target_ns)
        if source_pose is None:
            continue
        source_tag = dp_solver.tag_xy_map(source_pose[0], source_pose[1], state_sim2, lever)
        target_prediction = float(dp_solver.predicted_ranges(
            target_tag, tag_height, (responder_id,), anchors)[0])
        source_prediction = float(dp_solver.predicted_ranges(
            source_tag, tag_height, (responder_id,), anchors)[0])
        identity = (responder_id, source["stamp_ns"])
        repeated = last_used.get(responder_id) == identity
        repeated_count += int(repeated)
        last_used[responder_id] = identity
        source_use_counts[identity] += 1
        item = dict(source)
        item.update({"age_s": age, "target_predicted_range_m": target_prediction,
                     "source_predicted_range_m": source_prediction,
                     "adjusted_range_m": source["measured_range_m"]
                     + target_prediction - source_prediction,
                     "repeated_from_previous_update": repeated,
                     "source_identity": identity})
        associated.append(item)
    update = {"target_stamp_ns": target_ns, "target_stamp_s": target_ns * 1e-9,
              "replay_tag": target_tag, "reference_tag": None, "associated": associated}
    return update, repeated_count


def simulate_profile(run_id, trajectory, fit, definition, measurements, anchors, lever,
                     tag_height, max_age):
    profile = definition["profile"]
    scale = float(fit.scale)
    rotation = fit.rotation.copy()
    translation = fit.translation.copy()
    initial_rotation, initial_translation = rotation.copy(), translation.copy()
    indices = np.nonzero(trajectory["timestamps_ns"] > fit.freeze_ns)[0]
    histories = {responder_id: deque(maxlen=dp_solver.HISTORY_SIZE)
                 for responder_id in dp_solver.RESPONDER_IDS}
    pointer = 0
    while pointer < len(measurements) and measurements[pointer]["stamp_ns"] <= fit.freeze_ns:
        item = measurements[pointer]
        histories[item["responder_id"]].append(item)
        pointer += 1
    previous_dp = np.zeros(2)
    last_used, source_use_counts, source_state_update_counts = {}, Counter(), Counter()
    last_state_update_ns, last_update_combo = None, ()
    window = deque()
    counters = Counter()
    rows, applied_updates, failure_rows = [], [], []
    translation_path_m, yaw_path_deg = 0.0, 0.0

    for update_index, trajectory_index in enumerate(indices):
        target_ns = int(trajectory["timestamps_ns"][trajectory_index])
        while pointer < len(measurements) and measurements[pointer]["stamp_ns"] <= target_ns:
            item = measurements[pointer]
            histories[item["responder_id"]].append(item)
            pointer += 1
        pre_rotation, pre_translation = rotation.copy(), translation.copy()
        state_sim2 = sim2(scale, pre_rotation, pre_translation)
        update, repeated = build_associated(
            target_ns, trajectory_index, trajectory, state_sim2, histories, anchors, lever,
            tag_height, max_age, last_used, source_use_counts)
        counters["source_reuse_occurrences"] += repeated
        if profile == "F00":
            decision = {"attempted": False, "success": False, "reason": "frozen_no_dp",
                        "associated_count": len(update["associated"]), "dp": np.zeros(2),
                        "candidate_change_m": math.nan, "support_count": 0,
                        "condition": math.nan, "gdop": math.nan, "solver_ids": (),
                        "residual_before_rmse_m": math.nan,
                        "residual_after_rmse_m": math.nan, "bundle_ids": ()}
        else:
            decision = p04_decision(update, previous_dp, anchors, tag_height)
        counters["p04_attempts"] += int(decision["attempted"])
        counters["p04_successes"] += int(decision["success"])
        if decision["success"]:
            previous_dp = decision["dp"].copy()
        instant = 0.75 * decision["dp"] if decision["success"] else np.zeros(2)
        dynamic_map = update["replay_tag"].copy()
        dynamic_corrected = dynamic_map + instant

        by_id = {item["responder_id"]: item for item in update["associated"]}
        combo = tuple(by_id[responder_id]["source_identity"]
                      for responder_id in decision["solver_ids"])
        combo_key = ";".join(f"{item[0]}@{item[1]}" for item in combo)
        new_source_count = len(set(combo) - set(last_update_combo)) if combo else 0
        eligible, update_applied, failure_reason = False, False, "profile_frozen"
        translation_step, yaw_step = np.zeros(2), 0.0

        if definition["kind"] != "frozen" and decision["success"]:
            if combo == last_update_combo:
                failure_reason = "repeated_source_combination"
                counters["skip_repeated_evidence"] += 1
            elif new_source_count < 2:
                failure_reason = "fewer_than_two_new_sources"
                counters["skip_repeated_evidence"] += 1
            elif (last_state_update_ns is not None
                  and (target_ns - last_state_update_ns) * 1e-9 < definition["min_interval_s"]):
                failure_reason = "minimum_update_interval"
                counters["skip_minimum_interval"] += 1
            else:
                eligible = True
        elif definition["kind"] != "frozen":
            failure_reason = "p04_not_successful"

        if decision["success"] and definition["kind"] != "frozen":
            window.append({"timestamp_ns": target_ns, "combo": combo,
                           "point": dynamic_map.copy(), "target": dynamic_corrected.copy(),
                           "instant": instant.copy()})
            window_limit = definition.get("window_s", 0.0)
            if window_limit > 0:
                while window and (target_ns - window[0]["timestamp_ns"]) * 1e-9 > window_limit:
                    window.popleft()

        if eligible and definition["kind"] == "translation":
            update_source = instant
            if definition["source"] == "median":
                unique = {}
                for item in window:
                    unique[item["combo"]] = item
                if len(unique) < definition["minimum_distinct_combinations"]:
                    failure_reason = "window_sample_insufficient"
                    counters["skip_window_sample"] += 1
                    eligible = False
                else:
                    update_source = np.median(
                        np.asarray([item["instant"] for item in unique.values()]), axis=0)
            if eligible:
                translation_step = clip_vector(
                    definition["beta"] * update_source, definition["max_step_m"])
                translation = translation + translation_step
                update_applied, failure_reason = True, ""

        if eligible and definition["kind"] == "se2":
            unique = {}
            for item in window:
                unique[item["combo"]] = item
            entries = list(unique.values())
            points = np.asarray([item["point"] for item in entries]) if entries else np.empty((0, 2))
            if len(entries) < definition["minimum_distinct_combinations"]:
                failure_reason = "window_sample_insufficient"
                counters["skip_window_sample"] += 1
            elif spatial_span(points) < definition["minimum_span_m"]:
                failure_reason = "window_span_insufficient"
                counters["skip_window_span"] += 1
            elif np.linalg.matrix_rank(points - np.mean(points, axis=0)) < 2:
                failure_reason = "window_rank_insufficient"
                counters["skip_window_rank"] += 1
            else:
                valid, parameters, center, message = fit_huber_rigid_increment(
                    points, np.asarray([item["target"] for item in entries]))
                if not valid:
                    failure_reason = "optimization_failure: " + message
                    counters["skip_optimization"] += 1
                else:
                    yaw_limit = math.radians(definition["max_yaw_step_deg"])
                    yaw_step = float(np.clip(parameters[0], -yaw_limit, yaw_limit))
                    translation_step = clip_vector(parameters[1:3], definition["max_step_m"])
                    delta_rotation = rotation_2d(yaw_step)
                    # Centered update: x'=c+Rd(x-c)+d.  Therefore the global
                    # affine translation increment is c-Rd*c+d.
                    global_delta = center - delta_rotation @ center + translation_step
                    rotation = delta_rotation @ rotation
                    translation = delta_rotation @ translation + global_delta
                    update_applied, failure_reason = True, ""

        if update_applied:
            counters["state_updates"] += 1
            last_state_update_ns, last_update_combo = target_ns, combo
            translation_path_m += float(np.linalg.norm(translation_step))
            yaw_path_deg += abs(math.degrees(yaw_step))
            for identity in combo:
                source_state_update_counts[identity] += 1
            applied_updates.append({"run_id": run_id, "profile": profile,
                                    "target_timestamp_ns": target_ns,
                                    "translation_update_x": translation_step[0],
                                    "translation_update_y": translation_step[1],
                                    "yaw_update_deg": math.degrees(yaw_step),
                                    "source_combination": combo_key})
        elif definition["kind"] != "frozen" and decision["success"]:
            failure_rows.append({"run_id": run_id, "profile": profile,
                                 "target_timestamp_ns": target_ns,
                                 "failure_reason": failure_reason,
                                 "selected_source_stamps": combo_key})

        post_yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        pre_yaw = math.atan2(pre_rotation[1, 0], pre_rotation[0, 0])
        rows.append({
            "run_id": run_id, "profile": profile, "update_index": update_index,
            "target_timestamp_ns": target_ns,
            "pre_update_scale": scale, "pre_update_yaw_deg": math.degrees(pre_yaw),
            "pre_update_translation_x": pre_translation[0],
            "pre_update_translation_y": pre_translation[1],
            "associated_anchor_count": decision["associated_count"],
            "selected_responder_ids": ";".join(map(str, decision["solver_ids"])),
            "selected_source_stamps": combo_key, "new_source_count": new_source_count,
            "p04_attempted": decision["attempted"], "p04_success": decision["success"],
            "p04_reason": decision["reason"], "support_count": decision["support_count"],
            "condition": decision["condition"], "gdop": decision["gdop"],
            "estimated_dp_x": decision["dp"][0], "estimated_dp_y": decision["dp"][1],
            "candidate_dp_change_m": decision["candidate_change_m"],
            "instant_applied_dp_x": instant[0], "instant_applied_dp_y": instant[1],
            "instant_applied_dp_norm_m": float(np.linalg.norm(instant)),
            "update_eligible": eligible, "update_applied": update_applied,
            "update_failure_reason": failure_reason,
            "translation_update_x": translation_step[0],
            "translation_update_y": translation_step[1],
            "yaw_update_deg": math.degrees(yaw_step),
            "post_update_scale": scale, "post_update_yaw_deg": math.degrees(post_yaw),
            "post_update_translation_x": translation[0],
            "post_update_translation_y": translation[1],
            "dynamic_map_x": dynamic_map[0], "dynamic_map_y": dynamic_map[1],
            "dynamic_corrected_x": dynamic_corrected[0],
            "dynamic_corrected_y": dynamic_corrected[1],
            "uwb_residual_before_rmse_m": decision["residual_before_rmse_m"],
            "uwb_residual_after_rmse_m": decision["residual_after_rmse_m"],
        })

    final_yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    initial_yaw = math.atan2(initial_rotation[1, 0], initial_rotation[0, 0])
    metrics = dict(counters)
    metrics.update({
        "timeline_update_count": len(rows),
        "distinct_source_measurements_used": len(source_use_counts),
        "sources_used_more_than_once": sum(value > 1 for value in source_use_counts.values()),
        "maximum_source_use_count": max(source_use_counts.values(), default=0),
        "maximum_state_update_count_per_source": max(source_state_update_counts.values(), default=0),
        "translation_path_m": translation_path_m,
        "net_translation_change_m": float(np.linalg.norm(translation - initial_translation)),
        "yaw_path_deg": yaw_path_deg,
        "net_yaw_change_deg": math.degrees(math.atan2(
            math.sin(final_yaw - initial_yaw), math.cos(final_yaw - initial_yaw))),
        "final_scale": scale, "final_yaw_deg": math.degrees(final_yaw),
        "final_translation_x": translation[0], "final_translation_y": translation[1],
    })
    return rows, applied_updates, failure_rows, metrics


def attach_frozen_and_evaluation(rows, frozen_lookup, trajectory, fit, lever, stops, segment_maps):
    output = []
    frozen_sim2 = early.sim2_dict(fit)
    stamp_to_index = {int(stamp): index for index, stamp in enumerate(trajectory["timestamps_ns"])}
    for row in rows:
        stamp = row["target_timestamp_ns"]
        index = stamp_to_index[stamp]
        frozen = dp_solver.tag_xy_map(trajectory["positions"][index],
                                      trajectory["quaternions"][index], frozen_sim2, lever)
        frozen_f01 = frozen_lookup.get(stamp, frozen)
        row.update({"frozen_baseline_x": frozen[0], "frozen_baseline_y": frozen[1],
                    "frozen_p04_075_x": frozen_f01[0], "frozen_p04_075_y": frozen_f01[1]})
        segment_id = early.segment_for_timestamp(stamp, stops)
        if segment_id is None or segment_id < 22:
            continue
        actual = np.asarray(segment_maps[segment_id])
        location = f"{actual[0]:.9g},{actual[1]:.9g}"
        for prefix in ("frozen_baseline", "frozen_p04_075", "dynamic_map", "dynamic_corrected"):
            point = np.asarray([row[prefix + "_x"], row[prefix + "_y"]])
            row[prefix + "_error_m"] = float(np.linalg.norm(point - actual))
            row[prefix + "_error_x_m"] = point[0] - actual[0]
            row[prefix + "_error_y_m"] = point[1] - actual[1]
        row.update({"segment_id": segment_id, "map_x": actual[0], "map_y": actual[1],
                    "location": location})
        output.append(row)
    return output


def evaluation_view(row, output_kind):
    prefix = "dynamic_map" if output_kind == "dynamic_map" else "dynamic_corrected"
    baseline = row["frozen_baseline_error_m"]
    corrected = row[prefix + "_error_m"]
    return {
        **row, "output_kind": output_kind, "success": row["p04_success"],
        "attempted": row["p04_attempted"],
        "baseline_error_m": baseline, "corrected_error_m": corrected,
        "baseline_error_x_m": row["frozen_baseline_error_x_m"],
        "baseline_error_y_m": row["frozen_baseline_error_y_m"],
        "corrected_error_x_m": row[prefix + "_error_x_m"],
        "corrected_error_y_m": row[prefix + "_error_y_m"],
        "improvement_m": baseline - corrected,
        "applied_dp_norm_m": row["instant_applied_dp_norm_m"],
        "candidate_change_m": row["candidate_dp_change_m"],
        "residual_before_rmse_m": row["uwb_residual_before_rmse_m"],
        "residual_after_rmse_m": row["uwb_residual_after_rmse_m"],
    }


def summarize_scopes(evaluation_rows, state_metrics):
    views = [evaluation_view(row, output_kind) for row in evaluation_rows
             for output_kind in ("dynamic_map", "dynamic_corrected")]
    output = []
    for (run_id, profile, output_kind), group in grouped(views, ("run_id", "profile", "output_kind")):
        first, last = min(row["target_timestamp_ns"] for row in group), max(
            row["target_timestamp_ns"] for row in group)
        split = first + int(0.6 * (last - first))
        scopes = {
            "all_future_stops": group,
            "first_60_percent": [row for row in group if row["target_timestamp_ns"] <= split],
            "last_40_percent": [row for row in group if row["target_timestamp_ns"] > split],
            "S22_S28": [row for row in group if row["segment_id"] <= 28],
            "S29_S31_return": [row for row in group if row["segment_id"] >= 29],
        }
        for scope, selected in scopes.items():
            base = {"run_id": run_id, "profile": profile,
                    "output_kind": output_kind, "scope": scope}
            output.append({**base, "aggregation": "update_weighted", **early.summarize(selected),
                           **state_metrics[(run_id, profile)]})
            output.append({**base, "aggregation": "stop_segment_equal",
                           **early.equal_unit_summary(selected, "segment_id")})
            output.append({**base, "aggregation": "map_location_equal",
                           **early.equal_unit_summary(selected, "location")})
    return views, output


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return sorted(groups.items())


def grouped_statistics(views, keys):
    return [{**dict(zip(keys, key)), **early.summarize(group)}
            for key, group in grouped(views, keys)]


def future_effects(applied_updates, evaluation_rows):
    lookup = defaultdict(list)
    for row in evaluation_rows:
        lookup[(row["run_id"], row["profile"])].append(row)
    output = []
    for key in lookup:
        lookup[key].sort(key=lambda row: row["target_timestamp_ns"])
    by_profile = defaultdict(list)
    for item in applied_updates:
        by_profile[(item["run_id"], item["profile"])].append(item)
    for key, updates in by_profile.items():
        updates.sort(key=lambda row: row["target_timestamp_ns"])
        evaluations = lookup[key]
        for index, item in enumerate(updates):
            next_stamp = updates[index + 1]["target_timestamp_ns"] if index + 1 < len(updates) else None
            base = dict(item)
            base["next_state_update_timestamp_ns"] = next_stamp
            base["influence_duration_to_next_update_s"] = (
                (next_stamp - item["target_timestamp_ns"]) * 1e-9 if next_stamp else math.nan)
            base["evaluation_updates_before_next_state_update"] = sum(
                row["target_timestamp_ns"] >= item["target_timestamp_ns"]
                and (next_stamp is None or row["target_timestamp_ns"] < next_stamp)
                for row in evaluations)
            for horizon in (1, 5, 10):
                selected = [row for row in evaluations
                            if item["target_timestamp_ns"] < row["target_timestamp_ns"]
                            <= item["target_timestamp_ns"] + int(horizon * 1e9)]
                base[f"future_{horizon}s_evaluation_count"] = len(selected)
                base[f"future_{horizon}s_dynamic_map_minus_f00_mean_m"] = (
                    float(np.mean([row["dynamic_map_error_m"] - row["frozen_baseline_error_m"]
                                   for row in selected])) if selected else math.nan)
                base[f"future_{horizon}s_dynamic_corrected_minus_f01_mean_m"] = (
                    float(np.mean([row["dynamic_corrected_error_m"]
                                   - row["frozen_p04_075_error_m"] for row in selected]))
                    if selected else math.nan)
            output.append(base)
    return output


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


def plot_outputs(output_dir, all_rows, evaluation_rows, comparison, future_rows):
    for run_id in RUNS:
        figure, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        for profile in [item["profile"] for item in PROFILE_DEFINITIONS if item["kind"] != "frozen"]:
            rows = [row for row in all_rows if row["run_id"] == run_id and row["profile"] == profile]
            if not rows:
                continue
            time = [(row["target_timestamp_ns"] - rows[0]["target_timestamp_ns"]) * 1e-9 for row in rows]
            axes[0].plot(time, [row["pre_update_translation_x"] for row in rows], label=profile)
            axes[1].plot(time, [row["pre_update_translation_y"] for row in rows], label=profile)
            axes[2].plot(time, [row["pre_update_yaw_deg"] for row in rows], label=profile)
        axes[0].set_ylabel("translation x (m)"); axes[1].set_ylabel("translation y (m)")
        axes[2].set_ylabel("yaw (deg)"); axes[2].set_xlabel("time after D freeze (s)")
        for axis in axes: axis.grid(True); axis.legend(ncol=4, fontsize=7)
        figure.tight_layout(); figure.savefig(output_dir / f"dynamic_map_state_vs_time_{run_id}.png", dpi=150)
        plt.close(figure)

    selected = [row for row in comparison if row["scope"] == "all_future_stops"
                and row["aggregation"] == "update_weighted"]
    figure, axis = plt.subplots(figsize=(13, 6)); x = np.arange(len(selected))
    axis.bar(x, [row["corrected_error_m_rmse"] for row in selected])
    axis.set_xticks(x); axis.set_xticklabels(
        [row["run_id"] + "\n" + row["profile"] + "\n" + row["output_kind"] for row in selected],
        rotation=75, ha="right", fontsize=6)
    axis.set_ylabel("RMSE (m)"); axis.grid(True, axis="y"); figure.tight_layout()
    figure.savefig(output_dir / "dynamic_map_rmse_by_profile.png", dpi=150); plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 6))
    for profile in [item["profile"] for item in PROFILE_DEFINITIONS]:
        values = [row for row in selected if row["profile"] == profile
                  and row["output_kind"] == "dynamic_corrected"]
        axis.scatter([row["coverage"] for row in values],
                     [row["corrected_error_m_rmse"] for row in values], label=profile)
    axis.set_xlabel("P04 coverage"); axis.set_ylabel("corrected RMSE (m)")
    axis.grid(True); axis.legend(); figure.tight_layout()
    figure.savefig(output_dir / "dynamic_map_coverage_vs_rmse.png", dpi=150); plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 5))
    for profile in ("F01", "T01", "T02", "T03", "T04", "R01", "R02", "R03"):
        rows = [row for row in evaluation_rows if row["run_id"] == "run1" and row["profile"] == profile]
        axis.scatter([row["target_timestamp_ns"] * 1e-9 for row in rows][::10],
                     [row["dynamic_corrected_error_m"] for row in rows][::10], s=4, label=profile)
    axis.set_ylabel("map error (m)"); axis.grid(True); axis.legend(ncol=4, fontsize=7)
    figure.tight_layout(); figure.savefig(output_dir / "dynamic_map_error_vs_time.png", dpi=150)
    plt.close(figure)

    returns = [row for row in selected if row["scope"] == "S29_S31_return"]
    # selected is all_future only; retrieve return scope directly in caller-friendly plot below.
    del returns
    figure, axis = plt.subplots(figsize=(11, 5))
    return_rows = [row for row in comparison if row["scope"] == "S29_S31_return"
                   and row["aggregation"] == "update_weighted"
                   and row["output_kind"] == "dynamic_corrected"]
    axis.bar(range(len(return_rows)), [row["corrected_error_m_rmse"] for row in return_rows])
    axis.set_xticks(range(len(return_rows))); axis.set_xticklabels(
        [row["run_id"] + "\n" + row["profile"] for row in return_rows], rotation=75, fontsize=6)
    axis.grid(True, axis="y"); figure.tight_layout()
    figure.savefig(output_dir / "dynamic_map_return_point_error.png", dpi=150); plt.close(figure)

    for field, filename, ylabel in (
        ("pre_update_translation_x", "dynamic_map_translation_accumulation.png", "translation x (m)"),
        ("pre_update_yaw_deg", "dynamic_map_yaw_accumulation.png", "yaw (deg)")):
        figure, axis = plt.subplots(figsize=(11, 5))
        for profile in ("T01", "T02", "T03", "T04", "R01", "R02", "R03"):
            rows = [row for row in all_rows if row["run_id"] == "run1" and row["profile"] == profile]
            axis.plot(range(len(rows)), [row[field] for row in rows], label=profile)
        axis.set_ylabel(ylabel); axis.grid(True); axis.legend(); figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=150); plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    for horizon in (1, 5, 10):
        values = [row[f"future_{horizon}s_dynamic_corrected_minus_f01_mean_m"]
                  for row in future_rows
                  if math.isfinite(row[f"future_{horizon}s_dynamic_corrected_minus_f01_mean_m"])]
        axis.boxplot(values, positions=[horizon], widths=0.8)
    axis.axhline(0, color="black", linewidth=1); axis.set_xlabel("future horizon (s)")
    axis.set_ylabel("dynamic corrected - F01 error (m)"); axis.grid(True)
    figure.tight_layout(); figure.savefig(output_dir / "dynamic_map_future_effect_after_update.png", dpi=150)
    plt.close(figure)


def main():
    args = build_parser().parse_args()
    trajectory_paths = {
        "run1": require_file(args.trajectory_run1, "run1 trajectory"),
        "run2": require_file(args.trajectory_run2, "run2 trajectory"),
        "run3": require_file(args.trajectory_run3, "run3 trajectory"),
    }
    paths = {"measurements": require_file(args.measurements, "measurements"),
             "stops": require_file(args.stops, "stops"),
             "control_points": require_file(args.control_points, "control points"),
             "anchors": require_file(args.anchors, "anchors")}
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise ValueError(f"output directory exists; refusing overwrite: {output_dir}")
    if not math.isfinite(args.tag_height_m) or not math.isfinite(args.max_age_s) or args.max_age_s <= 0:
        raise ValueError("tag height must be finite and max age finite positive")
    hashes = {key: sha256_file(path) for key, path in paths.items()}
    hashes.update({"trajectory_" + key: sha256_file(path) for key, path in trajectory_paths.items()})

    integrity_rows, trajectories, fit_trajectories = [], {}, {}
    for run_id, path in trajectory_paths.items():
        integrity, gaps, _ = cross.inspect_trajectory(path, run_id)
        integrity_rows.extend([integrity] + [{"run": run_id, **item} for item in gaps])
        trajectories[run_id] = dp_solver.load_trajectory(path, run_id)
        fit_trajectories[run_id] = stop_fit.read_trajectory(path)

    stops = stop_fit.read_stops(paths["stops"])
    lever, groups, excluded = stop_fit.read_controls(paths["control_points"])
    anchor_lever, anchors = dp_solver.load_anchors(paths["anchors"])
    if excluded != [1, 2] or not np.array_equal(lever, anchor_lever):
        raise ValueError("control/anchor lever definitions disagree")
    group_lookup = {group.group_id: group for group in groups}
    actual_segments = tuple(segment for group_id in D_GROUP_IDS
                            for segment in group_lookup[group_id].segment_ids)
    if actual_segments != tuple(range(3, 22)) or tuple(group_lookup["G07"].map_xy) != (45.373, 6.346):
        raise ValueError("D scheme differs from required G01-G07/S3-S21")
    segment_maps = early.map_for_segment(groups)

    fits, fit_rows = {}, []
    for run_id in RUNS:
        segments = stop_fit.extract_segments(fit_trajectories[run_id], stops, range(3, 32), lever)
        observations = stop_fit.combine_groups(groups, segments)
        lookup = {item.group.group_id: item for item in observations}
        fit = early.fit_transform([lookup[group_id] for group_id in D_GROUP_IDS],
                                  "first_noncollinear", "Sim2", stops)
        if not fit.converged:
            raise ValueError(f"{run_id} D initialization failed: {fit.failure_reason}")
        fits[run_id] = fit
        fit_rows.append(cross.fit_row(run_id, fit))

    earliest = min(fit.freeze_ns for fit in fits.values()) - int(math.ceil(args.max_age_s * 1e9))
    latest = max(int(trajectory["timestamps_ns"][-1]) for trajectory in trajectories.values())
    measurements, actual_measurement_header = early.read_raw_measurements(
        paths["measurements"], earliest, latest, anchors)

    all_rows, all_failures, all_updates, state_metrics = [], [], [], {}
    evaluation_rows = []
    for run_id in RUNS:
        profile_rows = {}
        for definition in PROFILE_DEFINITIONS:
            rows, updates, failures, metrics = simulate_profile(
                run_id, trajectories[run_id], fits[run_id], definition, measurements,
                anchors, lever, args.tag_height_m, args.max_age_s)
            profile_rows[definition["profile"]] = rows
            all_updates.extend(updates); all_failures.extend(failures)
            state_metrics[(run_id, definition["profile"])] = metrics
        frozen_lookup = {
            row["target_timestamp_ns"]: np.asarray(
                [row["dynamic_corrected_x"], row["dynamic_corrected_y"]])
            for row in profile_rows["F01"]}
        for definition in PROFILE_DEFINITIONS:
            rows = profile_rows[definition["profile"]]
            evaluated = attach_frozen_and_evaluation(
                rows, frozen_lookup, trajectories[run_id], fits[run_id], lever, stops, segment_maps)
            all_rows.extend(rows); evaluation_rows.extend(evaluated)

    views, comparison = summarize_scopes(evaluation_rows, state_metrics)
    per_stop = grouped_statistics(views, ("run_id", "profile", "output_kind", "segment_id"))
    per_location = grouped_statistics(views, ("run_id", "profile", "output_kind", "location"))
    future_rows = future_effects(all_updates, evaluation_rows)
    serious = []
    for row in evaluation_rows:
        if row["profile"] in ("F00", "F01"):
            continue
        map_degradation = row["dynamic_map_error_m"] - row["frozen_baseline_error_m"]
        corrected_degradation = row["dynamic_corrected_error_m"] - row["frozen_p04_075_error_m"]
        if map_degradation > 0.25 or corrected_degradation > 0.25:
            serious.append({**row, "dynamic_map_degradation_vs_f00_m": map_degradation,
                            "dynamic_corrected_degradation_vs_f01_m": corrected_degradation})
    serious.sort(key=lambda row: max(row["dynamic_map_degradation_vs_f00_m"],
                                     row["dynamic_corrected_degradation_vs_f01_m"]), reverse=True)

    cross_rows = []
    for (profile, output_kind, scope), group in grouped(
            [row for row in comparison if row["aggregation"] == "update_weighted"],
            ("profile", "output_kind", "scope")):
        cross_rows.append({"profile": profile, "output_kind": output_kind, "scope": scope,
                           "run_count": len(group),
                           "rmse_min_m": min(row["corrected_error_m_rmse"] for row in group),
                           "rmse_max_m": max(row["corrected_error_m_rmse"] for row in group),
                           "rmse_mean_m": float(np.mean([row["corrected_error_m_rmse"] for row in group])),
                           "coverage_min": min(row["coverage"] for row in group),
                           "coverage_max": max(row["coverage"] for row in group),
                           "degraded_over_0_50_total": sum(row["degraded_over_0_50_count"] for row in group),
                           "degraded_over_1_00_total": sum(row["degraded_over_1_00_count"] for row in group)})

    output_dir.mkdir(parents=True)
    write_csv(output_dir / "dynamic_map_input_integrity.csv", integrity_rows)
    write_csv(output_dir / "dynamic_map_d_initialization_fits.csv", fit_rows)
    write_csv(output_dir / "dynamic_map_profile_definitions.csv", list(PROFILE_DEFINITIONS))
    write_csv(output_dir / "dynamic_map_per_update.csv", evaluation_rows)
    write_csv(output_dir / "dynamic_map_state_updates.csv", all_rows)
    write_csv(output_dir / "dynamic_map_update_failures.csv", all_failures)
    write_csv(output_dir / "dynamic_map_rule_comparison.csv", comparison)
    write_csv(output_dir / "dynamic_map_per_stop.csv", per_stop)
    write_csv(output_dir / "dynamic_map_per_location.csv", per_location)
    write_csv(output_dir / "dynamic_map_future_effects.csv", future_rows)
    write_csv(output_dir / "dynamic_map_serious_degradation_records.csv", serious)
    write_csv(output_dir / "dynamic_map_cross_replay_comparison.csv", cross_rows)

    summary = {
        "inputs": {**{key: str(value) for key, value in paths.items()},
                   **{"trajectory_" + key: str(value) for key, value in trajectory_paths.items()}},
        "input_hashes": hashes, "trajectory_fields": list(dp_solver.TRAJECTORY_FIELDS),
        "timestamp_unit": "nanoseconds", "quaternion_order": "Qw,Qx,Qy,Qz",
        "stop_csv_fields": list(stop_fit.STOP_FIELDS),
        "control_yaml_keys": ["coordinate_frame", "coordinate_dimension", "point_definition",
                              "excluded_segments", "P_UWB_IMU", "control_groups"],
        "measurement_csv_actual_header": list(actual_measurement_header),
        "measurement_fields_read": list(RAW_UWB_FIELDS), "prohibited_derived_fields_used": [],
        "reference_trajectory_used": False, "other_replay_used_for_decisions": False,
        "transform_equation": dp_solver.EXPECTED_TRANSFORM_EQUATION,
        "lever_definition": "P_UWB_IMU is body/IMU origin to UWB tag in body; rotated, not scaled",
        "d_initialization_groups": list(D_GROUP_IDS),
        "d_initialization_segments": list(actual_segments), "d_fits": fit_rows,
        "p04_profile": next(item for item in dp_solver.RULE_PROFILES if item["name"] == "P04"),
        "association": {"history_size": dp_solver.HISTORY_SIZE, "latest_past": True,
                        "max_age_s": args.max_age_s, "source_identity": "(responder_id, stamp_ns)",
                        "source_reuse_for_output_allowed": True,
                        "same_evidence_reuse_for_state_update_allowed": False},
        "time_compensation": "measured_source + predicted_target - predicted_source",
        "causal_order": "current output uses pre-update transform; accepted update starts next VINS timestamp",
        "se2_centered_composition": (
            "x'=c+R_delta(x-c)+d; global_delta=c-R_delta*c+d; "
            "R_next=R_delta*R_current; t_next=R_delta*t_current+global_delta"),
        "profile_definitions": list(PROFILE_DEFINITIONS),
        "state_metrics": {f"{key[0]}:{key[1]}": value for key, value in state_metrics.items()},
        "f00_f01_cross_check": {}, "serious_degradation_record_count": len(serious),
    }
    for run_id in RUNS:
        for profile, expected in (("F00", {"run1": 2.315, "run2": 0.754, "run3": 1.759}),
                                  ("F01", {"run1": 1.332, "run2": 0.608, "run3": 1.108})):
            row = next(item for item in comparison if item["run_id"] == run_id
                       and item["profile"] == profile and item["output_kind"] == "dynamic_corrected"
                       and item["scope"] == "all_future_stops"
                       and item["aggregation"] == "update_weighted")
            actual = row["corrected_error_m_rmse"]
            summary["f00_f01_cross_check"][f"{run_id}:{profile}"] = {
                "actual_rmse_m": actual, "prior_rounded_rmse_m": expected[run_id],
                "absolute_difference_m": abs(actual - expected[run_id])}
    with (output_dir / "dynamic_map_validation_summary.yaml").open("w") as stream:
        yaml.safe_dump(yaml_safe(summary), stream, sort_keys=False, allow_unicode=True)

    plot_outputs(output_dir, all_rows, evaluation_rows, comparison, future_rows)
    print("Input SHA-256:")
    for key, value in hashes.items():
        print(f"  {key}: {value}")
    for row in fit_rows:
        print(row["run"], "D scale=", row["scale"], "yaw_deg=", row["yaw_deg"],
              "freeze=", row["freeze_stamp_ns"], "rmse=", row["fit_rmse_m"])
    print("Output:", output_dir)


if __name__ == "__main__":
    main()
