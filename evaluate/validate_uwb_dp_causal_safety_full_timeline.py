#!/usr/bin/env python3
"""Full-timeline causal safety validation for held-out UWB XY corrections."""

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
import yaml

import evaluate_uwb_robust_dp_solver as dp_solver
import fit_vins_map_sim2_from_stop_controls as stop_fit
import refine_uwb_dp_p04_safety as safety_source
import validate_uwb_dp_with_held_out_stop_controls as held_out_source


PROFILE_NAMES = ("P03", "P04", "P05", "P06")
QUARANTINE_SCANS = (
    (0.5, 2), (0.5, 3), (0.5, 5),
    (1.0, 2), (1.0, 3), (1.0, 5),
    (2.0, 2), (2.0, 3),
)


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Refit twelve held-out Replay Sim(2) transforms and maintain UWB, dP, and "
            "per-responder quarantine state over the complete S3-to-S31 Replay timeline."
        )
    )
    parser.add_argument("--replay-trajectory", required=True, type=Path)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--stops", required=True, type=Path)
    parser.add_argument("--control-points", required=True, type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--original-dp-tool", required=True, type=Path)
    parser.add_argument("--held-out-tool", required=True, type=Path)
    parser.add_argument("--safety-tool", required=True, type=Path)
    parser.add_argument("--tag-height-m", type=float, default=0.3)
    parser.add_argument("--max-age-s", type=float, default=0.24)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def require_file(path, label):
    result = path.expanduser().resolve()
    if not result.is_file():
        raise ValueError(f"{label} is not a file: {result}")
    return result


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_header(path):
    with path.open(newline="") as stream:
        return tuple(next(csv.reader(stream)))


def map_key(point):
    return tuple(float(value) for value in np.asarray(point, dtype=float))


def location_name(point):
    return f"map_{point[0]:.6f}_{point[1]:.6f}"


def sim2_dict(fit):
    rotation_3d = np.eye(3)
    rotation_3d[:2, :2] = fit.rotation
    return {"scale": fit.scale, "rotation": fit.rotation,
            "translation": fit.translation, "rotation_3d": rotation_3d}


def source_pose_causal(trajectory, source_ns, target_ns):
    stamps = trajectory["timestamps_ns"]
    right = int(np.searchsorted(stamps, source_ns, side="left"))
    if right < len(stamps) and int(stamps[right]) == source_ns:
        if int(stamps[right]) > target_ns:
            return None
        return trajectory["positions"][right], trajectory["quaternions"][right]
    if right == 0 or right == len(stamps) or int(stamps[right]) > target_ns:
        return None
    left = right - 1
    fraction = ((source_ns - int(stamps[left]))
                / float(int(stamps[right]) - int(stamps[left])))
    position = ((1.0 - fraction) * trajectory["positions"][left]
                + fraction * trajectory["positions"][right])
    quaternion = dp_solver.slerp(
        trajectory["quaternions"][left], trajectory["quaternions"][right], fraction)
    return position, quaternion


def load_measurements(path, start_ns, end_ns):
    required = ("header_stamp_s", "responder_id", "measured_range_m",
                "range_error_estimate_m")
    rows = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = [field for field in required if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError("measurement CSV missing exact fields: " + ", ".join(missing))
        for source_index, raw in enumerate(reader):
            stamp_s = float(raw["header_stamp_s"])
            stamp_ns = int(round(stamp_s * 1e9))
            if not start_ns <= stamp_ns <= end_ns:
                continue
            item = {"source_index": source_index, "stamp_s": stamp_s,
                    "stamp_ns": stamp_ns, "responder_id": int(raw["responder_id"]),
                    "measured_range_m": float(raw["measured_range_m"]),
                    "range_error_estimate_m": float(raw["range_error_estimate_m"])}
            if item["responder_id"] not in dp_solver.RESPONDER_IDS:
                raise ValueError(f"unknown responder at measurement row {source_index + 2}")
            if not all(math.isfinite(item[key]) for key in (
                "stamp_s", "measured_range_m", "range_error_estimate_m")):
                raise ValueError(f"non-finite measurement at row {source_index + 2}")
            rows.append(item)
    rows.sort(key=lambda row: (row["stamp_ns"], row["source_index"]))
    return rows


def fit_leave_one(group_observations, held_out_key):
    training = [item for item in group_observations
                if map_key(item.group.map_xy) != held_out_key]
    fit = stop_fit.fit_transform(training, "sim2")
    if (fit.input_rank < 2 or not math.isfinite(fit.scale) or fit.scale <= 0
            or not np.all(np.isfinite(fit.rotation))
            or not np.all(np.isfinite(fit.translation))
            or np.linalg.det(fit.rotation) <= 0):
        raise ValueError(f"invalid held-out Sim(2) for {held_out_key}")
    return fit, training


def raw_candidate_decision(update, bundle, mode, profile, anchors, tag_height,
                           previous_dp):
    solution = dp_solver.choose_solution(update, bundle, mode, profile, anchors, tag_height)
    accepted = False
    reason = "solver_unavailable"
    candidate = np.zeros(2)
    support = 0
    condition = None
    gdop = None
    validation_rmse = None
    solver_ids = ()
    independent_count = 0
    candidate_change = None
    if solution is not None:
        candidate = np.asarray(solution["dp"], dtype=float)
        support = int(solution["support_count"])
        condition = float(solution["condition"])
        gdop = float(solution["gdop"])
        validation_rmse = solution["validation_rmse_m"]
        solver_ids = tuple(solution["solver_anchor_ids"])
        independent_count = int(solution["independent_validation_anchor_count"])
        candidate_change = float(np.linalg.norm(candidate - previous_dp))
        if support < profile["minimum_support"]:
            reason = "insufficient_support"
        elif np.linalg.norm(candidate) > profile["max_dp_norm_m"]:
            reason = "dp_norm_limit"
        elif candidate_change > profile["max_adjacent_dp_change_m"]:
            reason = "dp_change_limit"
        else:
            accepted, reason = True, "accepted"
    return {"accepted": accepted, "reason": reason, "dp": candidate,
            "support_count": support, "condition": condition, "gdop": gdop,
            "validation_rmse_m": validation_rmse, "solver_ids": solver_ids,
            "independent_validation_anchor_count": independent_count,
            "candidate_change_m": candidate_change}


def source_rule_definitions():
    definitions = {
        "P03_original": ("three_nearest", "P03"),
        "P04_original": ("three_nearest", "P04"),
    }
    for profile in ("P05", "P06"):
        for mode in dp_solver.MODES:
            definitions[f"{profile}_{mode}"] = (mode, profile)
    return definitions


def safety_variant_definitions():
    definitions = {
        "P03_original": {"source": "P03_original", "scale": 1.0},
        "P04_original": {"source": "P04_original", "scale": 1.0},
        "P04_scale_0.75": {"source": "P04_original", "scale": 0.75},
        "P04_scale_0.50": {"source": "P04_original", "scale": 0.50},
        "P04_three_anchor_half": {
            "source": "P04_original", "scale": 1.0, "three_anchor_scale": 0.50},
    }
    for profile in ("P03", "P04"):
        for threshold, recovery in QUARANTINE_SCANS:
            definitions[
                f"{profile}_quarantine_{threshold:g}m_recovery_{recovery}"
            ] = {"source": f"{profile}_original", "scale": 1.0,
                 "quarantine": (threshold, recovery)}
    for profile in ("P05", "P06"):
        for mode in dp_solver.MODES:
            name = f"{profile}_{mode}"
            definitions[name] = {"source": name, "scale": 1.0}
    return definitions


def new_quarantine_states():
    return defaultdict(lambda: {
        "last_accepted_measured": None, "last_accepted_predicted": None,
        "last_accepted_source_ns": None, "last_seen_source_index": None,
        "isolated": False, "isolation_start_ns": None, "recovery_count": 0,
        "events": 0, "recoveries": 0, "rejections": 0, "durations": [],
    })


def update_quarantine(states, associated, geometry_ok, threshold, recovery_required,
                      target_ns):
    for responder_id, measurement in sorted(associated.items()):
        state = states[responder_id]
        if state["last_seen_source_index"] == measurement["source_index"]:
            if state["isolated"]:
                state["rejections"] += 1
            continue
        state["last_seen_source_index"] = measurement["source_index"]
        disagreement = None
        if state["last_accepted_measured"] is not None:
            disagreement = (
                (measurement["measured_range_m"] - state["last_accepted_measured"])
                - (measurement["source_predicted_range_m"]
                   - state["last_accepted_predicted"])
            )
        passes = disagreement is None or abs(disagreement) <= threshold
        if not state["isolated"]:
            if passes:
                state.update({
                    "last_accepted_measured": measurement["measured_range_m"],
                    "last_accepted_predicted": measurement["source_predicted_range_m"],
                    "last_accepted_source_ns": measurement["stamp_ns"],
                })
            else:
                state["isolated"] = True
                state["isolation_start_ns"] = target_ns
                state["recovery_count"] = 0
                state["events"] += 1
                state["rejections"] += 1
        else:
            if passes and geometry_ok:
                state["recovery_count"] += 1
                if state["recovery_count"] >= recovery_required:
                    state["isolated"] = False
                    state["recoveries"] += 1
                    state["durations"].append(
                        (target_ns - state["isolation_start_ns"]) * 1e-9)
                    state.update({
                        "last_accepted_measured": measurement["measured_range_m"],
                        "last_accepted_predicted": measurement["source_predicted_range_m"],
                        "last_accepted_source_ns": measurement["stamp_ns"],
                        "isolation_start_ns": None, "recovery_count": 0,
                    })
                else:
                    state["rejections"] += 1
            else:
                state["recovery_count"] = 0
                state["rejections"] += 1
    return {responder_id for responder_id, state in states.items() if state["isolated"]}


def segment_for_stamp(stamp_ns, held_out_segments):
    matches = [segment_id for segment_id, window in held_out_segments.items()
               if window.start_timestamp <= stamp_ns <= window.end_timestamp]
    if len(matches) > 1:
        raise ValueError(f"target {stamp_ns} lies in multiple stop windows")
    return matches[0] if matches else None


def evaluate_record(decision, variant_name, location, target_ns, segment_id,
                    replay_tag, actual_map, associated_count, associated_ids,
                    safety_state):
    dp = np.asarray(decision["effective_dp"], dtype=float)
    baseline = float(np.linalg.norm(replay_tag - actual_map))
    corrected = float(np.linalg.norm(replay_tag + dp - actual_map))
    return {
        "safety_rule_name": variant_name, "source_rule_name": decision["source_rule"],
        "held_out_location": location, "segment_id": segment_id,
        "target_stamp_ns": target_ns, "associated_anchor_count": associated_count,
        "associated_responder_ids": ";".join(map(str, associated_ids)),
        "success": decision["accepted"], "fallback_to_vins": not decision["accepted"],
        "decision_reason": decision["reason"],
        "support_count": decision["support_count"],
        "solver_anchor_ids": ";".join(map(str, decision["solver_ids"])),
        "independent_validation_anchor_count": decision[
            "independent_validation_anchor_count"],
        "validation_rmse_m": decision["validation_rmse_m"],
        "geometry_condition_number": decision["condition"], "gdop": decision["gdop"],
        "estimated_dp_x_m": float(dp[0]), "estimated_dp_y_m": float(dp[1]),
        "estimated_dp_norm_m": float(np.linalg.norm(dp)),
        "candidate_dp_change_m": decision["candidate_change_m"],
        "successful_dp_interval_s": safety_state["success_interval_s"],
        "actual_map_x_m": float(actual_map[0]), "actual_map_y_m": float(actual_map[1]),
        "replay_tag_map_x_m": float(replay_tag[0]),
        "replay_tag_map_y_m": float(replay_tag[1]),
        "baseline_error_m": baseline, "corrected_error_m": corrected,
        "improvement_m": baseline - corrected,
    }


def process_location(replay, measurements, anchors, lever, fit, held_out_key,
                     held_out_segments, start_ns, end_ns, tag_height, max_age):
    sim2 = sim2_dict(fit)
    indices = np.nonzero((replay["timestamps_ns"] >= start_ns)
                         & (replay["timestamps_ns"] <= end_ns))[0]
    histories = {responder_id: deque(maxlen=dp_solver.HISTORY_SIZE)
                 for responder_id in dp_solver.RESPONDER_IDS}
    source_prediction_cache = {}
    pointer = 0
    source_defs = source_rule_definitions()
    variants = safety_variant_definitions()
    profiles = {item["name"]: item for item in dp_solver.RULE_PROFILES}
    source_states = {name: {"previous_dp": np.zeros(2), "previous_stamp_ns": None}
                     for name in source_defs}
    variant_states = {name: {"previous_dp": np.zeros(2), "previous_stamp_ns": None}
                      for name in variants}
    quarantine_states = {
        name: new_quarantine_states() for name, definition in variants.items()
        if "quarantine" in definition
    }
    pending_evaluations = []
    location = location_name(held_out_key)
    actual_map = np.asarray(held_out_key, dtype=float)
    for trajectory_index in indices:
        target_ns = int(replay["timestamps_ns"][trajectory_index])
        target_s = target_ns * 1e-9
        while pointer < len(measurements) and measurements[pointer]["stamp_ns"] <= target_ns:
            measurement = measurements[pointer]
            histories[measurement["responder_id"]].append(measurement)
            pointer += 1
        position = replay["positions"][trajectory_index]
        quaternion = replay["quaternions"][trajectory_index]
        replay_tag = dp_solver.tag_xy_map(position, quaternion, sim2, lever)
        associated = {}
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
            cache_key = latest["source_index"]
            if cache_key not in source_prediction_cache:
                source_pose = source_pose_causal(replay, latest["stamp_ns"], target_ns)
                if source_pose is not None:
                    source_tag = dp_solver.tag_xy_map(source_pose[0], source_pose[1], sim2, lever)
                    source_prediction_cache[cache_key] = float(dp_solver.predicted_ranges(
                        source_tag, tag_height, (responder_id,), anchors)[0])
            if cache_key not in source_prediction_cache:
                continue
            target_prediction = float(dp_solver.predicted_ranges(
                replay_tag, tag_height, (responder_id,), anchors)[0])
            item = dict(latest)
            item.update({
                "age_s": age_s,
                "source_predicted_range_m": source_prediction_cache[cache_key],
                "target_predicted_range_m": target_prediction,
                "adjusted_range_m": (latest["measured_range_m"] + target_prediction
                                     - source_prediction_cache[cache_key]),
            })
            associated[responder_id] = item
        update = {"target_stamp_ns": target_ns, "target_stamp_s": target_s,
                  "replay_tag": replay_tag, "associated": list(associated.values())}
        bundle = dp_solver.solution_candidates(
            update, "causal_predicted_change", anchors, tag_height)
        source_decisions = {}
        for name, (mode, profile_name) in source_defs.items():
            state = source_states[name]
            decision = raw_candidate_decision(
                update, bundle, mode, profiles[profile_name], anchors, tag_height,
                state["previous_dp"])
            if decision["accepted"]:
                state["previous_dp"] = decision["dp"].copy()
                state["previous_stamp_ns"] = target_ns
            source_decisions[name] = decision

        variant_decisions = {}
        for name, definition in variants.items():
            source_name = definition["source"]
            source = source_decisions[source_name]
            accepted = source["accepted"]
            reason = source["reason"]
            scale = definition.get("scale", 1.0)
            if (source_name == "P04_original" and definition.get("three_anchor_scale")
                    and len(bundle["anchor_ids"]) == 3):
                scale = definition["three_anchor_scale"]
            isolated_ids = set()
            if "quarantine" in definition:
                threshold, recovery = definition["quarantine"]
                geometry_ok = (source["support_count"] >= profiles[
                    source_name.split("_")[0]]["minimum_support"]
                    and source["condition"] is not None
                    and math.isfinite(source["condition"]))
                isolated_ids = update_quarantine(
                    quarantine_states[name], associated, geometry_ok,
                    threshold, recovery, target_ns)
                if accepted and set(source["solver_ids"]) & isolated_ids:
                    accepted, reason = False, "quarantined_solver_anchor"
            effective_dp = source["dp"] * scale if accepted else np.zeros(2)
            state = variant_states[name]
            success_interval = None
            change = float(np.linalg.norm(effective_dp - state["previous_dp"]))
            if accepted:
                if state["previous_stamp_ns"] is not None:
                    success_interval = (target_ns - state["previous_stamp_ns"]) * 1e-9
                state["previous_dp"] = effective_dp.copy()
                state["previous_stamp_ns"] = target_ns
            variant_decisions[name] = {
                **source, "accepted": accepted, "reason": reason,
                "effective_dp": effective_dp, "source_rule": source_name,
                "candidate_change_m": change,
            }
            state["success_interval_s"] = success_interval

        segment_id = segment_for_stamp(target_ns, held_out_segments)
        if segment_id is not None:
            for name, decision in variant_decisions.items():
                pending_evaluations.append({
                    "decision": dict(decision), "variant_name": name,
                    "target_ns": target_ns, "segment_id": segment_id,
                    "replay_tag": replay_tag.copy(),
                    "associated_count": len(bundle["anchor_ids"]),
                    "associated_ids": tuple(bundle["anchor_ids"]),
                    "safety_state": {"success_interval_s":
                                     variant_states[name]["success_interval_s"]},
                })

    quarantine_diagnostics = []
    for name, states in quarantine_states.items():
        threshold, recovery = variants[name]["quarantine"]
        for responder_id in dp_solver.RESPONDER_IDS:
            state = states[responder_id]
            durations = list(state["durations"])
            if state["isolated"] and state["isolation_start_ns"] is not None:
                durations.append((end_ns - state["isolation_start_ns"]) * 1e-9)
            quarantine_diagnostics.append({
                "safety_rule_name": name, "held_out_location": location,
                "profile": variants[name]["source"].split("_")[0],
                "threshold_m": threshold, "recovery_required": recovery,
                "responder_id": responder_id, "isolation_event_count": state["events"],
                "successful_recovery_count": state["recoveries"],
                "quarantine_rejection_count": state["rejections"],
                "isolation_duration_total_s": float(np.sum(durations)) if durations else 0.0,
                "isolation_duration_median_s": float(np.median(durations)) if durations else 0.0,
                "isolation_duration_maximum_s": float(np.max(durations)) if durations else 0.0,
                "ended_isolated": state["isolated"],
            })
    # The held-out map coordinate is first used here, after every full-timeline
    # association, quarantine, solver, and sequential dP decision is complete.
    evaluation_rows = [evaluate_record(
        item["decision"], item["variant_name"], location, item["target_ns"],
        item["segment_id"], item["replay_tag"], actual_map,
        item["associated_count"], item["associated_ids"], item["safety_state"])
        for item in pending_evaluations]
    return evaluation_rows, quarantine_diagnostics


def distribution(rows, field, prefix):
    values = np.asarray([float(row[field]) for row in rows
                         if row.get(field) is not None and math.isfinite(float(row[field]))])
    if not values.size:
        return {f"{prefix}_count": 0}
    return {f"{prefix}_count": int(values.size),
            f"{prefix}_mean": float(np.mean(values)),
            f"{prefix}_median": float(np.median(values)),
            f"{prefix}_p90": float(np.percentile(values, 90)),
            f"{prefix}_p95": float(np.percentile(values, 95)),
            f"{prefix}_maximum": float(np.max(values))}


def statistics(rows):
    baseline = np.asarray([row["baseline_error_m"] for row in rows])
    corrected = np.asarray([row["corrected_error_m"] for row in rows])
    improvement = np.asarray([row["improvement_m"] for row in rows])
    success = np.asarray([row["success"] for row in rows], dtype=bool)
    result = {
        "update_count": len(rows), "dp_success_count": int(np.sum(success)),
        "dp_success_fraction": float(np.mean(success)),
        "vins_fallback_count": int(np.sum(~success)),
        "baseline_rmse_m": float(np.sqrt(np.mean(baseline * baseline))),
        "corrected_rmse_m": float(np.sqrt(np.mean(corrected * corrected))),
        "improvement_mean_m": float(np.mean(improvement)),
        "improved_count": int(np.sum(improvement > 1e-12)),
        "improved_fraction": float(np.mean(improvement > 1e-12)),
        "equal_count": int(np.sum(np.abs(improvement) <= 1e-12)),
        "equal_fraction": float(np.mean(np.abs(improvement) <= 1e-12)),
        "worsened_count": int(np.sum(improvement < -1e-12)),
        "worsened_fraction": float(np.mean(improvement < -1e-12)),
    }
    for threshold in (0.25, 0.50, 1.00):
        label = f"degradation_over_{threshold:.2f}m".replace(".", "p")
        result[f"{label}_count"] = int(np.sum(improvement < -threshold))
        result[f"{label}_fraction"] = float(np.mean(improvement < -threshold))
    result.update(distribution([row for row in rows if row["success"]],
                               "estimated_dp_norm_m", "successful_dp_norm_m"))
    result.update(distribution([row for row in rows if row["success"]],
                               "candidate_dp_change_m", "successful_dp_change_m"))
    result.update(distribution([row for row in rows if row["success"]],
                               "successful_dp_interval_s", "successful_dp_interval_s"))
    return result


def weighted_statistics(rows, unit_key):
    counts = Counter(row[unit_key] for row in rows)
    weights = np.asarray([1.0 / counts[row[unit_key]] for row in rows])
    weights /= np.sum(weights)
    baseline = np.asarray([row["baseline_error_m"] for row in rows])
    corrected = np.asarray([row["corrected_error_m"] for row in rows])
    improvement = np.asarray([row["improvement_m"] for row in rows])
    success = np.asarray([row["success"] for row in rows], dtype=bool)
    result = statistics(rows)
    result.update({
        "weighting_unit_count": len(counts),
        "dp_success_fraction": float(np.sum(weights * success)),
        "baseline_rmse_m": float(np.sqrt(np.sum(weights * baseline * baseline))),
        "corrected_rmse_m": float(np.sqrt(np.sum(weights * corrected * corrected))),
        "improvement_mean_m": float(np.sum(weights * improvement)),
        "improved_fraction": float(np.sum(weights * (improvement > 1e-12))),
        "equal_fraction": float(np.sum(weights * (np.abs(improvement) <= 1e-12))),
        "worsened_fraction": float(np.sum(weights * (improvement < -1e-12))),
    })
    for threshold in (0.25, 0.50, 1.00):
        label = f"degradation_over_{threshold:.2f}m".replace(".", "p")
        result[f"{label}_fraction"] = float(np.sum(weights * (improvement < -threshold)))
    return result


def compare_rules(rows, start_ns, end_ns):
    split_ns = start_ns + int(.60 * (end_ns - start_ns))
    output = []
    by_rule = defaultdict(list)
    for row in rows:
        by_rule[row["safety_rule_name"]].append(row)
    base_lookup = {
        (row["held_out_location"], row["target_stamp_ns"]): row
        for row in by_rule["P04_original"]
    }
    for name, rule_rows in sorted(by_rule.items()):
        for period, period_rows in (
            ("all", rule_rows),
            ("first_60_percent", [row for row in rule_rows
                                  if row["target_stamp_ns"] <= split_ns]),
            ("last_40_percent", [row for row in rule_rows
                                 if row["target_stamp_ns"] > split_ns]),
        ):
            for anchor_scope, scoped in (
                ("all", period_rows),
                ("exactly_three", [row for row in period_rows
                                   if row["associated_anchor_count"] == 3]),
                ("at_least_four", [row for row in period_rows
                                   if row["associated_anchor_count"] >= 4]),
            ):
                if not scoped:
                    continue
                for weighting, unit in (("update_weighted", None),
                                        ("stop_segment_equal", "segment_id"),
                                        ("map_location_equal", "held_out_location")):
                    result = statistics(scoped) if unit is None else weighted_statistics(scoped, unit)
                    result.update({"safety_rule_name": name, "period": period,
                                   "anchor_scope": anchor_scope, "weighting": weighting})
                    if period == "all" and anchor_scope == "all" and weighting == "update_weighted":
                        removed = []
                        for row in scoped:
                            base = base_lookup[(row["held_out_location"], row["target_stamp_ns"])]
                            if base["success"] and not row["success"]:
                                removed.append(base)
                        result["removed_original_p04_erroneous_corrections"] = sum(
                            row["improvement_m"] < -1e-12 for row in removed)
                        result["lost_original_p04_beneficial_corrections"] = sum(
                            row["improvement_m"] > 1e-12 for row in removed)
                    output.append(result)
    return output


def grouped_statistics(rows, key):
    output = []
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["safety_rule_name"], row[key])].append(row)
    for (rule, value), selected in sorted(grouped.items(), key=lambda item: str(item[0])):
        output.append({"safety_rule_name": rule, key: value, **statistics(selected)})
    return output


def anchor_combination_statistics(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["safety_rule_name"], row["solver_anchor_ids"])].append(row)
    output = []
    for (rule, combination), selected in sorted(grouped.items()):
        successful = [row for row in selected if row["success"]]
        output.append({"safety_rule_name": rule, "solver_anchor_ids": combination,
                       **statistics(selected),
                       "successful_worsened_count": sum(
                           row["improvement_m"] < -1e-12 for row in successful),
                       "successful_worsened_fraction": (
                           sum(row["improvement_m"] < -1e-12 for row in successful)
                           / len(successful) if successful else math.nan)})
    return output


def add_quarantine_aggregates(rows):
    output = list(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["safety_rule_name"], row["profile"], row["threshold_m"],
                 row["recovery_required"], row["responder_id"])].append(row)
    for key, selected in sorted(grouped.items()):
        output.append({
            "safety_rule_name": key[0], "held_out_location": "ALL_SUM",
            "profile": key[1], "threshold_m": key[2], "recovery_required": key[3],
            "responder_id": key[4],
            "isolation_event_count": sum(row["isolation_event_count"] for row in selected),
            "successful_recovery_count": sum(
                row["successful_recovery_count"] for row in selected),
            "quarantine_rejection_count": sum(
                row["quarantine_rejection_count"] for row in selected),
            "isolation_duration_total_s": sum(
                row["isolation_duration_total_s"] for row in selected),
            "isolation_duration_median_s": None,
            "isolation_duration_maximum_s": max(
                row["isolation_duration_maximum_s"] for row in selected),
            "ended_isolated": sum(row["ended_isolated"] for row in selected),
        })
    return output


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"refusing empty CSV: {path.name}")
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def make_plots(rows, comparison, output_dir):
    all_summary = [row for row in comparison if row["period"] == "all"
                   and row["anchor_scope"] == "all"
                   and row["weighting"] == "update_weighted"]
    figure, axis = plt.subplots(figsize=(13, 8))
    axis.scatter([row["dp_success_fraction"] for row in all_summary],
                 [row["corrected_rmse_m"] for row in all_summary], s=40)
    for row in all_summary:
        axis.annotate(row["safety_rule_name"],
                      (row["dp_success_fraction"], row["corrected_rmse_m"]), fontsize=6)
    axis.set_xlabel("Coverage"); axis.set_ylabel("Held-out RMSE (m)")
    axis.set_title("Full-timeline causal safety: coverage versus RMSE")
    axis.grid(True, alpha=.3); figure.tight_layout()
    figure.savefig(output_dir / "full_timeline_coverage_vs_rmse.png", dpi=160); plt.close(figure)

    focus = [row for row in all_summary if row["safety_rule_name"] in (
        "P03_original", "P04_original", "P04_scale_0.75", "P04_scale_0.50",
        "P04_three_anchor_half")]
    figure, axis = plt.subplots(figsize=(12, 7))
    x = np.arange(len(focus)); width = .25
    axis.bar(x-width, [row["worsened_fraction"] for row in focus], width, label="any")
    axis.bar(x, [row["degradation_over_0p25m_fraction"] for row in focus], width,
             label=">0.25m")
    axis.bar(x+width, [row["degradation_over_1p00m_fraction"] for row in focus], width,
             label=">1m")
    axis.set_xticks(x, [row["safety_rule_name"] for row in focus], rotation=35)
    axis.set_ylabel("Fraction of all evaluation updates")
    axis.set_title("Full-timeline degradation comparison")
    axis.grid(True, axis="y", alpha=.3); axis.legend(); figure.tight_layout()
    figure.savefig(output_dir / "full_timeline_degradation_comparison.png", dpi=160)
    plt.close(figure)

    quarantine = [row for row in rows if "quarantine" in row["safety_rule_name"]
                  and row["safety_rule_name"] in (
                      "P04_quarantine_0.5m_recovery_3",
                      "P04_quarantine_1m_recovery_3",
                      "P04_quarantine_2m_recovery_3")]
    figure, axis = plt.subplots(figsize=(18, 8))
    for name in sorted({row["safety_rule_name"] for row in quarantine}):
        selected = sorted((row for row in quarantine if row["safety_rule_name"] == name),
                          key=lambda row: row["target_stamp_ns"])
        axis.plot([row["target_stamp_ns"]*1e-9 for row in selected],
                  [row["success"] for row in selected], linewidth=.7, label=name)
    axis.set_xlabel("ROS/bag stamp (s)"); axis.set_ylabel("dP accepted")
    axis.set_title("Full-timeline quarantine decisions at held-out evaluation stops")
    axis.grid(True, alpha=.3); axis.legend(); figure.tight_layout()
    figure.savefig(output_dir / "full_timeline_quarantine_vs_time.png", dpi=160)
    plt.close(figure)

    p04 = [row for row in rows if row["safety_rule_name"] == "P04_original"]
    by_stop = grouped_statistics(p04, "segment_id")
    figure, axis = plt.subplots(figsize=(16, 7)); x=np.arange(len(by_stop)); width=.38
    axis.bar(x-width/2, [row["baseline_rmse_m"] for row in by_stop], width,
             label="baseline")
    axis.bar(x+width/2, [row["corrected_rmse_m"] for row in by_stop], width,
             label="P04")
    axis.set_xticks(x, [f"S{int(row['segment_id']):02d}" for row in by_stop], rotation=60)
    axis.set_ylabel("RMSE (m)"); axis.set_title("Full-timeline P04 before/after by stop")
    axis.grid(True, axis="y", alpha=.3); axis.legend(); figure.tight_layout()
    figure.savefig(output_dir / "full_timeline_before_after_by_stop.png", dpi=160)
    plt.close(figure)

    successful = [row for row in rows if row["success"] and row["safety_rule_name"] in (
        "P03_original", "P04_original", "P04_scale_0.75", "P04_scale_0.50")]
    figure, axis = plt.subplots(figsize=(11, 8))
    for name in sorted({row["safety_rule_name"] for row in successful}):
        selected = [row for row in successful if row["safety_rule_name"] == name]
        axis.scatter([row["estimated_dp_norm_m"] for row in selected],
                     [row["improvement_m"] for row in selected], s=6, alpha=.25, label=name)
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xlabel("Applied dP norm (m)"); axis.set_ylabel("Actual improvement (m)")
    axis.set_title("Full-timeline dP versus held-out improvement")
    axis.grid(True, alpha=.3); axis.legend(); figure.tight_layout()
    figure.savefig(output_dir / "full_timeline_dp_vs_improvement.png", dpi=160)
    plt.close(figure)


def yaml_safe(value):
    if isinstance(value, dict):
        return {str(key): yaml_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [yaml_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    args = build_parser().parse_args()
    paths = {
        "replay_trajectory": require_file(args.replay_trajectory, "Replay trajectory"),
        "measurements": require_file(args.measurements, "UWB measurements"),
        "stops": require_file(args.stops, "stops CSV"),
        "control_points": require_file(args.control_points, "control YAML"),
        "anchors": require_file(args.anchors, "anchor YAML"),
        "original_dp_tool": require_file(args.original_dp_tool, "original dP tool"),
        "held_out_tool": require_file(args.held_out_tool, "held-out tool"),
        "safety_tool": require_file(args.safety_tool, "safety tool"),
    }
    module_paths = {
        "original_dp_tool": Path(dp_solver.__file__).resolve(),
        "held_out_tool": Path(held_out_source.__file__).resolve(),
        "safety_tool": Path(safety_source.__file__).resolve(),
    }
    for key, imported in module_paths.items():
        if paths[key] != imported:
            raise ValueError(f"imported {key} differs from exact input: {imported}")
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise ValueError(f"output directory exists; refusing overwrite: {output_dir}")
    if not math.isfinite(args.tag_height_m):
        raise ValueError("tag-height-m must be finite")
    if not math.isfinite(args.max_age_s) or args.max_age_s <= 0:
        raise ValueError("max-age-s must be finite and positive")

    headers = {"measurements": csv_header(paths["measurements"]),
               "stops": csv_header(paths["stops"])}
    with paths["control_points"].open() as stream:
        control_yaml = yaml.safe_load(stream)
    with paths["anchors"].open() as stream:
        anchor_yaml = yaml.safe_load(stream)
    stops = stop_fit.read_stops(paths["stops"])
    lever, groups, excluded = stop_fit.read_controls(paths["control_points"])
    replay_fit = stop_fit.read_trajectory(paths["replay_trajectory"])
    replay = dp_solver.load_trajectory(paths["replay_trajectory"], "Replay")
    anchor_lever, anchors = dp_solver.load_anchors(paths["anchors"])
    if not np.array_equal(lever, anchor_lever):
        raise ValueError("control and anchor lever arms differ")
    segment_ids = [segment_id for group in groups for segment_id in group.segment_ids]
    stop_fit.validate_segment_coverage(replay_fit, stops, segment_ids, "Replay")
    segment_observations = stop_fit.extract_segments(replay_fit, stops, segment_ids, lever)
    group_observations = stop_fit.combine_groups(groups, segment_observations)
    locations = defaultdict(list)
    for group in groups:
        locations[map_key(group.map_xy)].extend(group.segment_ids)
    if sorted(locations[(2.0, 3.0)]) != [3, 4, 29, 30, 31]:
        raise ValueError("(2,3) does not jointly hold out S3,S4,S29,S30,S31")
    start_ns = min(stops[segment_id].start_timestamp for segment_id in segment_ids)
    end_ns = max(stops[segment_id].end_timestamp for segment_id in segment_ids)
    measurements = load_measurements(paths["measurements"], start_ns, end_ns)

    all_rows = []
    all_quarantine = []
    fit_summaries = []
    for held_out_key, held_out_ids in sorted(locations.items()):
        fit, training = fit_leave_one(group_observations, held_out_key)
        held_out_segments = {segment_id: stops[segment_id] for segment_id in held_out_ids}
        rows, quarantine = process_location(
            replay, measurements, anchors, lever, fit, held_out_key, held_out_segments,
            start_ns, end_ns, args.tag_height_m, args.max_age_s)
        all_rows.extend(rows); all_quarantine.extend(quarantine)
        fit_summaries.append({
            "held_out_location": location_name(held_out_key),
            "held_out_segments": sorted(held_out_ids), "training_group_count": len(training),
            "scale_map_per_vins": fit.scale,
            "yaw_deg": math.degrees(math.atan2(fit.rotation[1,0], fit.rotation[0,0])),
            "R_map_vins": fit.rotation.tolist(), "t_map_vins": fit.translation.tolist(),
            "input_rank": fit.input_rank, **stop_fit.error_statistics(fit.errors)})
        print(f"Completed {location_name(held_out_key)}: full updates="
              f"{sum(start_ns <= int(value) <= end_ns for value in replay['timestamps_ns'])}, "
              f"evaluation rows total={len(all_rows)}", flush=True)

    comparison = compare_rules(all_rows, start_ns, end_ns)
    per_stop = grouped_statistics(all_rows, "segment_id")
    per_location = grouped_statistics(all_rows, "held_out_location")
    quarantine_output = add_quarantine_aggregates(all_quarantine)
    combinations = anchor_combination_statistics(all_rows)
    if output_dir.exists():
        raise ValueError(f"output directory appeared; refusing overwrite: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "full_timeline_safety_per_update.csv", all_rows)
    write_csv(output_dir / "full_timeline_safety_rule_comparison.csv", comparison)
    write_csv(output_dir / "full_timeline_safety_per_stop.csv", per_stop)
    write_csv(output_dir / "full_timeline_safety_per_location.csv", per_location)
    write_csv(output_dir / "full_timeline_quarantine_per_anchor.csv", quarantine_output)
    write_csv(output_dir / "full_timeline_anchor_combination_statistics.csv", combinations)
    make_plots(all_rows, comparison, output_dir)

    hashes = {name: sha256_file(path) for name, path in paths.items()}
    focus = [row for row in comparison if row["period"] == "all"
             and row["anchor_scope"] == "all" and row["weighting"] in (
                 "update_weighted", "stop_segment_equal", "map_location_equal")]
    summary = {
        "inputs": {name: {"path": str(path), "sha256": hashes[name]}
                   for name, path in paths.items()},
        "actual_fields": {
            "trajectory": list(dp_solver.TRAJECTORY_FIELDS),
            "trajectory_has_header": False,
            "measurement_header": list(headers["measurements"]),
            "stop_header": list(headers["stops"]),
            "control_yaml_keys": list(control_yaml.keys()),
            "anchor_yaml_keys": list(anchor_yaml.keys()),
        },
        "source_constants": {
            "history_size": dp_solver.HISTORY_SIZE,
            "modes": list(dp_solver.MODES),
            "compensation": "causal_predicted_change",
            "profiles": [item for item in dp_solver.RULE_PROFILES
                         if item["name"] in PROFILE_NAMES],
            "quarantine_scans": [list(item) for item in QUARANTINE_SCANS],
        },
        "validation": {
            "excluded_segments": excluded, "physical_location_count": len(locations),
            "timeline_start_ns": start_ns, "timeline_end_ns": end_ns,
            "full_replay_update_count_per_round": int(np.sum(
                (replay["timestamps_ns"] >= start_ns) & (replay["timestamps_ns"] <= end_ns))),
            "evaluation_row_count": len(all_rows),
            "held_out_fits": fit_summaries,
        },
        "causal_guarantees": {
            "latest_past_measurement_only": True, "max_age_s": args.max_age_s,
            "history_size_per_responder": dp_solver.HISTORY_SIZE,
            "same_source_may_feed_multiple_updates": True,
            "same_source_cannot_increment_recovery_more_than_once": True,
            "source_and_target_predictions_recomputed_with_each_held_out_sim2": True,
            "source_pose_interpolation_requires_right_bracket_not_after_current_target": True,
            "actual_stop_coordinates_attached_only_after_full_timeline_decisions": True,
        },
        "focused_results": focus,
        "no_final_rule_selected": True,
        "interpretation": (
            "Held-out stop XY is an offline map-control evaluation. It does not establish "
            "online coordinate initialization and no UWB sample is labelled LOS or NLOS."),
    }
    with (output_dir / "full_timeline_safety_summary.yaml").open("x") as stream:
        yaml.safe_dump(yaml_safe(summary), stream, sort_keys=False, allow_unicode=True)
    print(f"Full-timeline validation complete: rows={len(all_rows)}, output={output_dir}")
    print("No final safety rule or threshold selected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
