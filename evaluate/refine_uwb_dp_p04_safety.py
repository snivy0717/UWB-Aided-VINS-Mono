#!/usr/bin/env python3
"""Offline, causal safety refinement of held-out UWB XY dP results."""

import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

import evaluate_uwb_robust_dp_solver as dp_solver
import validate_uwb_dp_with_held_out_stop_controls as held_out


P04_RULE = "causal_predicted_change__three_nearest__P04"
P03_RULE = "causal_predicted_change__three_nearest__P03"
QUARANTINE_THRESHOLDS_M = (0.5, 1.0, 2.0)
QUARANTINE_RECOVERY_COUNTS = (2, 3, 5)
DP_NORM_LIMITS_M = (2.0, 3.0, 4.0, 5.0)
DP_CHANGE_LIMITS_M = (0.5, 1.0, 1.5, 2.0)
DP_SCALES = (0.25, 0.50, 0.75, 1.00)
QUALITY_FIELDS = ("snr_db", "noise", "vpeak", "range_error_estimate_m")


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze causal P04 failures and apply real-time-implementable dP gates and "
            "per-responder range-change quarantine to held-out stop validation results."
        )
    )
    parser.add_argument("--held-out-updates", required=True, type=Path)
    parser.add_argument("--severe-degradation", required=True, type=Path)
    parser.add_argument("--stops", required=True, type=Path)
    parser.add_argument("--control-points", required=True, type=Path)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--original-dp-tool", required=True, type=Path)
    parser.add_argument("--held-out-tool", required=True, type=Path)
    parser.add_argument("--max-age-s", type=float, default=0.24)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def require_file(path, label):
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"{label} is not a file: {resolved}")
    return resolved


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_header(path):
    with path.open(newline="") as stream:
        return tuple(next(csv.reader(stream)))


def parse_bool(value):
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"invalid exact boolean string: {value!r}")


def optional_float(value):
    if value is None or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def parse_ids(value):
    return tuple(int(item) for item in value.split(";") if item)


def load_updates(path):
    required = (
        "rule_name", "compensation", "mode", "profile", "target_stamp_ns",
        "associated_anchor_count", "associated_responder_ids", "success",
        "support_count", "solver_anchor_ids", "independent_validation_anchor_count",
        "validation_rmse_m", "geometry_condition_number", "gdop",
        "estimated_dp_x_m", "estimated_dp_y_m", "estimated_dp_norm_m",
        "candidate_dp_change_from_previous_accepted_m",
        "uwb_residual_before_rmse_m", "uwb_residual_after_rmse_m",
        "held_out_location", "segment_id", "replay_tag_map_x_m",
        "replay_tag_map_y_m", "actual_map_x_m", "actual_map_y_m",
        "baseline_error_m", "corrected_error_m", "improvement_m",
        "successful_dp_interval_s",
    )
    rows = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = [field for field in required if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError("held-out updates missing exact fields: " + ", ".join(missing))
        for raw in reader:
            row = dict(raw)
            row.update({
                "target_stamp_ns": int(raw["target_stamp_ns"]),
                "associated_anchor_count": int(raw["associated_anchor_count"]),
                "associated_ids": parse_ids(raw["associated_responder_ids"]),
                "success": parse_bool(raw["success"]),
                "support_count": int(raw["support_count"]),
                "solver_ids": parse_ids(raw["solver_anchor_ids"]),
                "independent_validation_anchor_count": int(
                    raw["independent_validation_anchor_count"]),
                "validation_rmse_m": optional_float(raw["validation_rmse_m"]),
                "geometry_condition_number": optional_float(raw["geometry_condition_number"]),
                "gdop": optional_float(raw["gdop"]),
                "estimated_dp_x_m": float(raw["estimated_dp_x_m"]),
                "estimated_dp_y_m": float(raw["estimated_dp_y_m"]),
                "estimated_dp_norm_m": float(raw["estimated_dp_norm_m"]),
                "candidate_dp_change_from_previous_accepted_m": optional_float(
                    raw["candidate_dp_change_from_previous_accepted_m"]),
                "uwb_residual_before_rmse_m": optional_float(
                    raw["uwb_residual_before_rmse_m"]),
                "uwb_residual_after_rmse_m": optional_float(
                    raw["uwb_residual_after_rmse_m"]),
                "segment_id": int(raw["segment_id"]),
                "replay_tag_map_x_m": float(raw["replay_tag_map_x_m"]),
                "replay_tag_map_y_m": float(raw["replay_tag_map_y_m"]),
                "actual_map_x_m": float(raw["actual_map_x_m"]),
                "actual_map_y_m": float(raw["actual_map_y_m"]),
                "baseline_error_m": float(raw["baseline_error_m"]),
                "corrected_error_m": float(raw["corrected_error_m"]),
                "improvement_m": float(raw["improvement_m"]),
                "successful_dp_interval_s": optional_float(raw["successful_dp_interval_s"]),
            })
            rows.append(row)
    expected_rules = {
        f"{compensation}__{mode}__{profile['name']}"
        for compensation in dp_solver.COMPENSATIONS
        for mode in dp_solver.MODES
        for profile in dp_solver.RULE_PROFILES
    }
    actual_rules = {row["rule_name"] for row in rows}
    if actual_rules != expected_rules:
        raise ValueError("held-out updates do not contain the exact 36 source rules")
    return rows


def load_measurements(path):
    required = ("header_stamp_s", "responder_id", "measured_range_m",
                "replay_predicted_range_m", *QUALITY_FIELDS)
    rows = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = [field for field in required if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError("UWB measurements missing exact fields: " + ", ".join(missing))
        for source_index, raw in enumerate(reader):
            item = {"source_index": source_index,
                    "stamp_s": float(raw["header_stamp_s"]),
                    "responder_id": int(raw["responder_id"]),
                    "measured_range_m": float(raw["measured_range_m"]),
                    "replay_predicted_range_m": float(raw["replay_predicted_range_m"])}
            item["stamp_ns"] = int(round(item["stamp_s"] * 1e9))
            for field in QUALITY_FIELDS:
                item[field] = optional_float(raw[field])
            if not all(math.isfinite(item[key]) for key in (
                "stamp_s", "measured_range_m", "replay_predicted_range_m"
            )):
                raise ValueError(f"non-finite UWB measurement at source row {source_index + 2}")
            rows.append(item)
    rows.sort(key=lambda row: (row["stamp_ns"], row["source_index"]))
    return rows


def reconstruct_associations(base_rows, measurements, max_age_s):
    target_by_location = defaultdict(set)
    for row in base_rows:
        target_by_location[row["held_out_location"]].add(row["target_stamp_ns"])
    output = {}
    for location, target_set in target_by_location.items():
        targets = sorted(target_set)
        latest = {}
        last_used = {}
        pointer = 0
        for target_ns in targets:
            while pointer < len(measurements) and measurements[pointer]["stamp_ns"] <= target_ns:
                item = measurements[pointer]
                latest[item["responder_id"]] = item
                pointer += 1
            associated = {}
            for responder_id, item in latest.items():
                age_s = target_ns * 1e-9 - item["stamp_s"]
                if not math.isfinite(age_s) or age_s < 0 or age_s > max_age_s:
                    continue
                enriched = dict(item)
                enriched["age_s"] = age_s
                enriched["repeated_from_previous_update"] = (
                    last_used.get(responder_id) == item["source_index"])
                last_used[responder_id] = item["source_index"]
                associated[responder_id] = enriched
            output[(location, target_ns)] = associated
    return output


def classify_improvement(value):
    if value > 1e-12:
        return "improved"
    if value < -1e-12:
        return "worsened"
    return "unchanged"


def enrich_p04_rows(rows, association_lookup, split_ns):
    output = []
    for row in rows:
        associated = association_lookup[(row["held_out_location"], row["target_stamp_ns"])]
        solver_measurements = [associated[responder_id] for responder_id in row["solver_ids"]
                               if responder_id in associated]
        if row["success"] and len(solver_measurements) != len(row["solver_ids"]):
            raise ValueError("cannot reconstruct every successful P04 solver measurement")
        item = dict(row)
        item.update({
            "outcome": classify_improvement(row["improvement_m"]),
            "period": "first_60_percent" if row["target_stamp_ns"] <= split_ns
            else "last_40_percent",
            "anchor_category": "exactly_three" if row["associated_anchor_count"] == 3
            else "at_least_four",
            "has_extra_anchor_validation": (
                row["independent_validation_anchor_count"] > 0),
            "solver_measurement_ages_s": ";".join(
                f"{measurement['responder_id']}:{measurement['age_s']:.12g}"
                for measurement in solver_measurements),
            "solver_measurement_source_indices": ";".join(
                f"{measurement['responder_id']}:{measurement['source_index']}"
                for measurement in solver_measurements),
            "solver_measurement_repeated_flags": ";".join(
                f"{measurement['responder_id']}:{int(measurement['repeated_from_previous_update'])}"
                for measurement in solver_measurements),
            "solver_any_repeated_measurement": any(
                measurement["repeated_from_previous_update"] for measurement in solver_measurements),
        })
        ages = [measurement["age_s"] for measurement in solver_measurements]
        item["solver_age_mean_s"] = float(np.mean(ages)) if ages else None
        item["solver_age_max_s"] = float(np.max(ages)) if ages else None
        for field in QUALITY_FIELDS:
            values = [measurement[field] for measurement in solver_measurements
                      if measurement[field] is not None]
            item[f"solver_{field}_mean"] = float(np.mean(values)) if values else None
            item[f"solver_{field}_median"] = float(np.median(values)) if values else None
            item[f"solver_{field}_minimum"] = float(np.min(values)) if values else None
            item[f"solver_{field}_maximum"] = float(np.max(values)) if values else None
        output.append(item)
    return output


def finite_values(rows, field):
    return np.asarray([float(row[field]) for row in rows
                       if row.get(field) is not None and math.isfinite(float(row[field]))])


def distribution(rows, field, prefix):
    values = finite_values(rows, field)
    if not values.size:
        return {f"{prefix}_count": 0}
    return {
        f"{prefix}_count": int(values.size),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p10": float(np.percentile(values, 10)),
        f"{prefix}_p90": float(np.percentile(values, 90)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
        f"{prefix}_maximum": float(np.max(values)),
    }


def failure_mode_statistics(rows):
    output = []
    dimensions = (
        ("outcome",), ("outcome", "period"), ("outcome", "anchor_category"),
        ("outcome", "has_extra_anchor_validation"),
    )
    fields = (
        "estimated_dp_norm_m", "candidate_dp_change_from_previous_accepted_m",
        "successful_dp_interval_s", "associated_anchor_count", "support_count",
        "solver_age_mean_s", "solver_age_max_s", "geometry_condition_number", "gdop",
        "uwb_residual_before_rmse_m", "uwb_residual_after_rmse_m",
        "solver_snr_db_mean", "solver_noise_mean", "solver_vpeak_mean",
        "solver_range_error_estimate_m_mean",
    )
    for keys in dimensions:
        grouped = defaultdict(list)
        for row in rows:
            grouped[tuple(row[key] for key in keys)].append(row)
        for key, selected in sorted(grouped.items(), key=lambda item: str(item[0])):
            entry = {"grouping": "+".join(keys), **dict(zip(keys, key)),
                     "record_count": len(selected),
                     "repeated_measurement_record_count": sum(
                         row["solver_any_repeated_measurement"] for row in selected),
                     "repeated_measurement_fraction": float(np.mean([
                         row["solver_any_repeated_measurement"] for row in selected])),
                     "exactly_three_count": sum(
                         row["associated_anchor_count"] == 3 for row in selected),
                     "extra_validation_count": sum(
                         row["has_extra_anchor_validation"] for row in selected)}
            for field in fields:
                entry.update(distribution(selected, field, field))
            output.append(entry)
    return output


def anchor_combination_statistics(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["solver_anchor_ids"], row["anchor_category"],
                 row["has_extra_anchor_validation"])].append(row)
    output = []
    for key, selected in sorted(grouped.items(), key=lambda item: str(item[0])):
        successful = [row for row in selected if row["success"]]
        worsened = [row for row in successful if row["improvement_m"] < -1e-12]
        output.append({
            "solver_anchor_ids": key[0], "anchor_category": key[1],
            "has_extra_anchor_validation": key[2], "update_count": len(selected),
            "success_count": len(successful), "worsened_count": len(worsened),
            "worsened_fraction_of_success": len(worsened) / len(successful)
            if successful else math.nan,
            "degradation_over_0p25m_count": sum(
                row["improvement_m"] < -0.25 for row in successful),
            "improvement_mean_m": float(np.mean([row["improvement_m"] for row in selected])),
            **distribution(successful, "estimated_dp_norm_m", "successful_dp_norm_m"),
            **distribution(successful, "geometry_condition_number", "geometry_condition"),
            **distribution(successful, "gdop", "gdop"),
            **distribution(successful, "solver_age_max_s", "solver_age_max_s"),
        })
    return output


def evaluate_dp(row, accepted, effective_dp, variant_name, family, diagnostics=None):
    actual = np.array([row["actual_map_x_m"], row["actual_map_y_m"]])
    replay = np.array([row["replay_tag_map_x_m"], row["replay_tag_map_y_m"]])
    effective_dp = np.asarray(effective_dp if accepted else np.zeros(2), dtype=float)
    baseline = float(np.linalg.norm(replay - actual))
    corrected = float(np.linalg.norm(replay + effective_dp - actual))
    result = dict(row)
    result.update({
        "safety_rule_name": variant_name, "safety_family": family,
        "safety_success": bool(accepted), "safety_fallback_to_vins": not accepted,
        "safety_dp_x_m": float(effective_dp[0]), "safety_dp_y_m": float(effective_dp[1]),
        "safety_dp_norm_m": float(np.linalg.norm(effective_dp)),
        "safety_corrected_error_m": corrected,
        "safety_improvement_m": baseline - corrected,
    })
    if diagnostics:
        result.update(diagnostics)
    return result


def simulate_simple_variant(base_rows, name, family, dp_norm_limit=None,
                            dp_change_limit=None, scale=1.0, three_policy="direct",
                            require_extra_validation=False):
    output = []
    for location in sorted({row["held_out_location"] for row in base_rows}):
        selected = sorted((row for row in base_rows if row["held_out_location"] == location),
                          key=lambda row: row["target_stamp_ns"])
        previous = np.zeros(2)
        for row in selected:
            candidate = np.array([row["estimated_dp_x_m"], row["estimated_dp_y_m"]])
            accepted = bool(row["success"])
            reason = "source_rule_rejected" if not accepted else "accepted"
            effective_scale = scale
            if accepted and dp_norm_limit is not None and np.linalg.norm(candidate) > dp_norm_limit:
                accepted, reason = False, "safety_dp_norm_limit"
            if accepted and row["associated_anchor_count"] == 3:
                if three_policy == "half":
                    effective_scale *= 0.5
                elif three_policy == "fallback":
                    accepted, reason = False, "three_anchor_fallback"
            if accepted and row["associated_anchor_count"] >= 4 and require_extra_validation:
                valid = (row["independent_validation_anchor_count"] > 0
                         and row["validation_rmse_m"] is not None
                         and row["validation_rmse_m"] <= float(row["validation_residual_threshold_m"]))
                if not valid:
                    accepted, reason = False, "extra_anchor_validation_failed"
            effective = candidate * effective_scale
            change = float(np.linalg.norm(effective - previous))
            if accepted and dp_change_limit is not None and change > dp_change_limit:
                accepted, reason = False, "safety_dp_change_limit"
            if accepted:
                previous = effective.copy()
            output.append(evaluate_dp(
                row, accepted, effective, name, family,
                {"safety_decision_reason": reason,
                 "safety_candidate_change_from_previous_m": change,
                 "applied_dp_scale": effective_scale,
                 "quarantine_event_count": 0, "quarantine_duration_s": 0.0,
                 "successful_recovery_count": 0, "quarantine_rejection_count": 0,
                 "quarantine_rejected_responder_ids": ""}
            ))
    return output


def simulate_quarantine(base_rows, association_lookup, threshold, recovery_required):
    output = []
    diagnostics = []
    profile = base_rows[0]["profile"]
    for location in sorted({row["held_out_location"] for row in base_rows}):
        selected = sorted((row for row in base_rows if row["held_out_location"] == location),
                          key=lambda row: row["target_stamp_ns"])
        states = defaultdict(lambda: {
            "last_measured": None, "last_predicted": None, "last_stamp_ns": None,
            "last_seen_source_index": None,
            "isolated": False, "isolation_start_ns": None, "recovery_count": 0,
            "events": 0, "rejections": 0, "recoveries": 0, "durations": [],
        })
        for row in selected:
            associated = association_lookup[(location, row["target_stamp_ns"])]
            geometry_ok = (row["associated_anchor_count"] >= 3
                           and row["support_count"] >= 3
                           and row["geometry_condition_number"] is not None
                           and math.isfinite(row["geometry_condition_number"]))
            rejected_ids = []
            for responder_id, measurement in sorted(associated.items()):
                state = states[responder_id]
                if state["last_seen_source_index"] == measurement["source_index"]:
                    if state["isolated"]:
                        state["rejections"] += 1
                        rejected_ids.append(responder_id)
                    continue
                state["last_seen_source_index"] = measurement["source_index"]
                disagreement = None
                if state["last_measured"] is not None:
                    disagreement = ((measurement["measured_range_m"] - state["last_measured"])
                                    - (measurement["replay_predicted_range_m"]
                                       - state["last_predicted"]))
                passes = disagreement is None or abs(disagreement) <= threshold
                if not state["isolated"]:
                    if passes:
                        state.update({"last_measured": measurement["measured_range_m"],
                                      "last_predicted": measurement["replay_predicted_range_m"],
                                      "last_stamp_ns": measurement["stamp_ns"]})
                    else:
                        state["isolated"] = True
                        state["isolation_start_ns"] = row["target_stamp_ns"]
                        state["recovery_count"] = 0
                        state["events"] += 1
                        state["rejections"] += 1
                        rejected_ids.append(responder_id)
                else:
                    if passes and geometry_ok:
                        state["recovery_count"] += 1
                        if state["recovery_count"] >= recovery_required:
                            state["isolated"] = False
                            state["recoveries"] += 1
                            state["durations"].append(
                                (row["target_stamp_ns"] - state["isolation_start_ns"]) * 1e-9)
                            state.update({"last_measured": measurement["measured_range_m"],
                                          "last_predicted": measurement["replay_predicted_range_m"],
                                          "last_stamp_ns": measurement["stamp_ns"],
                                          "isolation_start_ns": None, "recovery_count": 0})
                        else:
                            state["rejections"] += 1
                            rejected_ids.append(responder_id)
                    else:
                        state["recovery_count"] = 0
                        state["rejections"] += 1
                        rejected_ids.append(responder_id)
            solver_rejected = sorted(set(row["solver_ids"]) & set(rejected_ids))
            accepted = row["success"] and not solver_rejected
            candidate = np.array([row["estimated_dp_x_m"], row["estimated_dp_y_m"]])
            output.append(evaluate_dp(
                row, accepted, candidate,
                f"{profile}_quarantine_disagreement_{threshold:g}m_recovery_{recovery_required}",
                "causal_quarantine",
                {"safety_decision_reason": "accepted" if accepted else (
                    "quarantine_rejected_solver_anchor" if row["success"] else "source_rule_rejected"),
                 "safety_candidate_change_from_previous_m": row[
                     "candidate_dp_change_from_previous_accepted_m"],
                 "applied_dp_scale": 1.0,
                 "quarantine_threshold_m": threshold,
                 "quarantine_recovery_required": recovery_required,
                 "quarantine_rejected_responder_ids": ";".join(map(str, solver_rejected))}
            ))
        end_ns = selected[-1]["target_stamp_ns"]
        for responder_id, state in sorted(states.items()):
            durations = list(state["durations"])
            if state["isolated"] and state["isolation_start_ns"] is not None:
                durations.append((end_ns - state["isolation_start_ns"]) * 1e-9)
            diagnostics.append({
                "profile": profile, "held_out_location": location,
                "threshold_m": threshold, "recovery_required": recovery_required,
                "responder_id": responder_id, "isolation_event_count": state["events"],
                "rejection_count": state["rejections"],
                "successful_recovery_count": state["recoveries"],
                "isolation_duration_total_s": float(np.sum(durations)) if durations else 0.0,
                "isolation_duration_median_s": float(np.median(durations)) if durations else 0.0,
                "isolation_duration_maximum_s": float(np.max(durations)) if durations else 0.0,
                "ended_isolated": state["isolated"],
            })
    aggregate = defaultdict(lambda: {"events": 0, "rejections": 0, "recoveries": 0,
                                     "duration": 0.0})
    for item in diagnostics:
        key = item["responder_id"]
        aggregate[key]["events"] += item["isolation_event_count"]
        aggregate[key]["rejections"] += item["rejection_count"]
        aggregate[key]["recoveries"] += item["successful_recovery_count"]
        aggregate[key]["duration"] += item["isolation_duration_total_s"]
    for row in output:
        row["quarantine_event_count"] = sum(item["events"] for item in aggregate.values())
        row["quarantine_duration_s"] = sum(item["duration"] for item in aggregate.values())
        row["successful_recovery_count"] = sum(item["recoveries"] for item in aggregate.values())
        row["quarantine_rejection_count"] = sum(
            item["rejections"] for item in aggregate.values())
    return output, diagnostics


def safety_statistics(rows):
    baseline = np.asarray([row["baseline_error_m"] for row in rows])
    corrected = np.asarray([row["safety_corrected_error_m"] for row in rows])
    improvement = np.asarray([row["safety_improvement_m"] for row in rows])
    success = np.asarray([row["safety_success"] for row in rows], dtype=bool)
    result = {
        "update_count": len(rows), "dp_success_count": int(np.sum(success)),
        "vins_fallback_count": int(np.sum(~success)),
        "dp_success_fraction": float(np.mean(success)),
        "baseline_rmse_m": float(np.sqrt(np.mean(baseline * baseline))),
        "corrected_rmse_m": float(np.sqrt(np.mean(corrected * corrected))),
        "improvement_mean_m": float(np.mean(improvement)),
        "improvement_median_m": float(np.median(improvement)),
        "corrected_better_count": int(np.sum(improvement > 1e-12)),
        "corrected_better_fraction": float(np.mean(improvement > 1e-12)),
        "corrected_worse_count": int(np.sum(improvement < -1e-12)),
        "corrected_worse_fraction": float(np.mean(improvement < -1e-12)),
    }
    for threshold in (0.25, 0.50, 1.00):
        label = f"degradation_over_{threshold:.2f}m".replace(".", "p")
        mask = improvement < -threshold
        result[f"{label}_count"] = int(np.sum(mask))
        result[f"{label}_fraction"] = float(np.mean(mask))
    result.update(distribution([row for row in rows if row["safety_success"]],
                               "safety_dp_norm_m", "successful_dp_norm_m"))
    result.update(distribution([row for row in rows if row["safety_success"]],
                               "safety_candidate_change_from_previous_m",
                               "successful_dp_change_m"))
    result["exactly_three_success_count"] = sum(
        row["safety_success"] and row["associated_anchor_count"] == 3 for row in rows)
    result["at_least_four_success_count"] = sum(
        row["safety_success"] and row["associated_anchor_count"] >= 4 for row in rows)
    result["three_without_extra_validation_count"] = sum(
        row["safety_success"] and row["associated_anchor_count"] == 3
        and row["independent_validation_anchor_count"] == 0 for row in rows)
    result["at_least_four_with_extra_validation_count"] = sum(
        row["safety_success"] and row["associated_anchor_count"] >= 4
        and row["independent_validation_anchor_count"] > 0 for row in rows)
    result["quarantine_event_count"] = rows[0].get("quarantine_event_count", 0)
    result["quarantine_duration_s"] = rows[0].get("quarantine_duration_s", 0.0)
    result["successful_recovery_count"] = rows[0].get("successful_recovery_count", 0)
    result["quarantine_rejection_count"] = rows[0].get("quarantine_rejection_count", 0)
    return result


def weighted_safety_statistics(rows, unit_key):
    counts = Counter(row[unit_key] for row in rows)
    weights = np.asarray([1.0 / counts[row[unit_key]] for row in rows])
    weights /= np.sum(weights)
    baseline = np.asarray([row["baseline_error_m"] for row in rows])
    corrected = np.asarray([row["safety_corrected_error_m"] for row in rows])
    improvement = np.asarray([row["safety_improvement_m"] for row in rows])
    success = np.asarray([row["safety_success"] for row in rows], dtype=bool)
    result = safety_statistics(rows)
    result.update({
        "weighting_unit_count": len(counts),
        "dp_success_fraction": float(np.sum(weights * success)),
        "baseline_rmse_m": float(np.sqrt(np.sum(weights * baseline * baseline))),
        "corrected_rmse_m": float(np.sqrt(np.sum(weights * corrected * corrected))),
        "improvement_mean_m": float(np.sum(weights * improvement)),
        "corrected_better_fraction": float(np.sum(weights * (improvement > 1e-12))),
        "corrected_worse_fraction": float(np.sum(weights * (improvement < -1e-12))),
    })
    for threshold in (0.25, 0.50, 1.00):
        label = f"degradation_over_{threshold:.2f}m".replace(".", "p")
        result[f"{label}_fraction"] = float(np.sum(weights * (improvement < -threshold)))
    return result


def summarize_variants(variant_rows, split_ns):
    output = []
    p04_original = variant_rows["P04_original"]
    original_stats = safety_statistics(p04_original)
    original_success_by_key = {
        (row["held_out_location"], row["target_stamp_ns"]): row
        for row in p04_original if row["safety_success"]}
    for name, rows in sorted(variant_rows.items()):
        for period, selected in (
            ("all", rows),
            ("first_60_percent", [row for row in rows if row["target_stamp_ns"] <= split_ns]),
            ("last_40_percent", [row for row in rows if row["target_stamp_ns"] > split_ns]),
        ):
            if not selected:
                continue
            for weighting, unit in (("update_weighted", None),
                                    ("stop_segment_equal", "segment_id"),
                                    ("map_location_equal", "held_out_location")):
                stats = safety_statistics(selected) if unit is None else weighted_safety_statistics(
                    selected, unit)
                stats.update({"safety_rule_name": name,
                              "safety_family": selected[0]["safety_family"],
                              "source_profile": selected[0]["profile"],
                              "source_mode": selected[0]["mode"],
                              "source_compensation": selected[0]["compensation"],
                              "period": period, "weighting": weighting})
                if period == "all" and weighting == "update_weighted":
                    accepted_keys = {(row["held_out_location"], row["target_stamp_ns"])
                                     for row in selected if row["safety_success"]}
                    removed = [row for key, row in original_success_by_key.items()
                               if key not in accepted_keys]
                    stats.update({
                        "coverage_change_vs_original_p04": (
                            stats["dp_success_fraction"] - original_stats["dp_success_fraction"]),
                        "corrected_rmse_change_vs_original_p04_m": (
                            stats["corrected_rmse_m"] - original_stats["corrected_rmse_m"]),
                        "removed_original_p04_success_count": len(removed),
                        "removed_original_p04_erroneous_corrections": sum(
                            row["safety_improvement_m"] < -1e-12 for row in removed),
                        "removed_original_p04_beneficial_corrections": sum(
                            row["safety_improvement_m"] > 1e-12 for row in removed),
                    })
                output.append(stats)
    return output


def grouped_variant_statistics(variant_rows, key):
    output = []
    for name, rows in sorted(variant_rows.items()):
        grouped = defaultdict(list)
        for row in rows:
            grouped[row[key]].append(row)
        for value, selected in sorted(grouped.items(), key=lambda item: str(item[0])):
            output.append({"safety_rule_name": name,
                           "safety_family": selected[0]["safety_family"], key: value,
                           **safety_statistics(selected)})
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


def make_plots(p04_rows, comparison, quarantine_rows, output_dir):
    successful = [row for row in p04_rows if row["success"]]
    figure, axis = plt.subplots(figsize=(11, 8))
    colors = {"improved": "green", "worsened": "red", "unchanged": "gray"}
    for outcome in colors:
        selected = [row for row in successful if row["outcome"] == outcome]
        axis.scatter([row["estimated_dp_norm_m"] for row in selected],
                     [row["improvement_m"] for row in selected], s=7, alpha=.35,
                     color=colors[outcome], label=outcome)
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xlabel("Accepted P04 dP norm (m)"); axis.set_ylabel("Actual improvement (m)")
    axis.set_title("P04 held-out improvement versus dP norm")
    axis.grid(True, alpha=.3); axis.legend(); figure.tight_layout()
    figure.savefig(output_dir / "p04_improvement_vs_dp_norm.png", dpi=160); plt.close(figure)

    combinations = anchor_combination_statistics(p04_rows)
    figure, axis = plt.subplots(figsize=(14, 7))
    axis.bar(np.arange(len(combinations)),
             [row["worsened_fraction_of_success"] for row in combinations])
    axis.set_xticks(np.arange(len(combinations)),
                    [row["solver_anchor_ids"] for row in combinations], rotation=60)
    axis.set_ylabel("Worsened fraction of successful dP")
    axis.set_title("P04 degradation by solver anchor combination")
    axis.grid(True, axis="y", alpha=.3); figure.tight_layout()
    figure.savefig(output_dir / "p04_degradation_by_anchor_combination.png", dpi=160)
    plt.close(figure)

    selected = [row for row in comparison
                if row["period"] == "all" and row["weighting"] == "update_weighted"
                and (row["source_profile"] in ("P03", "P04"))]
    figure, axis = plt.subplots(figsize=(16, 8))
    axis.scatter([row["dp_success_fraction"] for row in selected],
                 [row["corrected_rmse_m"] for row in selected], s=35)
    for row in selected:
        axis.annotate(row["safety_rule_name"],
                      (row["dp_success_fraction"], row["corrected_rmse_m"]), fontsize=6)
    axis.set_xlabel("Correction coverage"); axis.set_ylabel("Held-out corrected RMSE (m)")
    axis.set_title("Safety coverage versus held-out position error")
    axis.grid(True, alpha=.3); figure.tight_layout()
    figure.savefig(output_dir / "p04_safety_coverage_vs_error.png", dpi=160); plt.close(figure)

    focus_names = ["P03_original", "P04_original", "P04_dp_norm_2m",
                   "P04_dp_change_1m", "P04_three_anchor_half",
                   "P04_conservative_combo"]
    focus = [row for row in selected if row["safety_rule_name"] in focus_names]
    figure, axis = plt.subplots(figsize=(13, 7))
    x = np.arange(len(focus)); width = .38
    axis.bar(x-width/2, [row["baseline_rmse_m"] for row in focus], width, label="baseline")
    axis.bar(x+width/2, [row["corrected_rmse_m"] for row in focus], width, label="corrected")
    axis.set_xticks(x, [row["safety_rule_name"] for row in focus], rotation=50)
    axis.set_ylabel("RMSE (m)"); axis.set_title("Position error before and after safety rules")
    axis.grid(True, axis="y", alpha=.3); axis.legend(); figure.tight_layout()
    figure.savefig(output_dir / "p04_before_after_safety_rules.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(18, 8))
    for name in sorted({row["safety_rule_name"] for row in quarantine_rows}):
        if not ("P04" in name and ("_1m_" in name or "_0.5m_" in name)):
            continue
        rows = sorted((row for row in quarantine_rows if row["safety_rule_name"] == name),
                      key=lambda row: row["target_stamp_ns"])
        axis.plot([row["target_stamp_ns"] * 1e-9 for row in rows],
                  [row["safety_success"] for row in rows], linewidth=.7, alpha=.7, label=name)
    axis.set_xlabel("ROS/bag stamp (s)"); axis.set_ylabel("dP accepted")
    axis.set_title("P04 causal quarantine decisions over time")
    axis.grid(True, alpha=.3); axis.legend(fontsize=6); figure.tight_layout()
    figure.savefig(output_dir / "p04_quarantine_vs_time.png", dpi=160); plt.close(figure)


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
        "held_out_updates": require_file(args.held_out_updates, "held-out updates"),
        "severe_degradation": require_file(args.severe_degradation, "severe degradation"),
        "stops": require_file(args.stops, "stops CSV"),
        "control_points": require_file(args.control_points, "control-point YAML"),
        "measurements": require_file(args.measurements, "UWB measurements"),
        "original_dp_tool": require_file(args.original_dp_tool, "original dP tool"),
        "held_out_tool": require_file(args.held_out_tool, "held-out validation tool"),
    }
    if paths["original_dp_tool"] != Path(dp_solver.__file__).resolve():
        raise ValueError("imported original dP module differs from the exact input path")
    if paths["held_out_tool"] != Path(held_out.__file__).resolve():
        raise ValueError("imported held-out module differs from the exact input path")
    if dp_solver.__name__ == "__main__" or held_out.__name__ == "__main__":
        raise ValueError("module import/main guard validation failed")
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise ValueError(f"output directory exists; refusing overwrite: {output_dir}")
    if not math.isfinite(args.max_age_s) or args.max_age_s <= 0:
        raise ValueError("max-age-s must be finite and positive")

    headers = {key: csv_header(paths[key]) for key in (
        "held_out_updates", "severe_degradation", "stops", "measurements")}
    with paths["control_points"].open() as stream:
        control_yaml = yaml.safe_load(stream)
    profiles = {item["name"]: item for item in dp_solver.RULE_PROFILES}
    expected_p03 = {"validation_residual_threshold_m": 1.0, "max_dp_norm_m": 2.0,
                    "max_adjacent_dp_change_m": 1.0, "minimum_support": 3}
    expected_p04 = {"validation_residual_threshold_m": 2.0, "max_dp_norm_m": 5.0,
                    "max_adjacent_dp_change_m": 2.0, "minimum_support": 3}
    for name, expected in (("P03", expected_p03), ("P04", expected_p04)):
        actual = {key: profiles[name][key] for key in expected}
        if actual != expected:
            raise ValueError(f"source {name} constants differ: {actual}")

    rows = load_updates(paths["held_out_updates"])
    measurements = load_measurements(paths["measurements"])
    base_by_rule = defaultdict(list)
    for row in rows:
        base_by_rule[row["rule_name"]].append(row)
    p04_base = base_by_rule[P04_RULE]
    p03_base = base_by_rule[P03_RULE]
    start_ns = min(row["target_stamp_ns"] for row in p04_base)
    end_ns = max(row["target_stamp_ns"] for row in p04_base)
    split_ns = start_ns + int(.60 * (end_ns - start_ns))
    association_lookup = reconstruct_associations(p04_base, measurements, args.max_age_s)
    p04_enriched = enrich_p04_rows(p04_base, association_lookup, split_ns)

    variant_rows = {}
    for rule_name, source_rows in sorted(base_by_rule.items()):
        profile = source_rows[0]["profile"]
        variant_rows[f"source_{rule_name}"] = simulate_simple_variant(
            source_rows, f"source_{rule_name}", "source_P01_to_P06_summary")
    variant_rows["P03_original"] = simulate_simple_variant(
        p03_base, "P03_original", "primary_reference")
    variant_rows["P04_original"] = simulate_simple_variant(
        p04_base, "P04_original", "primary_reference")
    for limit in DP_NORM_LIMITS_M:
        name = f"P04_dp_norm_{limit:g}m"
        variant_rows[name] = simulate_simple_variant(
            p04_base, name, "single_factor_dp_norm", dp_norm_limit=limit)
    for limit in DP_CHANGE_LIMITS_M:
        name = f"P04_dp_change_{limit:g}m"
        variant_rows[name] = simulate_simple_variant(
            p04_base, name, "single_factor_dp_change", dp_change_limit=limit)
    for scale in DP_SCALES:
        name = f"P04_scale_{scale:.2f}"
        variant_rows[name] = simulate_simple_variant(
            p04_base, name, "single_factor_scale", scale=scale)
    for policy in ("direct", "half", "fallback"):
        name = f"P04_three_anchor_{policy}"
        variant_rows[name] = simulate_simple_variant(
            p04_base, name, "single_factor_three_anchor", three_policy=policy)
    for required in (False, True):
        name = "P04_extra_validation_required" if required else "P04_extra_validation_not_required"
        variant_rows[name] = simulate_simple_variant(
            p04_base, name, "single_factor_extra_validation",
            require_extra_validation=required)

    quarantine_diagnostics = []
    quarantine_rows = []
    for profile, source_rows in (("P03", p03_base), ("P04", p04_base)):
        for threshold in QUARANTINE_THRESHOLDS_M:
            for recovery in QUARANTINE_RECOVERY_COUNTS:
                simulated, diagnostics = simulate_quarantine(
                    source_rows, association_lookup, threshold, recovery)
                name = simulated[0]["safety_rule_name"]
                variant_rows[name] = simulated
                quarantine_rows.extend(simulated)
                quarantine_diagnostics.extend(diagnostics)

    # Predeclared, logically bounded combinations; no data-dependent threshold selection.
    variant_rows["P04_balanced_combo"] = simulate_simple_variant(
        p04_base, "P04_balanced_combo", "bounded_combination",
        dp_norm_limit=3.0, dp_change_limit=1.0, three_policy="half",
        require_extra_validation=True)
    variant_rows["P04_conservative_combo"] = simulate_simple_variant(
        p04_base, "P04_conservative_combo", "bounded_combination",
        dp_norm_limit=2.0, dp_change_limit=0.5, three_policy="fallback",
        require_extra_validation=True)

    failure_stats = failure_mode_statistics(p04_enriched)
    failure_records = [row for row in p04_enriched
                       if row["success"] and row["improvement_m"] < -1e-12]
    combination_stats = anchor_combination_statistics(p04_enriched)
    comparison = summarize_variants(variant_rows, split_ns)
    per_stop = grouped_variant_statistics(variant_rows, "segment_id")
    per_location = grouped_variant_statistics(variant_rows, "held_out_location")

    if output_dir.exists():
        raise ValueError(f"output directory appeared; refusing overwrite: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "p04_failure_mode_statistics.csv", failure_stats)
    write_csv(output_dir / "p04_failure_records.csv", failure_records)
    write_csv(output_dir / "p04_anchor_combination_statistics.csv", combination_stats)
    write_csv(output_dir / "p04_causal_quarantine_results.csv", quarantine_diagnostics)
    write_csv(output_dir / "p04_dp_safety_rule_comparison.csv", comparison)
    write_csv(output_dir / "p04_per_stop_statistics.csv", per_stop)
    write_csv(output_dir / "p04_per_location_statistics.csv", per_location)
    make_plots(p04_enriched, comparison, quarantine_rows, output_dir)

    input_hashes = {name: sha256_file(path) for name, path in paths.items()}
    focus_names = {
        "P03_original", "P04_original", "P04_dp_norm_2m", "P04_dp_norm_3m",
        "P04_dp_norm_4m", "P04_dp_norm_5m", "P04_dp_change_0.5m",
        "P04_dp_change_1m", "P04_dp_change_1.5m", "P04_dp_change_2m",
        "P04_scale_0.25", "P04_scale_0.50", "P04_scale_0.75", "P04_scale_1.00",
        "P04_three_anchor_direct", "P04_three_anchor_half",
        "P04_three_anchor_fallback", "P04_extra_validation_required",
        "P04_extra_validation_not_required", "P04_balanced_combo",
        "P04_conservative_combo",
    }
    summary = {
        "inputs": {name: {"path": str(path), "sha256": input_hashes[name]}
                   for name, path in paths.items()},
        "actual_headers": {name: list(header) for name, header in headers.items()},
        "control_yaml_keys": list(control_yaml.keys()),
        "control_group_keys": list(control_yaml["control_groups"][0].keys()),
        "source_constants": {
            "history_size": dp_solver.HISTORY_SIZE,
            "modes": list(dp_solver.MODES),
            "compensations": list(dp_solver.COMPENSATIONS),
            "profiles": list(dp_solver.RULE_PROFILES),
        },
        "module_import_guard": {
            "original_dp_main_not_executed": True,
            "held_out_main_not_executed": True,
        },
        "association_reconstruction": {
            "selection": "latest UWB header stamp <= target stamp, age <= max_age_s",
            "max_age_s": args.max_age_s,
            "same_measurement_reuse_preserved": True,
            "quality_fields": list(QUALITY_FIELDS),
            "prediction_field_for_quarantine": "replay_predicted_range_m",
            "prediction_provenance_limit": (
                "This field is an existing Replay-map prediction in the measurement CSV. "
                "It does not use held-out stop error, but it originates from the previously "
                "generated Replay Sim(2), not a newly refitted per-location prediction."
            ),
        },
        "quarantine_definition": {
            "disagreement": (
                "(current_measured-last_accepted_measured) - "
                "(current_replay_predicted-last_accepted_replay_predicted)"
            ),
            "thresholds_m": list(QUARANTINE_THRESHOLDS_M),
            "recovery_counts": list(QUARANTINE_RECOVERY_COUNTS),
            "rejected_measurement_does_not_update_history": True,
            "recovery_is_causal_and_requires_current_source_geometry_success": True,
            "no_neighbor_measurement_substitution": True,
        },
        "bounded_combinations": {
            "P04_balanced_combo": (
                "max dP 3m, max adjacent applied dP change 1m, half dP for exactly "
                "three anchors, extra validation required when >=4 anchors"),
            "P04_conservative_combo": (
                "max dP 2m, max adjacent applied dP change 0.5m, fallback for exactly "
                "three anchors, extra validation required when >=4 anchors"),
            "selection": "predeclared logical combinations; not selected from held-out outcome",
        },
        "p04_failure_record_count": len(failure_records),
        "focused_all_update_weighted_results": [row for row in comparison
                                                if row["period"] == "all"
                                                and row["weighting"] == "update_weighted"
                                                and (row["safety_rule_name"] in focus_names
                                                     or row["safety_family"] == "causal_quarantine")],
        "interpretation_limits": {
            "no_LOS_or_NLOS_labels": True,
            "associations_are_not_causal_explanations": True,
            "actual_stop_error_used_only_for_evaluation": True,
            "no_formal_realtime_threshold_selected": True,
            "no_VINS_state_or_corrected_odometry_modified": True,
        },
    }
    with (output_dir / "p04_safety_summary.yaml").open("x") as stream:
        yaml.safe_dump(yaml_safe(summary), stream, sort_keys=False, allow_unicode=True)

    print(f"Held-out update header ({len(headers['held_out_updates'])}): "
          f"{headers['held_out_updates']}")
    print(f"UWB measurement header ({len(headers['measurements'])}): {headers['measurements']}")
    print(f"P04 enriched rows: {len(p04_enriched)}; failure records: {len(failure_records)}")
    print(f"Safety variants: {len(variant_rows)}")
    print(f"Output: {output_dir}")
    print("No formal real-time threshold or LOS/NLOS label was selected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
