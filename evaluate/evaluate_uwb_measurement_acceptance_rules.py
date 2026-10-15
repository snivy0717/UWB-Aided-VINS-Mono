#!/usr/bin/env python3
"""Offline, causal evaluation of candidate UWB measurement acceptance rules."""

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


REQUIRED_FIELDS = (
    "header_stamp_s",
    "host_timestamp_s",
    "responder_id",
    "measured_range_m",
    "reference_predicted_range_m",
    "reference_residual_m",
    "replay_predicted_range_m",
    "replay_residual_m",
    "snr_db",
    "noise",
    "vpeak",
    "range_error_estimate_m",
)
RESPONDER_IDS = (101, 103, 104, 105, 106, 107)
ROLLING_WINDOW_SIZE = 25
MIN_RELIABLE_HISTORY_SIZE = 5
ROBUST_SIGMA_FROM_MAD = 1.4826
RETROSPECTIVE_RESIDUAL_LEVELS_M = (2.0, 5.0, 10.0)

# These profiles are an explicit diagnostic sweep, not selected or recommended
# real-time thresholds. No profile is treated as the final rule.
CANDIDATE_PROFILES = (
    {
        "name": "candidate_0p25",
        "jump_threshold_m": 0.25,
        "disagreement_threshold_m": 0.25,
        "history_mad_multiplier": 3.0,
        "history_min_absolute_threshold_m": 0.25,
        "multi_anchor_consistency_threshold_m": 0.25,
    },
    {
        "name": "candidate_0p50",
        "jump_threshold_m": 0.50,
        "disagreement_threshold_m": 0.50,
        "history_mad_multiplier": 4.0,
        "history_min_absolute_threshold_m": 0.50,
        "multi_anchor_consistency_threshold_m": 0.50,
    },
    {
        "name": "candidate_1p00",
        "jump_threshold_m": 1.00,
        "disagreement_threshold_m": 1.00,
        "history_mad_multiplier": 5.0,
        "history_min_absolute_threshold_m": 1.00,
        "multi_anchor_consistency_threshold_m": 1.00,
    },
    {
        "name": "candidate_2p00",
        "jump_threshold_m": 2.00,
        "disagreement_threshold_m": 2.00,
        "history_mad_multiplier": 6.0,
        "history_min_absolute_threshold_m": 2.00,
        "multi_anchor_consistency_threshold_m": 2.00,
    },
    {
        "name": "candidate_5p00",
        "jump_threshold_m": 5.00,
        "disagreement_threshold_m": 5.00,
        "history_mad_multiplier": 8.0,
        "history_min_absolute_threshold_m": 5.00,
        "multi_anchor_consistency_threshold_m": 5.00,
    },
)
STAGES = ("A", "B", "C", "D")


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate multiple explicitly labelled, non-final causal UWB acceptance "
            "threshold profiles using Replay geometry with Reference as a comparison."
        )
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_float(value, field, line_number):
    try:
        result = float(value)
    except ValueError as error:
        raise ValueError(f"line {line_number}: {field} is not numeric") from error
    if not math.isfinite(result):
        raise ValueError(f"line {line_number}: {field} is not finite")
    return result


def read_input(path):
    rows = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        actual_fields = tuple(reader.fieldnames or ())
        missing = [field for field in REQUIRED_FIELDS if field not in actual_fields]
        if missing:
            raise ValueError(
                "input CSV is missing required exact field names: " + ", ".join(missing)
            )
        for line_number, raw in enumerate(reader, start=2):
            responder_id = int(raw["responder_id"])
            if responder_id not in RESPONDER_IDS:
                raise ValueError(f"line {line_number}: unexpected responder_id {responder_id}")
            row = dict(raw)
            row["input_row_index"] = line_number - 2
            row["responder_id"] = responder_id
            for field in (
                "header_stamp_s",
                "host_timestamp_s",
                "measured_range_m",
                "reference_predicted_range_m",
                "reference_residual_m",
                "replay_predicted_range_m",
                "replay_residual_m",
                "snr_db",
                "range_error_estimate_m",
            ):
                row[field] = finite_float(raw[field], field, line_number)
            row["noise"] = int(raw["noise"])
            row["vpeak"] = int(raw["vpeak"])
            rows.append(row)
    if not rows:
        raise ValueError("input CSV contains no measurements")
    return rows, actual_fields


def median_absolute_deviation(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    median = float(np.median(values))
    return float(np.median(np.abs(values - median)))


def rolling_distribution(values):
    if not values:
        return {
            "median": None,
            "mad": None,
            "p90": None,
            "p95": None,
            "p99": None,
        }
    array = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(array)),
        "mad": median_absolute_deviation(array),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
    }


def add_first_differences_and_rolling_statistics(rows):
    by_responder = defaultdict(list)
    for row in rows:
        by_responder[row["responder_id"]].append(row)
    for responder_id in RESPONDER_IDS:
        selected = sorted(
            by_responder[responder_id],
            key=lambda row: (row["header_stamp_s"], row["input_row_index"]),
        )
        if any(
            current["header_stamp_s"] <= previous["header_stamp_s"]
            for previous, current in zip(selected, selected[1:])
        ):
            raise ValueError(
                f"responder {responder_id} contains duplicate or decreasing header_stamp_s"
            )
        measured_history = deque(maxlen=ROLLING_WINDOW_SIZE)
        residual_history = deque(maxlen=ROLLING_WINDOW_SIZE)
        disagreement_history = deque(maxlen=ROLLING_WINDOW_SIZE)
        previous = None
        for row in selected:
            if previous is None:
                row["same_anchor_dt_s"] = None
                row["measured_range_first_difference_m"] = None
                row["predicted_range_first_difference_m"] = None
                row["reference_predicted_range_first_difference_m"] = None
                row["range_change_disagreement_m"] = None
                row["reference_range_change_disagreement_m"] = None
            else:
                row["same_anchor_dt_s"] = row["header_stamp_s"] - previous["header_stamp_s"]
                measured_difference = (
                    row["measured_range_m"] - previous["measured_range_m"]
                )
                replay_predicted_difference = (
                    row["replay_predicted_range_m"]
                    - previous["replay_predicted_range_m"]
                )
                reference_predicted_difference = (
                    row["reference_predicted_range_m"]
                    - previous["reference_predicted_range_m"]
                )
                row["measured_range_first_difference_m"] = measured_difference
                row["predicted_range_first_difference_m"] = replay_predicted_difference
                row["reference_predicted_range_first_difference_m"] = (
                    reference_predicted_difference
                )
                row["range_change_disagreement_m"] = (
                    measured_difference - replay_predicted_difference
                )
                row["reference_range_change_disagreement_m"] = (
                    measured_difference - reference_predicted_difference
                )
            distributions = {
                "measured_range": rolling_distribution(measured_history),
                "replay_residual": rolling_distribution(residual_history),
                "range_change_disagreement": rolling_distribution(disagreement_history),
            }
            row["rolling_history_count"] = len(measured_history)
            for quantity, statistics in distributions.items():
                for statistic, value in statistics.items():
                    row[f"rolling_{quantity}_{statistic}"] = value
            measured_history.append(row["measured_range_m"])
            residual_history.append(row["replay_residual_m"])
            if row["range_change_disagreement_m"] is not None:
                disagreement_history.append(row["range_change_disagreement_m"])
            previous = row


def derive_epoch_width(rows):
    per_anchor_medians = []
    for responder_id in RESPONDER_IDS:
        stamps = sorted(
            row["header_stamp_s"] for row in rows if row["responder_id"] == responder_id
        )
        differences = [later - earlier for earlier, later in zip(stamps, stamps[1:])]
        positive = [value for value in differences if value > 0.0]
        if not positive:
            raise ValueError(f"responder {responder_id} has no positive time interval")
        per_anchor_medians.append(float(np.median(positive)))
    width = float(np.median(per_anchor_medians))
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("could not derive a finite positive common epoch width")
    return width, per_anchor_medians


def assign_epochs(rows, epoch_width_s):
    origin = min(row["header_stamp_s"] for row in rows)
    for row in rows:
        row["epoch_index"] = int(
            math.floor((row["header_stamp_s"] - origin + 1e-12) / epoch_width_s)
        )
        row["epoch_start_stamp_s"] = origin + row["epoch_index"] * epoch_width_s
        row["epoch_end_stamp_s"] = row["epoch_start_stamp_s"] + epoch_width_s
    return origin


def candidate_prefix(candidate):
    return candidate["name"]


def evaluate_candidate_stages(rows, candidate):
    prefix = candidate_prefix(candidate)
    reliable_history = {
        responder_id: deque(maxlen=ROLLING_WINDOW_SIZE) for responder_id in RESPONDER_IDS
    }
    sorted_rows = sorted(rows, key=lambda row: (row["header_stamp_s"], row["input_row_index"]))
    for row in sorted_rows:
        measured_difference = row["measured_range_first_difference_m"]
        disagreement = row["range_change_disagreement_m"]
        bootstrap_difference = measured_difference is None
        accepted_a = bootstrap_difference or abs(measured_difference) <= candidate[
            "jump_threshold_m"
        ]
        accepted_b = accepted_a and (
            disagreement is None
            or abs(disagreement) <= candidate["disagreement_threshold_m"]
        )
        history = reliable_history[row["responder_id"]]
        history_median = float(np.median(history)) if history else None
        history_mad = median_absolute_deviation(history)
        history_threshold = None
        deviation = None
        if history_median is not None:
            deviation = row["replay_residual_m"] - history_median
        if len(history) >= MIN_RELIABLE_HISTORY_SIZE:
            history_threshold = max(
                candidate["history_min_absolute_threshold_m"],
                candidate["history_mad_multiplier"]
                * ROBUST_SIGMA_FROM_MAD
                * history_mad,
            )
            history_accepted = abs(deviation) <= history_threshold
        else:
            history_accepted = True
        accepted_c = accepted_b and history_accepted
        row[f"{prefix}_accepted_A"] = accepted_a
        row[f"{prefix}_accepted_B"] = accepted_b
        row[f"{prefix}_accepted_C"] = accepted_c
        row[f"{prefix}_reliable_history_count"] = len(history)
        row[f"{prefix}_reliable_history_residual_median_m"] = history_median
        row[f"{prefix}_reliable_history_residual_mad_m"] = history_mad
        row[f"{prefix}_reliable_history_threshold_m"] = history_threshold
        row[f"{prefix}_residual_deviation_from_reliable_history_m"] = deviation
        if accepted_c:
            history.append(row["replay_residual_m"])

    by_epoch = defaultdict(list)
    for row in rows:
        by_epoch[row["epoch_index"]].append(row)
    for epoch_rows in by_epoch.values():
        latest_by_responder = {}
        for row in sorted(
            epoch_rows, key=lambda item: (item["header_stamp_s"], item["input_row_index"])
        ):
            if row[f"{prefix}_accepted_C"]:
                latest_by_responder[row["responder_id"]] = row
        candidates = list(latest_by_responder.values())
        innovations = []
        for row in candidates:
            deviation = row[f"{prefix}_residual_deviation_from_reliable_history_m"]
            innovations.append(0.0 if deviation is None else deviation)
        consensus_available = len(candidates) >= 3
        consensus_median = float(np.median(innovations)) if consensus_available else None
        for row in epoch_rows:
            selected_latest = latest_by_responder.get(row["responder_id"]) is row
            deviation = row[f"{prefix}_residual_deviation_from_reliable_history_m"]
            innovation = 0.0 if deviation is None else deviation
            accepted_d = (
                consensus_available
                and selected_latest
                and abs(innovation - consensus_median)
                <= candidate["multi_anchor_consistency_threshold_m"]
            )
            row[f"{prefix}_multi_anchor_consensus_available"] = consensus_available
            row[f"{prefix}_multi_anchor_innovation_median_m"] = consensus_median
            row[f"{prefix}_accepted_D"] = accepted_d


def residual_statistics(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {
            "sample_count": 0,
            "mean_residual_m": None,
            "median_residual_m": None,
            "rmse_residual_m": None,
            "median_abs_residual_m": None,
            "p90_abs_residual_m": None,
            "p95_abs_residual_m": None,
            "p99_abs_residual_m": None,
            "max_abs_residual_m": None,
        }
    absolute = np.abs(values)
    return {
        "sample_count": int(values.size),
        "mean_residual_m": float(np.mean(values)),
        "median_residual_m": float(np.median(values)),
        "rmse_residual_m": float(np.sqrt(np.mean(values * values))),
        "median_abs_residual_m": float(np.median(absolute)),
        "p90_abs_residual_m": float(np.percentile(absolute, 90)),
        "p95_abs_residual_m": float(np.percentile(absolute, 95)),
        "p99_abs_residual_m": float(np.percentile(absolute, 99)),
        "max_abs_residual_m": float(np.max(absolute)),
    }


def distribution_statistics(values, prefix):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {f"{prefix}_count": 0}
    return {
        f"{prefix}_count": int(values.size),
        f"{prefix}_minimum": float(np.min(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_mad": median_absolute_deviation(values),
        f"{prefix}_p90": float(np.percentile(values, 90)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
        f"{prefix}_p99": float(np.percentile(values, 99)),
        f"{prefix}_maximum": float(np.max(values)),
    }


def retrospective_persistent_tail_counts(rows, acceptance_field):
    counts = {}
    by_responder = defaultdict(list)
    for row in rows:
        by_responder[row["responder_id"]].append(row)
    for level in RETROSPECTIVE_RESIDUAL_LEVELS_M:
        persistent_total = 0
        accepted_by_a = 0
        for responder_rows in by_responder.values():
            ordered = sorted(responder_rows, key=lambda row: row["header_stamp_s"])
            previous_tail = False
            for row in ordered:
                current_tail = abs(row["replay_residual_m"]) > level
                if current_tail and previous_tail:
                    persistent_total += 1
                    if row[acceptance_field]:
                        accepted_by_a += 1
                previous_tail = current_tail
        key = str(level).replace(".", "p")
        counts[f"persistent_abs_residual_gt_{key}m_total"] = persistent_total
        counts[f"persistent_abs_residual_gt_{key}m_accepted_by_A"] = accepted_by_a
        counts[f"persistent_abs_residual_gt_{key}m_A_miss_fraction"] = (
            accepted_by_a / persistent_total if persistent_total else None
        )
    return counts


def build_rule_comparison(rows):
    comparison_rows = []
    per_anchor_rows = []
    for candidate in CANDIDATE_PROFILES:
        prefix = candidate_prefix(candidate)
        persistent = retrospective_persistent_tail_counts(rows, f"{prefix}_accepted_A")
        for stage in STAGES:
            acceptance_field = f"{prefix}_accepted_{stage}"
            accepted = [row for row in rows if row[acceptance_field]]
            entry = {
                "candidate": prefix,
                "stage": stage,
                **{key: candidate[key] for key in candidate if key != "name"},
                "input_count": len(rows),
                "accepted_count": len(accepted),
                "rejected_count": len(rows) - len(accepted),
                "accepted_fraction": len(accepted) / len(rows),
            }
            entry.update(
                {
                    f"replay_{key}": value
                    for key, value in residual_statistics(
                        [row["replay_residual_m"] for row in accepted]
                    ).items()
                }
            )
            entry.update(
                {
                    f"reference_{key}": value
                    for key, value in residual_statistics(
                        [row["reference_residual_m"] for row in accepted]
                    ).items()
                }
            )
            if stage == "A":
                entry.update(persistent)
            comparison_rows.append(entry)
            for responder_id in RESPONDER_IDS:
                responder_rows = [row for row in rows if row["responder_id"] == responder_id]
                responder_accepted = [
                    row for row in responder_rows if row[acceptance_field]
                ]
                anchor_entry = {
                    "candidate": prefix,
                    "stage": stage,
                    "responder_id": responder_id,
                    "input_count": len(responder_rows),
                    "accepted_count": len(responder_accepted),
                    "rejected_count": len(responder_rows) - len(responder_accepted),
                    "accepted_fraction": len(responder_accepted) / len(responder_rows),
                }
                anchor_entry.update(
                    {
                        f"replay_{key}": value
                        for key, value in residual_statistics(
                            [row["replay_residual_m"] for row in responder_accepted]
                        ).items()
                    }
                )
                anchor_entry.update(
                    {
                        f"reference_{key}": value
                        for key, value in residual_statistics(
                            [row["reference_residual_m"] for row in responder_accepted]
                        ).items()
                    }
                )
                per_anchor_rows.append(anchor_entry)
    return comparison_rows, per_anchor_rows


def build_distribution_rows(rows):
    output = []
    scopes = [("overall", None)] + [
        ("anchor", responder_id) for responder_id in RESPONDER_IDS
    ]
    for scope, responder_id in scopes:
        selected = rows if responder_id is None else [
            row for row in rows if row["responder_id"] == responder_id
        ]
        entry = {
            "scope": scope,
            "responder_id": "all" if responder_id is None else responder_id,
            "sample_count": len(selected),
        }
        quantities = {
            "measured_range_m": [row["measured_range_m"] for row in selected],
            "replay_residual_m": [row["replay_residual_m"] for row in selected],
            "reference_residual_m": [row["reference_residual_m"] for row in selected],
            "measured_range_first_difference_m": [
                row["measured_range_first_difference_m"]
                for row in selected
                if row["measured_range_first_difference_m"] is not None
            ],
            "replay_predicted_range_first_difference_m": [
                row["predicted_range_first_difference_m"]
                for row in selected
                if row["predicted_range_first_difference_m"] is not None
            ],
            "range_change_disagreement_m": [
                row["range_change_disagreement_m"]
                for row in selected
                if row["range_change_disagreement_m"] is not None
            ],
        }
        for name, values in quantities.items():
            entry.update(distribution_statistics(values, name))
        output.append(entry)
    return output


def build_per_time(rows, epoch_origin_s, epoch_width_s):
    by_epoch = defaultdict(list)
    for row in rows:
        by_epoch[row["epoch_index"]].append(row)
    output = []
    for epoch_index in sorted(by_epoch):
        epoch_rows = by_epoch[epoch_index]
        for candidate in CANDIDATE_PROFILES:
            prefix = candidate_prefix(candidate)
            entry = {
                "epoch_index": epoch_index,
                "epoch_start_stamp_s": epoch_origin_s + epoch_index * epoch_width_s,
                "epoch_end_stamp_s": epoch_origin_s + (epoch_index + 1) * epoch_width_s,
                "candidate": prefix,
                "measurement_count": len(epoch_rows),
                "distinct_anchor_count": len(
                    {row["responder_id"] for row in epoch_rows}
                ),
            }
            for stage in STAGES:
                accepted_ids = {
                    row["responder_id"]
                    for row in epoch_rows
                    if row[f"{prefix}_accepted_{stage}"]
                }
                count = len(accepted_ids)
                entry[f"accepted_anchor_count_{stage}"] = count
                entry[f"allow_uwb_correction_{stage}"] = count >= 3
            output.append(entry)
    return output


def epoch_summary(per_time_rows):
    summary = {}
    for candidate in CANDIDATE_PROFILES:
        name = candidate_prefix(candidate)
        selected = [row for row in per_time_rows if row["candidate"] == name]
        stage_summary = {}
        for stage in STAGES:
            allow_count = sum(row[f"allow_uwb_correction_{stage}"] for row in selected)
            stage_summary[stage] = {
                "epoch_count": len(selected),
                "accepted_anchor_count_at_least_3": allow_count,
                "fallback_to_vins_count": len(selected) - allow_count,
                "allow_fraction": allow_count / len(selected) if selected else None,
                "accepted_anchor_count_distribution": dict(
                    sorted(
                        Counter(
                            row[f"accepted_anchor_count_{stage}"] for row in selected
                        ).items()
                    )
                ),
            }
        summary[name] = stage_summary
    return summary


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path.name}")
    fieldnames = []
    seen = set()
    for row in rows:
        for field in row:
            if field not in seen:
                seen.add(field)
                fieldnames.append(field)
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def measurement_output_rows(rows, actual_fields):
    base_fields = [field for field in actual_fields if field in REQUIRED_FIELDS]
    output = []
    for row in sorted(rows, key=lambda item: (item["header_stamp_s"], item["input_row_index"])):
        entry = {field: row[field] for field in base_fields}
        for field, value in row.items():
            if field not in entry and (
                field.startswith("rolling_")
                or field.startswith("candidate_")
                or field
                in (
                    "input_row_index",
                    "same_anchor_dt_s",
                    "measured_range_first_difference_m",
                    "predicted_range_first_difference_m",
                    "reference_predicted_range_first_difference_m",
                    "range_change_disagreement_m",
                    "reference_range_change_disagreement_m",
                    "epoch_index",
                    "epoch_start_stamp_s",
                    "epoch_end_stamp_s",
                )
            ):
                entry[field] = value
        output.append(entry)
    return output


def plot_disagreement(rows, output_path):
    figure, axis = plt.subplots(figsize=(14, 7))
    colors = plt.get_cmap("tab10")
    start = min(row["header_stamp_s"] for row in rows)
    for index, responder_id in enumerate(RESPONDER_IDS):
        selected = [
            row
            for row in rows
            if row["responder_id"] == responder_id
            and row["range_change_disagreement_m"] is not None
        ]
        axis.scatter(
            [row["header_stamp_s"] - start for row in selected],
            [row["range_change_disagreement_m"] for row in selected],
            s=5,
            alpha=0.5,
            color=colors(index),
            label=str(responder_id),
        )
    axis.set_title("Measured versus Replay-predicted range change disagreement")
    axis.set_xlabel("Time from input start (s)")
    axis.set_ylabel("Measured change - predicted change (m)")
    axis.grid(True, alpha=0.3)
    axis.legend(ncol=6)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_accepted_anchor_count(per_time_rows, output_path):
    figure, axis = plt.subplots(figsize=(14, 7))
    colors = plt.get_cmap("viridis")
    origin = min(row["epoch_start_stamp_s"] for row in per_time_rows)
    for index, candidate in enumerate(CANDIDATE_PROFILES):
        selected = [
            row
            for row in per_time_rows
            if row["candidate"] == candidate_prefix(candidate)
        ]
        axis.step(
            [row["epoch_start_stamp_s"] - origin for row in selected],
            [row["accepted_anchor_count_D"] for row in selected],
            where="post",
            linewidth=0.8,
            alpha=0.85,
            color=colors(index / max(1, len(CANDIDATE_PROFILES) - 1)),
            label=candidate_prefix(candidate),
        )
    axis.axhline(3, color="black", linestyle="--", linewidth=1.5, label="minimum 3 anchors")
    axis.set_title("Stage D accepted anchor count by causal common epoch")
    axis.set_xlabel("Time from input start (s)")
    axis.set_ylabel("Distinct accepted anchors")
    axis.set_ylim(-0.2, 6.5)
    axis.grid(True, alpha=0.3)
    axis.legend(ncol=3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_residual_before_after(rows, output_path):
    figure, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
    for axis, trajectory in zip(axes, ("reference", "replay")):
        data = [[row[f"{trajectory}_residual_m"] for row in rows]]
        labels = ["before"]
        for candidate in CANDIDATE_PROFILES:
            prefix = candidate_prefix(candidate)
            data.append(
                [
                    row[f"{trajectory}_residual_m"]
                    for row in rows
                    if row[f"{prefix}_accepted_D"]
                ]
            )
            labels.append(prefix.replace("candidate_", ""))
        axis.boxplot(data, labels=labels, showfliers=True)
        axis.set_title(trajectory.capitalize())
        axis.set_xlabel("Before / diagnostic candidate after Stage D")
        axis.grid(True, axis="y", alpha=0.3)
        axis.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Residual (m), full range retained")
    figure.suptitle("Residual distributions before and after candidate rules")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_rejected_measurements(rows, output_path):
    figure, axis = plt.subplots(figsize=(14, 8))
    start = min(row["header_stamp_s"] for row in rows)
    colors = plt.get_cmap("viridis")
    for index, candidate in enumerate(CANDIDATE_PROFILES):
        prefix = candidate_prefix(candidate)
        rejected = [row for row in rows if not row[f"{prefix}_accepted_D"]]
        axis.scatter(
            [row["header_stamp_s"] - start for row in rejected],
            [index + (row["responder_id"] - 104) * 0.015 for row in rejected],
            s=4,
            alpha=0.4,
            color=colors(index / max(1, len(CANDIDATE_PROFILES) - 1)),
            label=prefix,
        )
    axis.set_yticks(range(len(CANDIDATE_PROFILES)))
    axis.set_yticklabels([candidate_prefix(value) for value in CANDIDATE_PROFILES])
    axis.set_xlabel("Time from input start (s)")
    axis.set_ylabel("Candidate profile")
    axis.set_title("Stage D rejected measurements versus time (no causal attribution)")
    axis.grid(True, alpha=0.3)
    axis.legend(ncol=3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    args = build_parser().parse_args()
    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    if not input_path.is_file():
        raise ValueError(f"input CSV does not exist: {input_path}")
    if output_dir.exists():
        raise ValueError(f"output directory already exists; refusing to overwrite: {output_dir}")

    rows, actual_fields = read_input(input_path)
    add_first_differences_and_rolling_statistics(rows)
    epoch_width_s, per_anchor_median_intervals_s = derive_epoch_width(rows)
    epoch_origin_s = assign_epochs(rows, epoch_width_s)
    for candidate in CANDIDATE_PROFILES:
        evaluate_candidate_stages(rows, candidate)

    distribution_rows = build_distribution_rows(rows)
    rule_comparison_rows, per_anchor_rows = build_rule_comparison(rows)
    per_time_rows = build_per_time(rows, epoch_origin_s, epoch_width_s)
    epochs = epoch_summary(per_time_rows)
    measurement_rows = measurement_output_rows(rows, actual_fields)
    input_hash = sha256_file(input_path)

    if output_dir.exists():
        raise ValueError(f"output directory appeared during analysis: {output_dir}")
    output_dir.mkdir(parents=True)
    write_csv(output_dir / "uwb_acceptance_measurements.csv", measurement_rows)
    write_csv(
        output_dir / "uwb_acceptance_per_anchor.csv",
        distribution_rows + per_anchor_rows,
    )
    write_csv(output_dir / "uwb_acceptance_per_time.csv", per_time_rows)
    write_csv(output_dir / "uwb_acceptance_rule_comparison.csv", rule_comparison_rows)

    overall_before = {
        "replay": residual_statistics([row["replay_residual_m"] for row in rows]),
        "reference": residual_statistics([row["reference_residual_m"] for row in rows]),
    }
    summary = {
        "input": {
            "path": str(input_path),
            "sha256": input_hash,
            "actual_csv_header": list(actual_fields),
            "sample_count": len(rows),
        },
        "analysis_semantics": {
            "primary_trajectory": "Replay",
            "comparison_trajectory": "Reference",
            "first_difference_scope": "previous measurement from the same responder_id",
            "causal_history": (
                "Only prior same-anchor values are used. Current or future measurements never "
                "replace an accepted or rejected measurement."
            ),
            "rejection_semantics": (
                "Rejected means excluded from that candidate UWB correction attempt only. "
                "No replacement or interpolation is performed."
            ),
            "no_final_threshold_selected": True,
            "no_residual_based_reverse_deletion": True,
            "no_LOS_or_NLOS_classification": True,
        },
        "rolling_diagnostics": {
            "window_size_per_anchor": ROLLING_WINDOW_SIZE,
            "approximate_window_duration_at_median_cadence_s": (
                ROLLING_WINDOW_SIZE * epoch_width_s
            ),
            "statistics": ["median", "MAD", "P90", "P95", "P99"],
            "statistics_use_prior_samples_only": True,
            "minimum_reliable_history_size": MIN_RELIABLE_HISTORY_SIZE,
            "MAD_to_robust_sigma_multiplier": ROBUST_SIGMA_FROM_MAD,
        },
        "common_time_grouping": {
            "method": "fixed causal bins derived from the median per-anchor measurement cadence",
            "epoch_origin_stamp_s": epoch_origin_s,
            "epoch_width_s": epoch_width_s,
            "per_anchor_median_intervals_s": {
                str(responder_id): value
                for responder_id, value in zip(
                    RESPONDER_IDS, per_anchor_median_intervals_s
                )
            },
            "exact_input_timestamps_are_all_unique": len(
                {row["header_stamp_s"] for row in rows}
            )
            == len(rows),
            "correction_attempt_rule": "accepted_anchor_count >= 3",
            "fallback_rule": "accepted_anchor_count < 3 uses VINS only",
        },
        "candidate_profiles": list(CANDIDATE_PROFILES),
        "stage_definitions": {
            "A": "absolute same-anchor measured-range first difference",
            "B": "A plus Replay-predicted range-change disagreement",
            "C": "B plus deviation from causal same-anchor reliable residual median/MAD",
            "D": "C plus same-epoch multi-anchor innovation consistency",
        },
        "before_rules": overall_before,
        "rule_comparison": rule_comparison_rows,
        "accepted_anchor_count_by_epoch": epochs,
        "retrospective_long_tail_diagnostic": {
            "levels_m": list(RETROSPECTIVE_RESIDUAL_LEVELS_M),
            "definition": (
                "A persistent sample has abs(Replay residual) above the diagnostic level and "
                "the immediately previous same-anchor sample also above that level. These "
                "labels are only used after acceptance decisions to quantify Stage A misses."
            ),
            "warning": (
                "These residual levels do not participate in acceptance and are not proposed "
                "real-time thresholds or LOS/NLOS labels."
            ),
        },
    }
    with (output_dir / "uwb_acceptance_summary.yaml").open("x") as stream:
        yaml.safe_dump(summary, stream, sort_keys=False, allow_unicode=True)

    plot_disagreement(rows, output_dir / "range_change_disagreement_vs_time.png")
    plot_accepted_anchor_count(
        per_time_rows, output_dir / "accepted_anchor_count_vs_time.png"
    )
    plot_residual_before_after(rows, output_dir / "residual_before_after_rules.png")
    plot_rejected_measurements(
        rows, output_dir / "rejected_measurements_vs_time.png"
    )

    print(f"Input: {input_path}")
    print(f"Input SHA-256: {input_hash}")
    print(f"Actual CSV header: {actual_fields}")
    print(f"Measurements: {len(rows)}")
    print(f"Derived common epoch width: {epoch_width_s:.12f} s")
    print(f"Output directory: {output_dir}")
    print("No candidate profile was selected as a final threshold.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
