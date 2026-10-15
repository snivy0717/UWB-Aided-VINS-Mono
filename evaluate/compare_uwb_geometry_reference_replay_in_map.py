#!/usr/bin/env python3
"""Compare UWB geometry from two VINS trajectories in a common map frame."""

import argparse
import bisect
import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rosbag
import yaml


TRAJECTORY_FIELDS = (
    "timestamp_ns",
    "Px",
    "Py",
    "Pz",
    "Qw",
    "Qx",
    "Qy",
    "Qz",
    "Vx",
    "Vy",
    "Vz",
)
EXPECTED_MESSAGE_TYPE = "vins_estimator/UWBRange"
EXPECTED_TRANSFORM_DIRECTION = "map_from_vins"
EXPECTED_TRANSFORM_EQUATION = (
    "map_xy = scale_map_per_vins * R_map_vins * vins_xy + t_map_vins"
)
EXPECTED_RESPONDERS = (101, 103, 104, 105, 106, 107)
MAX_BRACKET_AGE_S = 0.24
SENSITIVITY_HEIGHTS_M = (0.2, 0.3, 0.4)
TIME_BIN_WIDTH_S = 60.0


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Compare the same UWB measurements against Reference and Replay "
            "VINS trajectories after their independently fitted map Sim(2)s."
        )
    )
    parser.add_argument("--bag", required=True, type=Path)
    parser.add_argument("--reference-trajectory", required=True, type=Path)
    parser.add_argument("--reference-sim2", required=True, type=Path)
    parser.add_argument("--replay-trajectory", required=True, type=Path)
    parser.add_argument("--replay-sim2", required=True, type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--start-stamp-ns", required=True, type=int)
    parser.add_argument("--end-stamp-ns", required=True, type=int)
    parser.add_argument("--tag-height-m", required=True, type=float)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--topic", default="/uwb/range")
    return parser


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path, label):
    if not path.is_file():
        raise ValueError(f"{label} does not exist or is not a file: {path}")


def finite_float(value, label):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return result


def normalize_quaternion_wxyz(quaternion, label):
    quaternion = np.asarray(quaternion, dtype=float)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError(f"{label} must contain four finite values")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError(f"{label} has zero norm")
    return quaternion / norm


def quaternion_to_rotation_matrix_wxyz(quaternion):
    w, x, y, z = normalize_quaternion_wxyz(quaternion, "quaternion")
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def slerp_wxyz(first, second, fraction):
    first = normalize_quaternion_wxyz(first, "SLERP first quaternion")
    second = normalize_quaternion_wxyz(second, "SLERP second quaternion")
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return normalize_quaternion_wxyz(
            first + fraction * (second - first), "SLERP linear-limit result"
        )
    theta = math.acos(dot)
    sine = math.sin(theta)
    return (
        math.sin((1.0 - fraction) * theta) / sine * first
        + math.sin(fraction * theta) / sine * second
    )


def load_trajectory(path, label):
    timestamps_ns = []
    positions = []
    quaternions = []
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        for line_number, row in enumerate(reader, start=1):
            if len(row) == 12 and row[-1] == "":
                row = row[:-1]
            if len(row) != len(TRAJECTORY_FIELDS):
                raise ValueError(
                    f"{label} line {line_number} has {len(row)} columns; expected 11 "
                    "or 12 with the final field empty"
                )
            try:
                timestamp_ns = int(row[0])
                numeric = np.asarray([float(value) for value in row[1:]], dtype=float)
            except ValueError as error:
                raise ValueError(f"{label} line {line_number} cannot be parsed: {error}") from error
            if not np.all(np.isfinite(numeric)):
                raise ValueError(f"{label} line {line_number} contains non-finite values")
            quaternion = normalize_quaternion_wxyz(
                numeric[3:7], f"{label} line {line_number} quaternion"
            )
            timestamps_ns.append(timestamp_ns)
            positions.append(numeric[:3])
            quaternions.append(quaternion)
    if len(timestamps_ns) < 2:
        raise ValueError(f"{label} must contain at least two trajectory samples")
    timestamps_ns = np.asarray(timestamps_ns, dtype=np.int64)
    if np.any(np.diff(timestamps_ns) <= 0):
        raise ValueError(f"{label} timestamps must be strictly increasing")
    return {
        "timestamps_ns": timestamps_ns,
        "timestamps_s": timestamps_ns.astype(np.float64) * 1e-9,
        "positions": np.asarray(positions, dtype=float),
        "quaternions": np.asarray(quaternions, dtype=float),
    }


def normalized_equation(value):
    return "".join(str(value).split())


def load_sim2(path, label):
    with path.open() as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"{label} Sim(2) YAML must contain a mapping")
    if data.get("transform_direction") != EXPECTED_TRANSFORM_DIRECTION:
        raise ValueError(
            f"{label} transform_direction must be {EXPECTED_TRANSFORM_DIRECTION!r}"
        )
    if normalized_equation(data.get("transform_equation", "")) != normalized_equation(
        EXPECTED_TRANSFORM_EQUATION
    ):
        raise ValueError(f"{label} transform_equation has the wrong direction")
    scale = finite_float(data.get("scale_map_per_vins"), f"{label} scale_map_per_vins")
    if scale <= 0.0:
        raise ValueError(f"{label} scale_map_per_vins must be positive")
    rotation = np.asarray(data.get("R_map_vins"), dtype=float)
    translation = np.asarray(data.get("t_map_vins"), dtype=float)
    if rotation.shape != (2, 2) or translation.shape != (2,):
        raise ValueError(f"{label} R_map_vins/t_map_vins have invalid dimensions")
    if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
        raise ValueError(f"{label} Sim(2) contains non-finite values")
    determinant = float(np.linalg.det(rotation))
    if determinant <= 0.0 or not np.allclose(rotation.T @ rotation, np.eye(2), atol=1e-8):
        raise ValueError(f"{label} R_map_vins is not a proper 2-D rotation")
    rotation_3d = np.eye(3)
    rotation_3d[:2, :2] = rotation
    return {
        "scale": scale,
        "rotation": rotation,
        "translation": translation,
        "rotation_3d": rotation_3d,
        "determinant": determinant,
        "source": data,
    }


def load_anchors(path):
    with path.open() as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("anchors YAML must contain a mapping")
    if data.get("anchor_frame") != "map":
        raise ValueError("anchors anchor_frame must be 'map'")
    ground_z = finite_float(data.get("ground_z_m"), "ground_z_m")
    lever = np.asarray(data.get("P_UWB_IMU"), dtype=float)
    if lever.shape != (3,) or not np.all(np.isfinite(lever)):
        raise ValueError("P_UWB_IMU must contain three finite values")
    if not np.array_equal(lever, np.array([-0.3, 0.0, 0.0])):
        raise ValueError("P_UWB_IMU must be exactly [-0.3, 0.0, 0.0]")
    raw_anchors = data.get("anchors")
    if not isinstance(raw_anchors, dict):
        raise ValueError("anchors must be a mapping")
    anchors = {}
    for responder_id in EXPECTED_RESPONDERS:
        raw_value = raw_anchors.get(responder_id, raw_anchors.get(str(responder_id)))
        value = np.asarray(raw_value, dtype=float)
        if value.shape != (3,) or not np.all(np.isfinite(value)):
            raise ValueError(f"anchor {responder_id} must contain three finite values")
        anchors[responder_id] = value
    extra_ids = {int(key) for key in raw_anchors} - set(EXPECTED_RESPONDERS)
    if extra_ids:
        raise ValueError(f"anchors YAML contains unexpected responder IDs: {sorted(extra_ids)}")
    return ground_z, lever, anchors


def associate_trajectory(trajectory, target_s):
    timestamps = trajectory["timestamps_s"]
    right = int(np.searchsorted(timestamps, target_s, side="left"))
    if right < len(timestamps) and timestamps[right] == target_s:
        return {
            "position": trajectory["positions"][right].copy(),
            "quaternion": trajectory["quaternions"][right].copy(),
            "before_age_s": 0.0,
            "after_age_s": 0.0,
        }, None
    if right == 0 or right == len(timestamps):
        return None, "no_bracket"
    left = right - 1
    before_age = target_s - float(timestamps[left])
    after_age = float(timestamps[right]) - target_s
    if before_age < 0.0 or after_age < 0.0:
        return None, "no_bracket"
    if before_age > MAX_BRACKET_AGE_S or after_age > MAX_BRACKET_AGE_S:
        return None, "age"
    interval = float(timestamps[right] - timestamps[left])
    if interval <= 0.0:
        return None, "no_bracket"
    fraction = before_age / interval
    position = (
        (1.0 - fraction) * trajectory["positions"][left]
        + fraction * trajectory["positions"][right]
    )
    quaternion = slerp_wxyz(
        trajectory["quaternions"][left], trajectory["quaternions"][right], fraction
    )
    return {
        "position": position,
        "quaternion": quaternion,
        "before_age_s": before_age,
        "after_age_s": after_age,
    }, None


def tag_in_map(association, sim2, lever_body):
    body_xy = association["position"][:2]
    body_xy_map = sim2["scale"] * (sim2["rotation"] @ body_xy) + sim2["translation"]
    rotation_vins_body = quaternion_to_rotation_matrix_wxyz(association["quaternion"])
    lever_map = sim2["rotation_3d"] @ rotation_vins_body @ lever_body
    return body_xy_map + lever_map[:2]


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


def magnitude_statistics(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {
            "sample_count": 0,
            "mean_m": None,
            "median_m": None,
            "rmse_m": None,
            "p90_m": None,
            "p95_m": None,
            "p99_m": None,
            "maximum_m": None,
        }
    return {
        "sample_count": int(values.size),
        "mean_m": float(np.mean(values)),
        "median_m": float(np.median(values)),
        "rmse_m": float(np.sqrt(np.mean(values * values))),
        "p90_m": float(np.percentile(values, 90)),
        "p95_m": float(np.percentile(values, 95)),
        "p99_m": float(np.percentile(values, 99)),
        "maximum_m": float(np.max(values)),
    }


def scalar_statistics(values, suffix=""):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {f"count{suffix}": 0}
    return {
        f"count{suffix}": int(values.size),
        f"mean{suffix}": float(np.mean(values)),
        f"median{suffix}": float(np.median(values)),
        f"minimum{suffix}": float(np.min(values)),
        f"maximum{suffix}": float(np.max(values)),
        f"p95{suffix}": float(np.percentile(values, 95)),
    }


def predict_range(tag_xy, tag_height_m, anchor):
    delta = np.array(
        [tag_xy[0] - anchor[0], tag_xy[1] - anchor[1], tag_height_m - anchor[2]],
        dtype=float,
    )
    return float(np.linalg.norm(delta))


def inspect_bag_type(bag_path, topic):
    with rosbag.Bag(str(bag_path), "r") as bag:
        info = bag.get_type_and_topic_info()
        if topic not in info.topics:
            raise ValueError(f"topic {topic!r} is not present in bag")
        message_type = info.topics[topic].msg_type
        if message_type != EXPECTED_MESSAGE_TYPE:
            raise ValueError(
                f"topic {topic!r} has type {message_type!r}; expected {EXPECTED_MESSAGE_TYPE!r}"
            )
        return message_type, int(info.topics[topic].message_count)


def read_measurements(
    bag_path,
    topic,
    start_stamp_ns,
    end_stamp_ns,
    reference_trajectory,
    replay_trajectory,
    reference_sim2,
    replay_sim2,
    lever_body,
    anchors,
    tag_height_m,
):
    counters = Counter()
    association_reasons = {
        "reference": Counter(),
        "replay": Counter(),
    }
    rows = []
    start_s = start_stamp_ns * 1e-9
    end_s = end_stamp_ns * 1e-9
    with rosbag.Bag(str(bag_path), "r") as bag:
        for _, message, _ in bag.read_messages(topics=[topic]):
            counters["message_total"] += 1
            header_s = float(message.header.stamp.to_sec())
            if not math.isfinite(header_s):
                counters["nonfinite_header_time"] += 1
                continue
            host_s = float(message.host_timestamp_s)
            if not math.isfinite(host_s):
                counters["nonfinite_host_time"] += 1
            if header_s < start_s or header_s > end_s:
                continue
            counters["in_time_window"] += 1
            responder_id = int(message.responder_id)
            measured_range = float(message.precision_range_m)
            valid_status_and_range = (
                int(message.range_status) == 0
                and math.isfinite(measured_range)
                and measured_range > 0.0
            )
            if valid_status_and_range:
                counters["valid_status_and_range"] += 1
            else:
                counters["invalid_status_or_range"] += 1
            if responder_id not in anchors:
                counters["unknown_responder"] += 1
                continue
            if not valid_status_and_range:
                continue
            counters["valid_known_responder"] += 1
            reference_association, reference_reason = associate_trajectory(
                reference_trajectory, header_s
            )
            replay_association, replay_reason = associate_trajectory(replay_trajectory, header_s)
            if reference_association is None:
                counters["unable_to_associate_reference"] += 1
                association_reasons["reference"][reference_reason] += 1
            if replay_association is None:
                counters["unable_to_associate_replay"] += 1
                association_reasons["replay"][replay_reason] += 1
            if reference_association is None or replay_association is None:
                counters["unable_to_associate_either"] += 1
                continue
            counters["successfully_associated_both"] += 1
            reference_tag = tag_in_map(reference_association, reference_sim2, lever_body)
            replay_tag = tag_in_map(replay_association, replay_sim2, lever_body)
            anchor = anchors[responder_id]
            reference_predicted = predict_range(reference_tag, tag_height_m, anchor)
            replay_predicted = predict_range(replay_tag, tag_height_m, anchor)
            reference_residual = reference_predicted - measured_range
            replay_residual = replay_predicted - measured_range
            tag_difference_xy = reference_tag - replay_tag
            rows.append(
                {
                    "header_stamp_s": header_s,
                    "host_timestamp_s": host_s,
                    "header_minus_host_s": header_s - host_s if math.isfinite(host_s) else math.nan,
                    "responder_id": responder_id,
                    "measured_range_m": measured_range,
                    "reference_body_vins_x": float(reference_association["position"][0]),
                    "reference_body_vins_y": float(reference_association["position"][1]),
                    "reference_tag_map_x": float(reference_tag[0]),
                    "reference_tag_map_y": float(reference_tag[1]),
                    "reference_predicted_range_m": reference_predicted,
                    "reference_residual_m": reference_residual,
                    "reference_abs_residual_m": abs(reference_residual),
                    "replay_body_vins_x": float(replay_association["position"][0]),
                    "replay_body_vins_y": float(replay_association["position"][1]),
                    "replay_tag_map_x": float(replay_tag[0]),
                    "replay_tag_map_y": float(replay_tag[1]),
                    "replay_predicted_range_m": replay_predicted,
                    "replay_residual_m": replay_residual,
                    "replay_abs_residual_m": abs(replay_residual),
                    "reference_minus_replay_tag_map_x_m": float(tag_difference_xy[0]),
                    "reference_minus_replay_tag_map_y_m": float(tag_difference_xy[1]),
                    "reference_replay_tag_map_difference_m": float(
                        np.linalg.norm(tag_difference_xy)
                    ),
                    "reference_minus_replay_predicted_range_m": (
                        reference_predicted - replay_predicted
                    ),
                    "reference_minus_replay_residual_m": reference_residual - replay_residual,
                    "snr_db": float(message.snr_db),
                    "noise": int(message.noise),
                    "vpeak": int(message.vpeak),
                    "range_error_estimate_m": float(
                        message.precision_range_error_estimate_m
                    ),
                    "reference_interpolation_before_age_s": reference_association[
                        "before_age_s"
                    ],
                    "reference_interpolation_after_age_s": reference_association[
                        "after_age_s"
                    ],
                    "replay_interpolation_before_age_s": replay_association["before_age_s"],
                    "replay_interpolation_after_age_s": replay_association["after_age_s"],
                    "anchor_map_x": float(anchor[0]),
                    "anchor_map_y": float(anchor[1]),
                    "anchor_map_z": float(anchor[2]),
                }
            )
    return rows, dict(counters), {
        label: dict(reason_counts) for label, reason_counts in association_reasons.items()
    }


def statistics_for_height(rows, trajectory_label, height_m, anchors):
    result = []
    scopes = [("overall", None)] + [("anchor", responder_id) for responder_id in EXPECTED_RESPONDERS]
    for scope, responder_id in scopes:
        selected = rows if responder_id is None else [
            row for row in rows if row["responder_id"] == responder_id
        ]
        residuals = []
        for row in selected:
            anchor = anchors[row["responder_id"]]
            tag_xy = np.array(
                [row[f"{trajectory_label}_tag_map_x"], row[f"{trajectory_label}_tag_map_y"]]
            )
            predicted = predict_range(tag_xy, height_m, anchor)
            residuals.append(predicted - row["measured_range_m"])
        entry = {
            "tag_height_m": height_m,
            "scope": scope,
            "responder_id": "all" if responder_id is None else responder_id,
        }
        entry.update(residual_statistics(residuals))
        result.append(entry)
    return result


def build_time_window_statistics(rows, start_stamp_ns, end_stamp_ns):
    start_s = start_stamp_ns * 1e-9
    end_s = end_stamp_ns * 1e-9
    windows = []
    window_start = start_s
    while window_start <= end_s:
        window_end = min(window_start + TIME_BIN_WIDTH_S, end_s)
        is_last = window_end == end_s
        selected = [
            row
            for row in rows
            if row["header_stamp_s"] >= window_start
            and (row["header_stamp_s"] <= window_end if is_last else row["header_stamp_s"] < window_end)
        ]
        reference_stats = residual_statistics(
            [row["reference_residual_m"] for row in selected]
        )
        replay_stats = residual_statistics([row["replay_residual_m"] for row in selected])
        tag_stats = magnitude_statistics(
            [row["reference_replay_tag_map_difference_m"] for row in selected]
        )
        windows.append(
            {
                "start_stamp_s": window_start,
                "end_stamp_s": window_end,
                "reference": reference_stats,
                "replay": replay_stats,
                "tag_map_difference": tag_stats,
            }
        )
        if is_last:
            break
        window_start = window_end
    return windows


def closure_direction_diagnostic(rows, reference_sim2, replay_sim2):
    window_seconds = TIME_BIN_WIDTH_S
    first_stamp = min(row["header_stamp_s"] for row in rows)
    last_stamp = max(row["header_stamp_s"] for row in rows)
    early = [row for row in rows if row["header_stamp_s"] <= first_stamp + window_seconds]
    late = [row for row in rows if row["header_stamp_s"] >= last_stamp - window_seconds]

    def mean_difference(selected):
        return np.mean(
            [
                [
                    row["reference_minus_replay_tag_map_x_m"],
                    row["reference_minus_replay_tag_map_y_m"],
                ]
                for row in selected
            ],
            axis=0,
        )

    early_difference = mean_difference(early)
    late_difference = mean_difference(late)
    observed_change = late_difference - early_difference

    def predicted_closure(sim2):
        closure = sim2["source"].get("closure_diagnostic", {})
        fits = closure.get("fits", {}).get("sim2", {})
        first = np.asarray(fits.get("G01_predicted_map_xy"), dtype=float)
        last = np.asarray(fits.get("G13_predicted_map_xy"), dtype=float)
        if first.shape != (2,) or last.shape != (2,):
            return None
        return last - first

    reference_closure = predicted_closure(reference_sim2)
    replay_closure = predicted_closure(replay_sim2)
    expected_change = None
    cosine = None
    if reference_closure is not None and replay_closure is not None:
        expected_change = reference_closure - replay_closure
        denominator = float(np.linalg.norm(expected_change) * np.linalg.norm(observed_change))
        if denominator > 0.0:
            cosine = float(np.dot(expected_change, observed_change) / denominator)
    return {
        "comparison_window_width_s": window_seconds,
        "early_sample_count": len(early),
        "late_sample_count": len(late),
        "early_mean_reference_minus_replay_tag_xy_m": early_difference.tolist(),
        "late_mean_reference_minus_replay_tag_xy_m": late_difference.tolist(),
        "late_minus_early_tag_difference_change_xy_m": observed_change.tolist(),
        "late_minus_early_tag_difference_change_norm_m": float(np.linalg.norm(observed_change)),
        "reference_G01_to_G13_predicted_map_delta_xy_m": (
            None if reference_closure is None else reference_closure.tolist()
        ),
        "replay_G01_to_G13_predicted_map_delta_xy_m": (
            None if replay_closure is None else replay_closure.tolist()
        ),
        "expected_reference_minus_replay_closure_change_xy_m": (
            None if expected_change is None else expected_change.tolist()
        ),
        "observed_vs_expected_direction_cosine": cosine,
        "interpretation_limit": (
            "This is a numerical direction comparison only; it does not identify LOS/NLOS, "
            "hardware, or synchronization causes."
        ),
    }


def write_csv(path, fieldnames, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_tag_difference(rows, output_path, start_s):
    times = np.asarray([row["header_stamp_s"] - start_s for row in rows])
    figure, axis = plt.subplots(figsize=(13, 6))
    axis.plot(times, [row["reference_minus_replay_tag_map_x_m"] for row in rows], label="Reference - Replay X", linewidth=0.8)
    axis.plot(times, [row["reference_minus_replay_tag_map_y_m"] for row in rows], label="Reference - Replay Y", linewidth=0.8)
    axis.plot(times, [row["reference_replay_tag_map_difference_m"] for row in rows], label="XY norm", linewidth=1.0)
    axis.set_title("Reference versus Replay tag position in map frame")
    axis.set_xlabel("Time from stable interval start (s)")
    axis.set_ylabel("Difference (m)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_residual_vs_time(rows, output_path, start_s):
    figure, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    colors = plt.get_cmap("tab10")
    for responder_index, responder_id in enumerate(EXPECTED_RESPONDERS):
        selected = [row for row in rows if row["responder_id"] == responder_id]
        times = [row["header_stamp_s"] - start_s for row in selected]
        color = colors(responder_index)
        axes[0].scatter(times, [row["reference_residual_m"] for row in selected], s=5, alpha=0.55, color=color, label=str(responder_id))
        axes[1].scatter(times, [row["replay_residual_m"] for row in selected], s=5, alpha=0.55, color=color, label=str(responder_id))
    axes[0].set_title("Reference residuals (complete distribution)")
    axes[1].set_title("Replay residuals (complete distribution)")
    axes[1].set_xlabel("Time from stable interval start (s)")
    for axis in axes:
        axis.set_ylabel("Predicted - measured range (m)")
        axis.grid(True, alpha=0.3)
        axis.legend(ncol=6)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_residual_by_anchor(rows, output_path):
    positions = np.arange(len(EXPECTED_RESPONDERS), dtype=float)
    reference = [
        [row["reference_residual_m"] for row in rows if row["responder_id"] == responder_id]
        for responder_id in EXPECTED_RESPONDERS
    ]
    replay = [
        [row["replay_residual_m"] for row in rows if row["responder_id"] == responder_id]
        for responder_id in EXPECTED_RESPONDERS
    ]
    figure, axis = plt.subplots(figsize=(13, 7))
    first = axis.boxplot(reference, positions=positions - 0.17, widths=0.28, patch_artist=True, showfliers=True)
    second = axis.boxplot(replay, positions=positions + 0.17, widths=0.28, patch_artist=True, showfliers=True)
    for patch in first["boxes"]:
        patch.set_facecolor("tab:blue")
        patch.set_alpha(0.55)
    for patch in second["boxes"]:
        patch.set_facecolor("tab:orange")
        patch.set_alpha(0.55)
    axis.plot([], [], color="tab:blue", linewidth=8, alpha=0.55, label="Reference")
    axis.plot([], [], color="tab:orange", linewidth=8, alpha=0.55, label="Replay")
    axis.set_xticks(positions)
    axis.set_xticklabels([str(value) for value in EXPECTED_RESPONDERS])
    axis.set_xlabel("Responder ID")
    axis.set_ylabel("Predicted - measured range (m)")
    axis.set_title("Residual distribution by anchor (all outliers retained)")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_predicted_vs_measured(rows, output_path):
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    measured = np.asarray([row["measured_range_m"] for row in rows])
    lower = float(min(np.min(measured), *(min(row[f"{label}_predicted_range_m"] for row in rows) for label in ("reference", "replay"))))
    upper = float(max(np.max(measured), *(max(row[f"{label}_predicted_range_m"] for row in rows) for label in ("reference", "replay"))))
    colors = plt.get_cmap("tab10")
    for axis, label in zip(axes, ("reference", "replay")):
        for index, responder_id in enumerate(EXPECTED_RESPONDERS):
            selected = [row for row in rows if row["responder_id"] == responder_id]
            axis.scatter([row["measured_range_m"] for row in selected], [row[f"{label}_predicted_range_m"] for row in selected], s=6, alpha=0.5, color=colors(index), label=str(responder_id))
        axis.plot([lower, upper], [lower, upper], "k--", linewidth=1.2, label="y=x")
        axis.set_title(label.capitalize())
        axis.set_xlabel("Measured range (m)")
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Predicted range (m)")
    axes[1].legend(ncol=2)
    figure.suptitle("Predicted versus measured range (complete distribution)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_control_time(rows, output_path, trajectory_label, start_s, end_s):
    figure, axis = plt.subplots(figsize=(14, 7))
    colors = plt.get_cmap("tab10")
    for index, responder_id in enumerate(EXPECTED_RESPONDERS):
        selected = [row for row in rows if row["responder_id"] == responder_id]
        axis.scatter(
            [row["header_stamp_s"] - start_s for row in selected],
            [row[f"{trajectory_label}_residual_m"] for row in selected],
            s=5,
            alpha=0.45,
            color=colors(index),
            label=str(responder_id),
        )
    window_start = 0.0
    centers = []
    medians = []
    p10 = []
    p90 = []
    while window_start < end_s - start_s:
        window_end = min(window_start + TIME_BIN_WIDTH_S, end_s - start_s)
        values = [
            row[f"{trajectory_label}_residual_m"]
            for row in rows
            if window_start <= row["header_stamp_s"] - start_s
            and (row["header_stamp_s"] - start_s < window_end or window_end == end_s - start_s)
        ]
        if values:
            centers.append((window_start + window_end) / 2.0)
            medians.append(float(np.median(values)))
            p10.append(float(np.percentile(values, 10)))
            p90.append(float(np.percentile(values, 90)))
        window_start = window_end
    axis.plot(centers, medians, color="black", linewidth=2.0, label="60 s median")
    axis.fill_between(centers, p10, p90, color="gray", alpha=0.2, label="60 s P10-P90")
    axis.set_title(f"{trajectory_label.capitalize()} residual versus post-reboot control time")
    axis.set_xlabel("Time from stable interval start (s)")
    axis.set_ylabel("Predicted - measured range (m)")
    axis.grid(True, alpha=0.3)
    axis.legend(ncol=4)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    args = build_parser().parse_args()
    input_paths = {
        "bag": args.bag.resolve(),
        "reference_trajectory": args.reference_trajectory.resolve(),
        "reference_sim2": args.reference_sim2.resolve(),
        "replay_trajectory": args.replay_trajectory.resolve(),
        "replay_sim2": args.replay_sim2.resolve(),
        "anchors": args.anchors.resolve(),
    }
    for label, path in input_paths.items():
        require_file(path, label)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise ValueError(f"output directory already exists; refusing to overwrite: {output_dir}")
    if args.start_stamp_ns > args.end_stamp_ns:
        raise ValueError("start-stamp-ns must not exceed end-stamp-ns")
    tag_height_m = finite_float(args.tag_height_m, "tag-height-m")
    if not args.topic.startswith("/"):
        raise ValueError("topic must be an absolute ROS topic")

    message_type, bag_topic_count = inspect_bag_type(input_paths["bag"], args.topic)
    reference_trajectory = load_trajectory(input_paths["reference_trajectory"], "Reference")
    replay_trajectory = load_trajectory(input_paths["replay_trajectory"], "Replay")
    reference_sim2 = load_sim2(input_paths["reference_sim2"], "Reference")
    replay_sim2 = load_sim2(input_paths["replay_sim2"], "Replay")
    ground_z_m, lever_body, anchors = load_anchors(input_paths["anchors"])

    rows, counters, association_reasons = read_measurements(
        input_paths["bag"],
        args.topic,
        args.start_stamp_ns,
        args.end_stamp_ns,
        reference_trajectory,
        replay_trajectory,
        reference_sim2,
        replay_sim2,
        lever_body,
        anchors,
        tag_height_m,
    )
    if not rows:
        raise ValueError("no UWB measurements were successfully associated with both trajectories")
    if counters.get("message_total", 0) != bag_topic_count:
        raise ValueError("iterated UWB message count does not match rosbag topic metadata")

    reference_statistics = []
    replay_statistics = []
    for height_m in SENSITIVITY_HEIGHTS_M:
        reference_statistics.extend(
            statistics_for_height(rows, "reference", height_m, anchors)
        )
        replay_statistics.extend(statistics_for_height(rows, "replay", height_m, anchors))

    main_reference = {
        str(entry["responder_id"]): entry
        for entry in reference_statistics
        if entry["tag_height_m"] == tag_height_m
    }
    main_replay = {
        str(entry["responder_id"]): entry
        for entry in replay_statistics
        if entry["tag_height_m"] == tag_height_m
    }
    per_anchor_rows = []
    for responder_id in EXPECTED_RESPONDERS:
        selected = [row for row in rows if row["responder_id"] == responder_id]
        difference_stats = magnitude_statistics(
            [row["reference_replay_tag_map_difference_m"] for row in selected]
        )
        predicted_difference_stats = magnitude_statistics(
            [abs(row["reference_minus_replay_predicted_range_m"]) for row in selected]
        )
        entry = {"responder_id": responder_id}
        entry.update({f"reference_{key}": value for key, value in main_reference[str(responder_id)].items() if key not in ("tag_height_m", "scope", "responder_id")})
        entry.update({f"replay_{key}": value for key, value in main_replay[str(responder_id)].items() if key not in ("tag_height_m", "scope", "responder_id")})
        entry.update({f"tag_difference_{key}": value for key, value in difference_stats.items()})
        entry.update({f"predicted_range_difference_{key}": value for key, value in predicted_difference_stats.items()})
        per_anchor_rows.append(entry)

    tag_difference_statistics = magnitude_statistics(
        [row["reference_replay_tag_map_difference_m"] for row in rows]
    )
    predicted_difference_statistics = magnitude_statistics(
        [abs(row["reference_minus_replay_predicted_range_m"]) for row in rows]
    )
    header_minus_host = [
        row["header_minus_host_s"]
        for row in rows
        if math.isfinite(row["header_minus_host_s"])
    ]
    time_windows = build_time_window_statistics(rows, args.start_stamp_ns, args.end_stamp_ns)
    closure_diagnostic = closure_direction_diagnostic(rows, reference_sim2, replay_sim2)

    input_hashes = {label: sha256_file(path) for label, path in input_paths.items()}
    if output_dir.exists():
        raise ValueError(f"output directory appeared during validation: {output_dir}")
    output_dir.mkdir(parents=True)

    measurement_fields = list(rows[0].keys())
    write_csv(output_dir / "uwb_reference_replay_measurements.csv", measurement_fields, rows)
    statistics_fields = list(reference_statistics[0].keys())
    write_csv(output_dir / "uwb_reference_statistics.csv", statistics_fields, reference_statistics)
    write_csv(output_dir / "uwb_replay_statistics.csv", statistics_fields, replay_statistics)
    write_csv(
        output_dir / "uwb_reference_replay_per_anchor.csv",
        list(per_anchor_rows[0].keys()),
        per_anchor_rows,
    )

    summary = {
        "inputs": {
            label: {"path": str(path), "sha256": input_hashes[label]}
            for label, path in input_paths.items()
        },
        "topic": args.topic,
        "message_type": message_type,
        "stable_time_interval": {
            "start_stamp_ns": args.start_stamp_ns,
            "end_stamp_ns": args.end_stamp_ns,
            "interval_is_closed": True,
            "description": "Reference and Replay common third-longest post-reboot stable segment",
        },
        "tag_height": {
            "main_tag_height_m": tag_height_m,
            "source": "user-provided approximate 30 cm physical estimate; not a precision measurement",
            "sensitivity_heights_m": list(SENSITIVITY_HEIGHTS_M),
            "selection_warning": "Sensitivity results do not select a best or true tag height.",
        },
        "geometry": {
            "transform_equation": EXPECTED_TRANSFORM_EQUATION,
            "lever_equation": "lever_map = R_map_vins_3d * R_vins_body * P_UWB_IMU",
            "lever_is_not_scaled_by_sim2": True,
            "P_UWB_IMU_m": lever_body.tolist(),
            "anchor_frame": "map",
            "ground_z_m": ground_z_m,
            "residual_definition": "predicted_range_m - measured_range_m",
            "maximum_interpolation_bracket_age_s": MAX_BRACKET_AGE_S,
        },
        "reference_sim2": {
            "scale_map_per_vins": reference_sim2["scale"],
            "R_map_vins": reference_sim2["rotation"].tolist(),
            "t_map_vins": reference_sim2["translation"].tolist(),
            "rotation_determinant": reference_sim2["determinant"],
        },
        "replay_sim2": {
            "scale_map_per_vins": replay_sim2["scale"],
            "R_map_vins": replay_sim2["rotation"].tolist(),
            "t_map_vins": replay_sim2["translation"].tolist(),
            "rotation_determinant": replay_sim2["determinant"],
        },
        "message_counts": counters,
        "association_failure_reasons": association_reasons,
        "header_minus_host_seconds": scalar_statistics(header_minus_host, "_s"),
        "main_height_statistics": {
            "reference": main_reference,
            "replay": main_replay,
            "reference_replay_tag_map_difference": tag_difference_statistics,
            "absolute_reference_minus_replay_predicted_range": predicted_difference_statistics,
        },
        "height_sensitivity": {
            "reference": reference_statistics,
            "replay": replay_statistics,
        },
        "fixed_60_second_time_window_statistics": time_windows,
        "G01_to_G13_direction_diagnostic": closure_diagnostic,
        "causal_interpretation_limit": (
            "No residual-based filtering or LOS/NLOS, hardware, or time-synchronization "
            "classification was performed."
        ),
    }
    with (output_dir / "uwb_reference_replay_summary.yaml").open("x") as stream:
        yaml.safe_dump(summary, stream, sort_keys=False, allow_unicode=True)

    start_s = args.start_stamp_ns * 1e-9
    end_s = args.end_stamp_ns * 1e-9
    plot_tag_difference(
        rows, output_dir / "reference_replay_tag_map_difference_vs_time.png", start_s
    )
    plot_residual_vs_time(
        rows, output_dir / "reference_replay_residual_vs_time.png", start_s
    )
    plot_residual_by_anchor(
        rows, output_dir / "reference_replay_residual_by_anchor.png"
    )
    plot_predicted_vs_measured(
        rows, output_dir / "reference_replay_predicted_vs_measured.png"
    )
    plot_control_time(
        rows, output_dir / "replay_residual_vs_control_time.png", "replay", start_s, end_s
    )
    plot_control_time(
        rows,
        output_dir / "reference_residual_vs_control_time.png",
        "reference",
        start_s,
        end_s,
    )

    print(f"Bag: {input_paths['bag']}")
    print(f"Reference trajectory: {input_paths['reference_trajectory']}")
    print(f"Reference Sim(2): {input_paths['reference_sim2']}")
    print(f"Replay trajectory: {input_paths['replay_trajectory']}")
    print(f"Replay Sim(2): {input_paths['replay_sim2']}")
    print(f"Anchors: {input_paths['anchors']}")
    print(f"Output directory: {output_dir}")
    print(f"Message counts: {counters}")
    print(f"Reference main-height overall: {main_reference['all']}")
    print(f"Replay main-height overall: {main_replay['all']}")
    print(f"Tag map difference: {tag_difference_statistics}")
    print("Tag height 0.3 m is the user-provided approximate 30 cm estimate, not a precision measurement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
