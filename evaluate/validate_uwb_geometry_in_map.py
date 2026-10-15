#!/usr/bin/env python3
"""Validate aligned UWB ranges against a Sim(2)-mapped VINS trajectory."""

import argparse
import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rosbag
import yaml


TRAJECTORY_FIELD_COUNT = 11
MAX_INTERPOLATION_AGE_S = 0.24
EXPECTED_RESPONDER_IDS = (101, 103, 104, 105, 106, 107)


@dataclass
class AnchorCounters:
    received: int = 0
    valid_status_and_range: int = 0
    associated: int = 0
    skipped_no_bracket: int = 0
    skipped_age: int = 0


@dataclass
class Measurement:
    header_stamp_s: float
    host_timestamp_s: float
    requester_id: int
    responder_id: int
    range_status: int
    measured_range_m: float
    range_error_estimate_m: float
    noise: int
    vpeak: int
    snr_db: float
    body_vins: np.ndarray
    tag_map_xy: np.ndarray
    anchor_map: np.ndarray
    horizontal_range_m: float
    height_squared_observation_m2: float
    interpolation_before_age_s: float
    interpolation_after_age_s: float
    vertical_separation_abs_m: float = math.nan
    predicted_range_m: float = math.nan
    residual_m: float = math.nan


@dataclass
class ProcessingStatistics:
    message_total: int = 0
    valid_message_count: int = 0
    associated_count: int = 0
    skipped_unknown_responder_count: int = 0
    unknown_responder_counts: Dict[int, int] = field(default_factory=dict)
    skipped_invalid_status_count: int = 0
    skipped_invalid_range_count: int = 0
    skipped_nonfinite_header_stamp_count: int = 0
    skipped_no_bracket_count: int = 0
    skipped_interpolation_age_count: int = 0
    nonfinite_host_timestamp_count: int = 0
    header_minus_host_s: List[float] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline UWB geometry validation in the measured map frame using a "
            "diagnostic VINS-to-map Sim(2). No optimization is performed."
        )
    )
    parser.add_argument("--bag", required=True, type=Path, help="Input ROS bag")
    parser.add_argument("--trajectory", required=True, type=Path,
                        help="Headerless VINS no-loop trajectory CSV")
    parser.add_argument("--sim2", required=True, type=Path,
                        help="Diagnostic Sim(2) YAML")
    parser.add_argument("--anchors", required=True, type=Path,
                        help="Measured map-frame UWB anchor YAML")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New output directory; existing paths are rejected")
    parser.add_argument("--topic", default="/uwb/range",
                        help="UWB topic (default: /uwb/range)")
    return parser.parse_args()


def require_file(path: Path, name: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"{name} does not exist or is not a file: {resolved}")
    return resolved


def finite_array(value: object, shape: Tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have shape {shape} and contain only finite values")
    return array


def read_sim2(path: Path) -> Tuple[float, np.ndarray, np.ndarray]:
    with path.open("r") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("Sim(2) YAML root must be a mapping")
    try:
        scale = float(data["scale_map_per_vins"])
        rotation = finite_array(data["R_map_vins"], (2, 2), "R_map_vins")
        translation = finite_array(data["t_map_vins"], (2,), "t_map_vins")
    except KeyError as error:
        raise ValueError(f"Sim(2) YAML is missing key {error.args[0]}") from error
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale_map_per_vins must be finite and positive")
    if not np.allclose(rotation.T @ rotation, np.eye(2), atol=1e-9):
        raise ValueError("R_map_vins must be orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-9):
        raise ValueError("R_map_vins must have determinant +1")
    return scale, rotation, translation


def read_anchors(path: Path) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    with path.open("r") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict) or data.get("anchor_frame") != "map":
        raise ValueError("anchor YAML anchor_frame must equal 'map'")
    raw_anchors = data.get("anchors")
    if not isinstance(raw_anchors, dict):
        raise ValueError("anchor YAML key 'anchors' must be a mapping")
    anchors: Dict[int, np.ndarray] = {}
    for raw_id, raw_position in raw_anchors.items():
        responder_id = int(raw_id)
        anchors[responder_id] = finite_array(
            raw_position, (3,), f"anchors[{responder_id}]")
    if tuple(sorted(anchors)) != EXPECTED_RESPONDER_IDS:
        raise ValueError(
            f"anchor IDs must be exactly {EXPECTED_RESPONDER_IDS}, got {tuple(sorted(anchors))}"
        )
    lever = finite_array(data.get("P_UWB_IMU"), (3,), "P_UWB_IMU")
    if not np.allclose(lever, np.array([-0.3, 0.0, 0.0]), atol=1e-12):
        raise ValueError("P_UWB_IMU must equal [-0.3, 0.0, 0.0] m for this dataset")
    anchor_heights = np.asarray([position[2] for position in anchors.values()])
    if not np.allclose(anchor_heights, 1.0, atol=1e-12):
        raise ValueError("all measured map anchor z coordinates must equal 1.0 m")
    return anchors, lever


def read_trajectory(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    timestamps_s: List[float] = []
    positions: List[List[float]] = []
    quaternions_wxyz: List[List[float]] = []
    with path.open("r", newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream), start=1):
            while row and row[-1].strip() == "":
                row.pop()
            if not row:
                continue
            if len(row) != TRAJECTORY_FIELD_COUNT:
                raise ValueError(
                    f"trajectory line {line_number} has {len(row)} non-empty fields; expected 11"
                )
            try:
                timestamp_ns = int(row[0])
                numeric = np.asarray([float(value) for value in row[1:]], dtype=float)
            except ValueError as error:
                raise ValueError(f"invalid trajectory line {line_number}: {error}") from error
            if not np.all(np.isfinite(numeric)):
                raise ValueError(f"trajectory line {line_number} contains non-finite values")
            quaternion = numeric[3:7]
            quaternion_norm = float(np.linalg.norm(quaternion))
            if not math.isfinite(quaternion_norm) or quaternion_norm <= 0.0:
                raise ValueError(f"trajectory line {line_number} contains an invalid quaternion")
            timestamps_s.append(timestamp_ns * 1e-9)
            positions.append(numeric[0:3].tolist())
            quaternions_wxyz.append((quaternion / quaternion_norm).tolist())
    if len(timestamps_s) < 2:
        raise ValueError("trajectory must contain at least two samples")
    timestamps = np.asarray(timestamps_s, dtype=float)
    if not np.all(np.diff(timestamps) > 0.0):
        raise ValueError("trajectory timestamps must be strictly increasing")
    return timestamps, np.asarray(positions), np.asarray(quaternions_wxyz)


def slerp_wxyz(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    first = first / np.linalg.norm(first)
    second = second / np.linalg.norm(second)
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        result = first + fraction * (second - first)
        return result / np.linalg.norm(result)
    angle = math.acos(dot)
    sin_angle = math.sin(angle)
    return (math.sin((1.0 - fraction) * angle) / sin_angle * first +
            math.sin(fraction * angle) / sin_angle * second)


def quaternion_wxyz_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    w_value, x_value, y_value, z_value = quaternion / np.linalg.norm(quaternion)
    return np.array([
        [1.0 - 2.0 * (y_value * y_value + z_value * z_value),
         2.0 * (x_value * y_value - z_value * w_value),
         2.0 * (x_value * z_value + y_value * w_value)],
        [2.0 * (x_value * y_value + z_value * w_value),
         1.0 - 2.0 * (x_value * x_value + z_value * z_value),
         2.0 * (y_value * z_value - x_value * w_value)],
        [2.0 * (x_value * z_value - y_value * w_value),
         2.0 * (y_value * z_value + x_value * w_value),
         1.0 - 2.0 * (x_value * x_value + y_value * y_value)],
    ])


def interpolate_trajectory(
    target_s: float,
    timestamps_s: np.ndarray,
    positions: np.ndarray,
    quaternions_wxyz: np.ndarray,
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray, float, float]], str]:
    insertion = int(np.searchsorted(timestamps_s, target_s, side="left"))
    if insertion < len(timestamps_s) and timestamps_s[insertion] == target_s:
        return ((positions[insertion].copy(), quaternions_wxyz[insertion].copy(), 0.0, 0.0),
                "success")
    if insertion == 0 or insertion == len(timestamps_s):
        return None, "no_bracket"
    before = insertion - 1
    after = insertion
    before_age = target_s - timestamps_s[before]
    after_age = timestamps_s[after] - target_s
    if (before_age > MAX_INTERPOLATION_AGE_S or
            after_age > MAX_INTERPOLATION_AGE_S):
        return None, "age"
    interval = timestamps_s[after] - timestamps_s[before]
    if not math.isfinite(interval) or interval <= 0.0:
        return None, "no_bracket"
    fraction = before_age / interval
    position = positions[before] + fraction * (positions[after] - positions[before])
    quaternion = slerp_wxyz(quaternions_wxyz[before], quaternions_wxyz[after], fraction)
    return (position, quaternion, before_age, after_age), "success"


def distribution(values: Sequence[float]) -> Dict[str, object]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"count": 0}
    return {
        "count": int(array.size),
        "minimum": float(np.min(array)),
        "mean": float(np.mean(array)),
        "standard_deviation": float(np.std(array, ddof=0)),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "maximum": float(np.max(array)),
    }


def residual_statistics(measurements: Sequence[Measurement]) -> Dict[str, object]:
    residuals = np.asarray([item.residual_m for item in measurements], dtype=float)
    if residuals.size == 0:
        return {"count": 0}
    absolute = np.abs(residuals)
    return {
        "count": int(residuals.size),
        "mean_residual_m": float(np.mean(residuals)),
        "median_residual_m": float(np.median(residuals)),
        "rmse_residual_m": float(math.sqrt(np.mean(np.square(residuals)))),
        "median_abs_residual_m": float(np.median(absolute)),
        "p90_abs_residual_m": float(np.percentile(absolute, 90)),
        "p95_abs_residual_m": float(np.percentile(absolute, 95)),
        "max_abs_residual_m": float(np.max(absolute)),
    }


def process_bag(
    bag_path: Path,
    topic: str,
    timestamps_s: np.ndarray,
    positions: np.ndarray,
    quaternions_wxyz: np.ndarray,
    scale: float,
    rotation_2d: np.ndarray,
    translation: np.ndarray,
    anchors: Dict[int, np.ndarray],
    lever_body: np.ndarray,
) -> Tuple[List[Measurement], Dict[int, AnchorCounters], ProcessingStatistics]:
    counters = {responder_id: AnchorCounters() for responder_id in EXPECTED_RESPONDER_IDS}
    statistics = ProcessingStatistics()
    measurements: List[Measurement] = []
    rotation_map_vins_3d = np.eye(3)
    rotation_map_vins_3d[:2, :2] = rotation_2d

    with rosbag.Bag(str(bag_path), "r") as bag:
        topic_info = bag.get_type_and_topic_info().topics.get(topic)
        if topic_info is None:
            raise ValueError(f"bag does not contain topic {topic}")
        if topic_info.msg_type != "vins_estimator/UWBRange":
            raise ValueError(
                f"topic {topic} has type {topic_info.msg_type}, expected vins_estimator/UWBRange"
            )
        for _, message, _ in bag.read_messages(topics=[topic]):
            statistics.message_total += 1
            header_stamp_s = float(message.header.stamp.to_sec())
            host_timestamp_s = float(message.host_timestamp_s)
            if math.isfinite(header_stamp_s) and math.isfinite(host_timestamp_s):
                statistics.header_minus_host_s.append(header_stamp_s - host_timestamp_s)
            elif not math.isfinite(host_timestamp_s):
                statistics.nonfinite_host_timestamp_count += 1

            responder_id = int(message.responder_id)
            if responder_id not in counters:
                statistics.skipped_unknown_responder_count += 1
                statistics.unknown_responder_counts[responder_id] = (
                    statistics.unknown_responder_counts.get(responder_id, 0) + 1
                )
                continue
            anchor_counter = counters[responder_id]
            anchor_counter.received += 1
            if int(message.range_status) != 0:
                statistics.skipped_invalid_status_count += 1
                continue
            measured_range_m = float(message.precision_range_m)
            if not math.isfinite(measured_range_m) or measured_range_m <= 0.0:
                statistics.skipped_invalid_range_count += 1
                continue
            if not math.isfinite(header_stamp_s):
                statistics.skipped_nonfinite_header_stamp_count += 1
                continue

            anchor_counter.valid_status_and_range += 1
            statistics.valid_message_count += 1
            interpolation, reason = interpolate_trajectory(
                header_stamp_s, timestamps_s, positions, quaternions_wxyz)
            if interpolation is None:
                if reason == "age":
                    anchor_counter.skipped_age += 1
                    statistics.skipped_interpolation_age_count += 1
                else:
                    anchor_counter.skipped_no_bracket += 1
                    statistics.skipped_no_bracket_count += 1
                continue

            body_vins, quaternion_wxyz, before_age, after_age = interpolation
            body_xy_map = scale * rotation_2d @ body_vins[:2] + translation
            rotation_vins_body = quaternion_wxyz_to_rotation(quaternion_wxyz)
            rotation_map_body = rotation_map_vins_3d @ rotation_vins_body
            lever_map = rotation_map_body @ lever_body
            tag_map_xy = body_xy_map + lever_map[:2]
            anchor_map = anchors[responder_id]
            horizontal_range = float(np.linalg.norm(tag_map_xy - anchor_map[:2]))
            height_squared = measured_range_m ** 2 - horizontal_range ** 2
            measurements.append(Measurement(
                header_stamp_s=header_stamp_s,
                host_timestamp_s=host_timestamp_s,
                requester_id=int(message.requester_id),
                responder_id=responder_id,
                range_status=int(message.range_status),
                measured_range_m=measured_range_m,
                range_error_estimate_m=float(message.precision_range_error_estimate_m),
                noise=int(message.noise),
                vpeak=int(message.vpeak),
                snr_db=float(message.snr_db),
                body_vins=body_vins,
                tag_map_xy=tag_map_xy,
                anchor_map=anchor_map,
                horizontal_range_m=horizontal_range,
                height_squared_observation_m2=height_squared,
                interpolation_before_age_s=before_age,
                interpolation_after_age_s=after_age,
            ))
            anchor_counter.associated += 1
            statistics.associated_count += 1
    return measurements, counters, statistics


def estimate_vertical_separation(measurements: Sequence[Measurement]) -> Tuple[float, Dict[int, float]]:
    per_anchor_medians: Dict[int, float] = {}
    for responder_id in EXPECTED_RESPONDER_IDS:
        values = np.asarray([
            item.height_squared_observation_m2 for item in measurements
            if item.responder_id == responder_id and
            math.isfinite(item.height_squared_observation_m2) and
            item.height_squared_observation_m2 >= 0.0
        ])
        if values.size == 0:
            raise ValueError(
                f"anchor {responder_id} has no nonnegative finite height-squared observations"
            )
        per_anchor_medians[responder_id] = float(np.median(values))
    balanced_height_squared = float(np.median(list(per_anchor_medians.values())))
    if not math.isfinite(balanced_height_squared) or balanced_height_squared < 0.0:
        raise ValueError("anchor-balanced height-squared estimate is invalid")
    return math.sqrt(balanced_height_squared), per_anchor_medians


def finalize_residuals(measurements: Sequence[Measurement], vertical_separation: float) -> None:
    for item in measurements:
        item.vertical_separation_abs_m = vertical_separation
        item.predicted_range_m = math.sqrt(
            item.horizontal_range_m ** 2 + vertical_separation ** 2)
        item.residual_m = item.predicted_range_m - item.measured_range_m


def per_anchor_statistics(
    responder_id: int,
    measurements: Sequence[Measurement],
    counters: AnchorCounters,
    nonnegative_height_median: float,
) -> Dict[str, object]:
    anchor_measurements = [item for item in measurements if item.responder_id == responder_id]
    measured = np.asarray([item.measured_range_m for item in anchor_measurements])
    predicted = np.asarray([item.predicted_range_m for item in anchor_measurements])
    height_squared = np.asarray([
        item.height_squared_observation_m2 for item in anchor_measurements])
    negative_count = int(np.count_nonzero(height_squared < 0.0))
    stats: Dict[str, object] = {
        "responder_id": responder_id,
        "received": counters.received,
        "valid_status_and_range": counters.valid_status_and_range,
        "associated": counters.associated,
        "skipped_no_bracket": counters.skipped_no_bracket,
        "skipped_age": counters.skipped_age,
        "median_measured_range_m": float(np.median(measured)),
        "median_predicted_range_m": float(np.median(predicted)),
    }
    stats.update(residual_statistics(anchor_measurements))
    stats.update({
        "median_height_squared_observation_m2": float(np.median(height_squared)),
        "median_nonnegative_height_squared_observation_m2": nonnegative_height_median,
        "negative_height_squared_count": negative_count,
        "negative_height_squared_fraction": negative_count / len(anchor_measurements),
    })
    return stats


def write_measurements(path: Path, measurements: Sequence[Measurement]) -> None:
    columns = (
        "header_stamp_s", "host_timestamp_s", "header_minus_host_s", "requester_id",
        "responder_id", "range_status", "measured_range_m", "range_error_estimate_m",
        "noise", "vpeak", "snr_db", "body_vins_x", "body_vins_y", "body_vins_z",
        "tag_map_x", "tag_map_y", "anchor_map_x", "anchor_map_y", "anchor_map_z",
        "horizontal_range_m", "height_squared_observation_m2",
        "vertical_separation_abs_m", "predicted_range_m", "residual_m",
        "abs_residual_m", "interpolation_before_age_s", "interpolation_after_age_s",
    )
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for item in measurements:
            writer.writerow({
                "header_stamp_s": f"{item.header_stamp_s:.9f}",
                "host_timestamp_s": f"{item.host_timestamp_s:.9f}",
                "header_minus_host_s": f"{item.header_stamp_s - item.host_timestamp_s:.9f}",
                "requester_id": item.requester_id,
                "responder_id": item.responder_id,
                "range_status": item.range_status,
                "measured_range_m": f"{item.measured_range_m:.12g}",
                "range_error_estimate_m": f"{item.range_error_estimate_m:.12g}",
                "noise": item.noise,
                "vpeak": item.vpeak,
                "snr_db": f"{item.snr_db:.12g}",
                "body_vins_x": f"{item.body_vins[0]:.12g}",
                "body_vins_y": f"{item.body_vins[1]:.12g}",
                "body_vins_z": f"{item.body_vins[2]:.12g}",
                "tag_map_x": f"{item.tag_map_xy[0]:.12g}",
                "tag_map_y": f"{item.tag_map_xy[1]:.12g}",
                "anchor_map_x": f"{item.anchor_map[0]:.12g}",
                "anchor_map_y": f"{item.anchor_map[1]:.12g}",
                "anchor_map_z": f"{item.anchor_map[2]:.12g}",
                "horizontal_range_m": f"{item.horizontal_range_m:.12g}",
                "height_squared_observation_m2": f"{item.height_squared_observation_m2:.12g}",
                "vertical_separation_abs_m": f"{item.vertical_separation_abs_m:.12g}",
                "predicted_range_m": f"{item.predicted_range_m:.12g}",
                "residual_m": f"{item.residual_m:.12g}",
                "abs_residual_m": f"{abs(item.residual_m):.12g}",
                "interpolation_before_age_s": f"{item.interpolation_before_age_s:.12g}",
                "interpolation_after_age_s": f"{item.interpolation_after_age_s:.12g}",
            })


def write_per_anchor(path: Path, statistics: Dict[int, Dict[str, object]]) -> None:
    columns = (
        "responder_id", "received", "valid_status_and_range", "associated",
        "skipped_no_bracket", "skipped_age", "median_measured_range_m",
        "median_predicted_range_m", "mean_residual_m", "median_residual_m",
        "rmse_residual_m", "median_abs_residual_m", "p90_abs_residual_m",
        "p95_abs_residual_m", "max_abs_residual_m",
        "median_height_squared_observation_m2", "negative_height_squared_count",
        "negative_height_squared_fraction",
    )
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for responder_id in EXPECTED_RESPONDER_IDS:
            writer.writerow(statistics[responder_id])


def save_figure(path: Path, figure: plt.Figure) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite plot: {path}")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_residual_vs_time(path: Path, measurements: Sequence[Measurement]) -> None:
    figure, axis = plt.subplots(figsize=(12, 6))
    for responder_id in EXPECTED_RESPONDER_IDS:
        selected = [item for item in measurements if item.responder_id == responder_id]
        axis.scatter([item.header_stamp_s for item in selected],
                     [item.residual_m for item in selected], s=7, alpha=0.55,
                     label=str(responder_id))
    axis.axhline(0.0, color="black", linewidth=1.0)
    axis.set_xlabel("UWB header stamp [s]")
    axis.set_ylabel("predicted - measured range [m]")
    axis.set_title("UWB map-geometry residual versus time")
    axis.grid(True, alpha=0.3)
    axis.legend(title="responder_id")
    save_figure(path, figure)


def plot_histograms(path: Path, measurements: Sequence[Measurement]) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(13, 8))
    for axis, responder_id in zip(axes.flat, EXPECTED_RESPONDER_IDS):
        values = [item.residual_m for item in measurements if item.responder_id == responder_id]
        axis.hist(values, bins=50, alpha=0.8)
        axis.axvline(0.0, color="black", linewidth=1.0)
        axis.set_title(str(responder_id))
        axis.set_xlabel("residual [m]")
        axis.set_ylabel("count")
        axis.grid(True, alpha=0.25)
    figure.suptitle("UWB residual histograms by anchor")
    save_figure(path, figure)


def plot_measured_predicted(path: Path, measurements: Sequence[Measurement]) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(13, 8))
    for axis, responder_id in zip(axes.flat, EXPECTED_RESPONDER_IDS):
        selected = [item for item in measurements if item.responder_id == responder_id]
        measured = np.asarray([item.measured_range_m for item in selected])
        predicted = np.asarray([item.predicted_range_m for item in selected])
        lower = float(min(np.min(measured), np.min(predicted)))
        upper = float(max(np.max(measured), np.max(predicted)))
        axis.scatter(measured, predicted, s=7, alpha=0.5)
        axis.plot([lower, upper], [lower, upper], "k--", linewidth=1.0)
        axis.set_title(str(responder_id))
        axis.set_xlabel("measured [m]")
        axis.set_ylabel("predicted [m]")
        axis.grid(True, alpha=0.25)
    figure.suptitle("Measured versus predicted UWB range by anchor")
    save_figure(path, figure)


def plot_height_squared(path: Path, measurements: Sequence[Measurement]) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(13, 8))
    for axis, responder_id in zip(axes.flat, EXPECTED_RESPONDER_IDS):
        values = [item.height_squared_observation_m2 for item in measurements
                  if item.responder_id == responder_id]
        axis.hist(values, bins=50, alpha=0.8)
        axis.axvline(0.0, color="red", linestyle="--", linewidth=1.5,
                     label="zero")
        axis.set_title(str(responder_id))
        axis.set_xlabel("range² - horizontal_range² [m²]")
        axis.set_ylabel("count")
        axis.grid(True, alpha=0.25)
        axis.legend()
    figure.suptitle("Height-squared observations by anchor (negative values retained)")
    save_figure(path, figure)


def main() -> int:
    args = parse_args()
    try:
        bag_path = require_file(args.bag, "bag")
        trajectory_path = require_file(args.trajectory, "trajectory")
        sim2_path = require_file(args.sim2, "Sim(2) YAML")
        anchors_path = require_file(args.anchors, "anchor YAML")
        output_dir = args.output_dir.expanduser().resolve()
        if output_dir.exists():
            raise ValueError(f"output directory already exists; refusing to overwrite: {output_dir}")
        if not args.topic:
            raise ValueError("--topic must not be empty")

        scale, rotation_2d, translation = read_sim2(sim2_path)
        anchors, lever_body = read_anchors(anchors_path)
        timestamps_s, positions, quaternions_wxyz = read_trajectory(trajectory_path)
        measurements, counters, processing = process_bag(
            bag_path, args.topic, timestamps_s, positions, quaternions_wxyz,
            scale, rotation_2d, translation, anchors, lever_body)
        if not measurements:
            raise ValueError("no valid UWB measurements were associated to the trajectory")
        vertical_separation, nonnegative_height_medians = estimate_vertical_separation(measurements)
        finalize_residuals(measurements, vertical_separation)
        anchor_statistics = {
            responder_id: per_anchor_statistics(
                responder_id, measurements, counters[responder_id],
                nonnegative_height_medians[responder_id])
            for responder_id in EXPECTED_RESPONDER_IDS
        }
        overall_residuals = residual_statistics(measurements)
        header_host_statistics = distribution(processing.header_minus_host_s)
        low_height = 1.0 - vertical_separation
        high_height = 1.0 + vertical_separation

        output_dir.mkdir(parents=True, exist_ok=False)
        write_measurements(output_dir / "uwb_geometry_measurements.csv", measurements)
        write_per_anchor(output_dir / "uwb_geometry_per_anchor.csv", anchor_statistics)
        summary = {
            "inputs": {
                "bag": str(bag_path),
                "trajectory": str(trajectory_path),
                "sim2": str(sim2_path),
                "anchors": str(anchors_path),
                "topic": args.topic,
            },
            "message_total": processing.message_total,
            "valid_message_count": processing.valid_message_count,
            "associated_count": processing.associated_count,
            "skip_counts": {
                "unknown_responder": processing.skipped_unknown_responder_count,
                "unknown_responder_counts": processing.unknown_responder_counts,
                "invalid_status": processing.skipped_invalid_status_count,
                "invalid_range": processing.skipped_invalid_range_count,
                "nonfinite_header_stamp": processing.skipped_nonfinite_header_stamp_count,
                "no_bracket": processing.skipped_no_bracket_count,
                "interpolation_age_over_0_24_s": processing.skipped_interpolation_age_count,
                "nonfinite_host_timestamp": processing.nonfinite_host_timestamp_count,
            },
            "sim2": {
                "scale_map_per_vins": scale,
                "R_map_vins": rotation_2d.tolist(),
                "t_map_vins": translation.tolist(),
            },
            "P_UWB_IMU_m": lever_body.tolist(),
            "max_interpolation_age_s": MAX_INTERPOLATION_AGE_S,
            "anchor_balanced_nonnegative_height_squared_medians_m2": nonnegative_height_medians,
            "vertical_separation_abs_m": vertical_separation,
            "tag_height_solution_low_m": low_height,
            "tag_height_solution_high_m": high_height,
            "header_minus_host_s_statistics": header_host_statistics,
            "overall_residual_statistics": overall_residuals,
            "per_anchor_statistics": anchor_statistics,
        }
        with (output_dir / "uwb_geometry_summary.yaml").open("x") as stream:
            yaml.safe_dump(summary, stream, sort_keys=False, default_flow_style=False)
        plot_residual_vs_time(output_dir / "residual_vs_time.png", measurements)
        plot_histograms(output_dir / "residual_histogram_by_anchor.png", measurements)
        plot_measured_predicted(output_dir / "measured_vs_predicted_by_anchor.png", measurements)
        plot_height_squared(output_dir / "height_squared_by_anchor.png", measurements)

        print(f"bag: {bag_path}")
        print(f"trajectory: {trajectory_path}")
        print(f"sim2: {sim2_path}")
        print(f"anchors: {anchors_path}")
        print(f"topic: {args.topic}")
        print(f"output directory: {output_dir}")
        print(f"messages: total={processing.message_total} valid={processing.valid_message_count} "
              f"associated={processing.associated_count}")
        print(f"skips: unknown_responder={processing.skipped_unknown_responder_count} "
              f"invalid_status={processing.skipped_invalid_status_count} "
              f"invalid_range={processing.skipped_invalid_range_count} "
              f"nonfinite_header={processing.skipped_nonfinite_header_stamp_count} "
              f"no_bracket={processing.skipped_no_bracket_count} "
              f"age={processing.skipped_interpolation_age_count}")
        print(f"vertical_separation_abs_m={vertical_separation:.12f}")
        print(f"tag_height_solution_low_m={low_height:.12f}")
        print(f"tag_height_solution_high_m={high_height:.12f}")
        print(f"header_minus_host_s_statistics={header_host_statistics}")
        print(f"overall_residual_statistics={overall_residuals}")
        for responder_id in EXPECTED_RESPONDER_IDS:
            print(f"anchor {responder_id}: {anchor_statistics[responder_id]}")
        return 0
    except (OSError, ValueError, csv.Error, np.linalg.LinAlgError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
