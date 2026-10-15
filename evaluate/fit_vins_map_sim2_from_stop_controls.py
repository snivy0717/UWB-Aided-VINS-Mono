#!/usr/bin/env python3
"""Fit independent map-from-VINS SE(2)/Sim(2) transforms from stop controls."""

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


TRAJECTORY_FIELDS = (
    "timestamp_ns", "Px", "Py", "Pz", "Qw", "Qx", "Qy", "Qz",
    "Vx", "Vy", "Vz",
)
STOP_FIELDS = (
    "segment_id", "start_idx", "end_idx", "sample_count", "duration_s",
    "center_idx", "start_timestamp", "center_timestamp", "end_timestamp",
    "start_time_from_trajectory_s", "center_time_from_trajectory_s",
    "end_time_from_trajectory_s", "mean_x", "mean_y", "mean_z",
    "std_x", "std_y", "std_z",
)


@dataclass
class Trajectory:
    timestamps: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray


@dataclass
class StopWindow:
    segment_id: int
    start_timestamp: int
    center_timestamp: int
    end_timestamp: int


@dataclass
class SegmentObservation:
    segment_id: int
    sample_count: int
    requested_start_timestamp: int
    requested_end_timestamp: int
    actual_first_timestamp: int
    actual_last_timestamp: int
    tag_samples_xy: np.ndarray


@dataclass
class ControlGroup:
    group_id: str
    segment_ids: Tuple[int, ...]
    map_xy: np.ndarray


@dataclass
class GroupObservation:
    group: ControlGroup
    sample_count: int
    first_timestamp: int
    last_timestamp: int
    tag_mean_xy: np.ndarray
    tag_std_xy: np.ndarray


@dataclass
class FitResult:
    name: str
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    input_rank: int
    input_singular_values: np.ndarray
    predicted: np.ndarray
    residuals: np.ndarray
    errors: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit map-from-VINS SE(2) and Sim(2) independently for reference and "
            "replay trajectories using 13 equally weighted stop-control visits."
        )
    )
    parser.add_argument("--stops", required=True, type=Path)
    parser.add_argument("--control-points", required=True, type=Path)
    parser.add_argument("--reference-trajectory", required=True, type=Path)
    parser.add_argument("--replay-trajectory", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def require_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"{label} does not exist: {resolved}")
    return resolved


def read_trajectory(path: Path) -> Trajectory:
    timestamps: List[int] = []
    positions: List[List[float]] = []
    quaternions: List[List[float]] = []
    with path.open("r", newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream), start=1):
            if row and row[-1] == "":
                row.pop()
            if len(row) != len(TRAJECTORY_FIELDS):
                raise ValueError(
                    f"trajectory row {line_number} has {len(row)} fields; expected 11"
                )
            try:
                timestamp = int(row[0])
                values = np.asarray([float(value) for value in row[1:]], dtype=float)
            except ValueError as error:
                raise ValueError(f"invalid trajectory row {line_number}: {error}") from error
            if not np.all(np.isfinite(values)):
                raise ValueError(f"nonfinite trajectory value at row {line_number}")
            quaternion = values[3:7]
            quaternion_norm = float(np.linalg.norm(quaternion))
            if not math.isfinite(quaternion_norm) or quaternion_norm <= 0.0:
                raise ValueError(f"invalid quaternion norm at trajectory row {line_number}")
            timestamps.append(timestamp)
            positions.append(values[0:3].tolist())
            quaternions.append((quaternion / quaternion_norm).tolist())
    if not timestamps:
        raise ValueError(f"trajectory is empty: {path}")
    timestamp_array = np.asarray(timestamps, dtype=np.int64)
    if np.any(np.diff(timestamp_array) < 0):
        raise ValueError(f"trajectory timestamps are out of order: {path}")
    if np.unique(timestamp_array).size != timestamp_array.size:
        raise ValueError(f"trajectory has duplicate timestamps: {path}")
    return Trajectory(
        timestamps=timestamp_array,
        positions=np.asarray(positions, dtype=float),
        quaternions=np.asarray(quaternions, dtype=float),
    )


def read_stops(path: Path) -> Dict[int, StopWindow]:
    with path.open("r", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != STOP_FIELDS:
            raise ValueError("stop CSV header does not exactly match the required 18 fields")
        rows = list(reader)
    if len(rows) != 31:
        raise ValueError(f"stop CSV has {len(rows)} records; expected 31")
    windows: Dict[int, StopWindow] = {}
    for expected_id, row in enumerate(rows, start=1):
        try:
            segment_id = int(row["segment_id"])
            start = int(row["start_timestamp"])
            center = int(row["center_timestamp"])
            end = int(row["end_timestamp"])
        except ValueError as error:
            raise ValueError(f"invalid stop row for expected S{expected_id}: {error}") from error
        if segment_id != expected_id:
            raise ValueError(
                f"stop segment sequence mismatch: expected {expected_id}, got {segment_id}"
            )
        if not start <= center <= end:
            raise ValueError(f"invalid timestamp window for S{segment_id}")
        windows[segment_id] = StopWindow(segment_id, start, center, end)
    if windows[31].end_timestamp != 31127429919000:
        raise ValueError("S31 end_timestamp is not 31127429919000")
    return windows


def finite_vector(value: object, size: int, label: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{label} must be a finite vector of length {size}")
    return vector


def read_controls(path: Path) -> Tuple[np.ndarray, List[ControlGroup], List[int]]:
    with path.open("r") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("control-point YAML root must be a mapping")
    if data.get("coordinate_frame") != "map":
        raise ValueError("coordinate_frame must be map")
    if data.get("coordinate_dimension") != "xy":
        raise ValueError("coordinate_dimension must be xy")
    if data.get("point_definition") != "uwb_tag_antenna_ground_projection":
        raise ValueError("unexpected point_definition")
    lever = finite_vector(data.get("P_UWB_IMU"), 3, "P_UWB_IMU")
    excluded = [int(value) for value in data.get("excluded_segments", [])]
    if excluded != [1, 2]:
        raise ValueError("excluded_segments must exactly equal [1, 2]")
    raw_groups = data.get("control_groups")
    if not isinstance(raw_groups, list) or len(raw_groups) != 13:
        raise ValueError("control_groups must contain exactly 13 visits")
    groups: List[ControlGroup] = []
    used_segments: List[int] = []
    for expected_index, raw in enumerate(raw_groups, start=1):
        if not isinstance(raw, dict):
            raise ValueError("each control group must be a mapping")
        expected_id = f"G{expected_index:02d}"
        if raw.get("group_id") != expected_id:
            raise ValueError(f"expected group_id {expected_id}")
        segment_ids = tuple(int(value) for value in raw.get("segment_ids", []))
        if not segment_ids:
            raise ValueError(f"{expected_id} has no segment_ids")
        map_xy = finite_vector(raw.get("map_xy_m"), 2, f"{expected_id}.map_xy_m")
        groups.append(ControlGroup(expected_id, segment_ids, map_xy))
        used_segments.extend(segment_ids)
    if sorted(used_segments) != list(range(3, 32)) or len(set(used_segments)) != 29:
        raise ValueError("control groups must cover every segment S3 through S31 exactly once")
    if groups[0].segment_ids == groups[-1].segment_ids:
        raise ValueError("G01 and G13 must remain distinct visits")
    if not np.array_equal(groups[0].map_xy, groups[-1].map_xy):
        raise ValueError("G01 and G13 must refer to the same map coordinate")
    return lever, groups, excluded


def quaternion_rotation(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion
    return np.asarray([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),
         2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z),
         2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w),
         1.0 - 2.0 * (x * x + y * y)],
    ])


def extract_segments(trajectory: Trajectory, windows: Dict[int, StopWindow],
                     segment_ids: Sequence[int], lever: np.ndarray) -> Dict[int, SegmentObservation]:
    observations: Dict[int, SegmentObservation] = {}
    missing: List[int] = []
    for segment_id in sorted(segment_ids):
        window = windows[segment_id]
        begin = int(np.searchsorted(trajectory.timestamps, window.start_timestamp, side="left"))
        end = int(np.searchsorted(trajectory.timestamps, window.end_timestamp, side="right"))
        if begin >= end:
            missing.append(segment_id)
            continue
        tag_samples = np.empty((end - begin, 3), dtype=float)
        for output_index, trajectory_index in enumerate(range(begin, end)):
            rotation = quaternion_rotation(trajectory.quaternions[trajectory_index])
            tag_samples[output_index] = (
                trajectory.positions[trajectory_index] + rotation @ lever
            )
        observations[segment_id] = SegmentObservation(
            segment_id=segment_id,
            sample_count=end - begin,
            requested_start_timestamp=window.start_timestamp,
            requested_end_timestamp=window.end_timestamp,
            actual_first_timestamp=int(trajectory.timestamps[begin]),
            actual_last_timestamp=int(trajectory.timestamps[end - 1]),
            tag_samples_xy=tag_samples[:, :2],
        )
    if missing:
        raise ValueError(
            "control segments without trajectory samples: " +
            ", ".join(f"S{value}" for value in missing)
        )
    return observations


def validate_segment_coverage(trajectory: Trajectory,
                              windows: Dict[int, StopWindow],
                              segment_ids: Sequence[int], label: str) -> None:
    missing: List[int] = []
    for segment_id in sorted(segment_ids):
        window = windows[segment_id]
        begin = int(np.searchsorted(trajectory.timestamps, window.start_timestamp, side="left"))
        end = int(np.searchsorted(trajectory.timestamps, window.end_timestamp, side="right"))
        if begin >= end:
            missing.append(segment_id)
    if missing:
        raise ValueError(
            f"{label} control segments without trajectory samples: " +
            ", ".join(f"S{value}" for value in missing)
        )


def combine_groups(groups: Sequence[ControlGroup],
                   segments: Dict[int, SegmentObservation]) -> List[GroupObservation]:
    combined: List[GroupObservation] = []
    for group in groups:
        samples = np.concatenate(
            [segments[segment_id].tag_samples_xy for segment_id in group.segment_ids], axis=0
        )
        first_timestamp = min(
            segments[segment_id].actual_first_timestamp for segment_id in group.segment_ids
        )
        last_timestamp = max(
            segments[segment_id].actual_last_timestamp for segment_id in group.segment_ids
        )
        combined.append(GroupObservation(
            group=group,
            sample_count=samples.shape[0],
            first_timestamp=first_timestamp,
            last_timestamp=last_timestamp,
            tag_mean_xy=np.mean(samples, axis=0),
            tag_std_xy=np.std(samples, axis=0),
        ))
    return combined


def fit_transform(observations: Sequence[GroupObservation], name: str) -> FitResult:
    vins = np.asarray([item.tag_mean_xy for item in observations], dtype=float)
    map_points = np.asarray([item.group.map_xy for item in observations], dtype=float)
    vins_mean = np.mean(vins, axis=0)
    map_mean = np.mean(map_points, axis=0)
    vins_centered = vins - vins_mean
    map_centered = map_points - map_mean
    rank = int(np.linalg.matrix_rank(vins_centered))
    singular_values = np.linalg.svd(vins_centered, compute_uv=False)
    if rank < 2:
        raise ValueError(f"{name} fit input geometry is rank {rank}")
    covariance = map_centered.T @ vins_centered / vins.shape[0]
    u_matrix, covariance_singular_values, vt_matrix = np.linalg.svd(covariance)
    correction = np.eye(2)
    if np.linalg.det(u_matrix @ vt_matrix) < 0.0:
        correction[-1, -1] = -1.0
    rotation = u_matrix @ correction @ vt_matrix
    determinant = float(np.linalg.det(rotation))
    if not np.isclose(determinant, 1.0, atol=1e-10):
        raise ValueError(f"{name} did not produce det(R)=+1")
    if name == "se2":
        scale = 1.0
    elif name == "sim2":
        denominator = float(np.mean(np.sum(vins_centered * vins_centered, axis=1)))
        scale = float(
            np.sum(covariance_singular_values * np.diag(correction)) / denominator
        )
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("Sim(2) scale is not finite and positive")
    else:
        raise ValueError(f"unsupported fit name: {name}")
    translation = map_mean - scale * rotation @ vins_mean
    predicted = scale * (rotation @ vins.T).T + translation
    residuals = predicted - map_points
    errors = np.linalg.norm(residuals, axis=1)
    return FitResult(
        name=name,
        scale=scale,
        rotation=rotation,
        translation=translation,
        input_rank=rank,
        input_singular_values=singular_values,
        predicted=predicted,
        residuals=residuals,
        errors=errors,
    )


def error_statistics(errors: np.ndarray) -> Dict[str, float]:
    return {
        "count": int(errors.size),
        "mean_m": float(np.mean(errors)),
        "median_m": float(np.median(errors)),
        "rmse_m": float(math.sqrt(np.mean(errors * errors))),
        "p90_m": float(np.percentile(errors, 90)),
        "p95_m": float(np.percentile(errors, 95)),
        "maximum_m": float(np.max(errors)),
    }


def fit_summary(fit: FitResult) -> Dict[str, object]:
    result: Dict[str, object] = {
        "fit_name": fit.name,
        "scale_map_per_vins": fit.scale,
        "yaw_map_vins_deg": math.degrees(math.atan2(fit.rotation[1, 0], fit.rotation[0, 0])),
        "R_map_vins": fit.rotation.tolist(),
        "t_map_vins": fit.translation.tolist(),
        "rotation_determinant": float(np.linalg.det(fit.rotation)),
        "centered_input_rank": fit.input_rank,
        "centered_input_singular_values": fit.input_singular_values.tolist(),
    }
    result.update(error_statistics(fit.errors))
    return result


def closure_summary(observations: Sequence[GroupObservation],
                    fits: Sequence[FitResult]) -> Dict[str, object]:
    by_id = {item.group.group_id: item for item in observations}
    start = by_id["G01"]
    end = by_id["G13"]
    delta = end.tag_mean_xy - start.tag_mean_xy
    result: Dict[str, object] = {
        "G01_vins_tag_xy": start.tag_mean_xy.tolist(),
        "G13_vins_tag_xy": end.tag_mean_xy.tolist(),
        "G01_to_G13_vins_delta_xy": delta.tolist(),
        "G01_to_G13_vins_closure_norm_m": float(np.linalg.norm(delta)),
        "map_control_xy": start.group.map_xy.tolist(),
        "fits": {},
    }
    for fit in fits:
        vins = np.vstack((start.tag_mean_xy, end.tag_mean_xy))
        predicted = fit.scale * (fit.rotation @ vins.T).T + fit.translation
        residuals = predicted - start.group.map_xy
        result["fits"][fit.name] = {
            "G01_predicted_map_xy": predicted[0].tolist(),
            "G13_predicted_map_xy": predicted[1].tolist(),
            "G01_map_residual_xy": residuals[0].tolist(),
            "G13_map_residual_xy": residuals[1].tolist(),
            "G01_map_error_m": float(np.linalg.norm(residuals[0])),
            "G13_map_error_m": float(np.linalg.norm(residuals[1])),
            "predicted_map_closure_norm_m": float(np.linalg.norm(predicted[1] - predicted[0])),
        }
    return result


def write_segment_csv(path: Path, observations: Dict[int, SegmentObservation]) -> None:
    fields = [
        "segment_id", "sample_count", "requested_start_timestamp",
        "requested_end_timestamp", "actual_first_timestamp", "actual_last_timestamp",
        "tag_vins_mean_x", "tag_vins_mean_y", "tag_vins_std_x", "tag_vins_std_y",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for segment_id in sorted(observations):
            item = observations[segment_id]
            writer.writerow({
                "segment_id": segment_id,
                "sample_count": item.sample_count,
                "requested_start_timestamp": item.requested_start_timestamp,
                "requested_end_timestamp": item.requested_end_timestamp,
                "actual_first_timestamp": item.actual_first_timestamp,
                "actual_last_timestamp": item.actual_last_timestamp,
                "tag_vins_mean_x": float(np.mean(item.tag_samples_xy[:, 0])),
                "tag_vins_mean_y": float(np.mean(item.tag_samples_xy[:, 1])),
                "tag_vins_std_x": float(np.std(item.tag_samples_xy[:, 0])),
                "tag_vins_std_y": float(np.std(item.tag_samples_xy[:, 1])),
            })


def write_group_csv(path: Path, observations: Sequence[GroupObservation]) -> None:
    fields = [
        "group_id", "segment_ids", "sample_count", "first_timestamp", "last_timestamp",
        "tag_vins_x", "tag_vins_y", "tag_vins_std_x", "tag_vins_std_y",
        "map_x", "map_y",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in observations:
            writer.writerow({
                "group_id": item.group.group_id,
                "segment_ids": ";".join(map(str, item.group.segment_ids)),
                "sample_count": item.sample_count,
                "first_timestamp": item.first_timestamp,
                "last_timestamp": item.last_timestamp,
                "tag_vins_x": item.tag_mean_xy[0],
                "tag_vins_y": item.tag_mean_xy[1],
                "tag_vins_std_x": item.tag_std_xy[0],
                "tag_vins_std_y": item.tag_std_xy[1],
                "map_x": item.group.map_xy[0],
                "map_y": item.group.map_xy[1],
            })


def write_residual_csv(path: Path, observations: Sequence[GroupObservation],
                       fits: Sequence[FitResult]) -> None:
    fields = [
        "fit_name", "group_id", "segment_ids", "center_timestamp",
        "tag_vins_x", "tag_vins_y", "map_x", "map_y",
        "predicted_map_x", "predicted_map_y", "residual_x", "residual_y",
        "error_norm_m",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for fit in fits:
            for index, item in enumerate(observations):
                writer.writerow({
                    "fit_name": fit.name,
                    "group_id": item.group.group_id,
                    "segment_ids": ";".join(map(str, item.group.segment_ids)),
                    "center_timestamp": (item.first_timestamp + item.last_timestamp) // 2,
                    "tag_vins_x": item.tag_mean_xy[0],
                    "tag_vins_y": item.tag_mean_xy[1],
                    "map_x": item.group.map_xy[0],
                    "map_y": item.group.map_xy[1],
                    "predicted_map_x": fit.predicted[index, 0],
                    "predicted_map_y": fit.predicted[index, 1],
                    "residual_x": fit.residuals[index, 0],
                    "residual_y": fit.residuals[index, 1],
                    "error_norm_m": fit.errors[index],
                })


def write_fit_csv(path: Path, se2: FitResult, sim2: FitResult) -> None:
    rows: List[Dict[str, object]] = []
    improvement = error_statistics(se2.errors)["rmse_m"] - error_statistics(sim2.errors)["rmse_m"]
    for fit in (se2, sim2):
        summary = fit_summary(fit)
        rows.append({
            "fit_name": fit.name,
            "scale_map_per_vins": fit.scale,
            "yaw_map_vins_deg": summary["yaw_map_vins_deg"],
            "r00": fit.rotation[0, 0], "r01": fit.rotation[0, 1],
            "r10": fit.rotation[1, 0], "r11": fit.rotation[1, 1],
            "translation_x": fit.translation[0], "translation_y": fit.translation[1],
            "rotation_determinant": summary["rotation_determinant"],
            "centered_input_rank": fit.input_rank,
            "singular_value_1": fit.input_singular_values[0],
            "singular_value_2": fit.input_singular_values[1],
            **error_statistics(fit.errors),
            "se2_minus_sim2_rmse_improvement_m": improvement,
        })
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_sim2_yaml(path: Path, trajectory_label: str, trajectory_path: Path,
                    stops_path: Path, controls_path: Path, lever: np.ndarray,
                    sim2: FitResult, closure: Dict[str, object]) -> None:
    payload = {
        "trajectory_label": trajectory_label,
        "trajectory": str(trajectory_path),
        "stops": str(stops_path),
        "control_points": str(controls_path),
        "transform_direction": "map_from_vins",
        "transform_equation": (
            "map_xy = scale_map_per_vins * R_map_vins * vins_xy + t_map_vins"
        ),
        "point_definition": "uwb_tag_antenna_ground_projection",
        "P_UWB_IMU": lever.tolist(),
        "fit_weighting": "13 control visits equally weighted",
        "scale_map_per_vins": sim2.scale,
        "yaw_map_vins_deg": math.degrees(
            math.atan2(sim2.rotation[1, 0], sim2.rotation[0, 0])
        ),
        "R_map_vins": sim2.rotation.tolist(),
        "t_map_vins": sim2.translation.tolist(),
        "rotation_determinant": float(np.linalg.det(sim2.rotation)),
        "centered_input_rank": sim2.input_rank,
        "fit_error_statistics": error_statistics(sim2.errors),
        "closure_diagnostic": closure,
    }
    with path.open("w") as stream:
        yaml.safe_dump(payload, stream, sort_keys=False)


def plot_controls(path: Path, label: str, observations: Sequence[GroupObservation],
                  fits: Sequence[FitResult]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(15, 7))
    map_points = np.asarray([item.group.map_xy for item in observations])
    for axis, fit in zip(axes, fits):
        axis.scatter(map_points[:, 0], map_points[:, 1], marker="x", s=70,
                     color="black", label="measured map controls", zorder=4)
        axis.scatter(fit.predicted[:, 0], fit.predicted[:, 1], marker="o", s=40,
                     color="tab:blue", label=f"{fit.name} predictions", zorder=3)
        for index, item in enumerate(observations):
            axis.plot([map_points[index, 0], fit.predicted[index, 0]],
                      [map_points[index, 1], fit.predicted[index, 1]],
                      color="tab:red", linewidth=1.0, alpha=0.8)
            axis.annotate(item.group.group_id, fit.predicted[index], fontsize=8,
                          xytext=(3, 3), textcoords="offset points")
        axis.set_title(f"{label}: {fit.name.upper()}")
        axis.set_xlabel("map x (m)")
        axis.set_ylabel("map y (m)")
        axis.grid(True, alpha=0.3)
        axis.legend()
        axis.set_aspect("equal", adjustable="box")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_residual_time(path: Path, label: str,
                       observations: Sequence[GroupObservation],
                       fits: Sequence[FitResult]) -> None:
    centers = np.asarray([
        (item.first_timestamp + item.last_timestamp) * 0.5e-9 for item in observations
    ])
    relative_time = centers - centers[0]
    figure, axis = plt.subplots(figsize=(11, 5))
    for fit, color in zip(fits, ("tab:orange", "tab:blue")):
        axis.plot(relative_time, fit.errors, marker="o", linewidth=1.0,
                  color=color, label=fit.name.upper())
    for index, item in enumerate(observations):
        axis.annotate(item.group.group_id, (relative_time[index], fits[-1].errors[index]),
                      fontsize=8, xytext=(3, 3), textcoords="offset points")
    axis.set_title(f"{label}: control residual versus visit time")
    axis.set_xlabel("time since G01 center (s)")
    axis.set_ylabel("2D residual norm (m)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def process_trajectory(label: str, trajectory_path: Path, trajectory: Trajectory,
                       stops: Dict[int, StopWindow], groups: Sequence[ControlGroup],
                       lever: np.ndarray, output_dir: Path) -> Dict[str, object]:
    control_segment_ids = [value for group in groups for value in group.segment_ids]
    segment_observations = extract_segments(
        trajectory, stops, control_segment_ids, lever
    )
    group_observations = combine_groups(groups, segment_observations)
    se2 = fit_transform(group_observations, "se2")
    sim2 = fit_transform(group_observations, "sim2")
    closure = closure_summary(group_observations, (se2, sim2))
    write_segment_csv(output_dir / f"segment_observations_{label}.csv", segment_observations)
    write_group_csv(output_dir / f"control_group_observations_{label}.csv", group_observations)
    write_residual_csv(
        output_dir / f"control_group_residuals_{label}.csv",
        group_observations, (se2, sim2),
    )
    write_fit_csv(output_dir / f"fit_statistics_{label}.csv", se2, sim2)
    plot_controls(
        output_dir / f"control_points_{label}_map_xy.png", label,
        group_observations, (se2, sim2),
    )
    plot_residual_time(
        output_dir / f"control_residual_vs_time_{label}.png", label,
        group_observations, (se2, sim2),
    )
    return {
        "trajectory": str(trajectory_path),
        "segment_observations": {
            str(segment_id): {
                "sample_count": item.sample_count,
                "requested_start_timestamp": item.requested_start_timestamp,
                "requested_end_timestamp": item.requested_end_timestamp,
                "actual_first_timestamp": item.actual_first_timestamp,
                "actual_last_timestamp": item.actual_last_timestamp,
                "tag_mean_xy": np.mean(item.tag_samples_xy, axis=0).tolist(),
                "tag_std_xy": np.std(item.tag_samples_xy, axis=0).tolist(),
            }
            for segment_id, item in sorted(segment_observations.items())
        },
        "control_groups": [
            {
                "group_id": item.group.group_id,
                "segment_ids": list(item.group.segment_ids),
                "sample_count": item.sample_count,
                "tag_vins_xy": item.tag_mean_xy.tolist(),
                "tag_vins_std_xy": item.tag_std_xy.tolist(),
                "map_xy": item.group.map_xy.tolist(),
                "se2_predicted_map_xy": se2.predicted[index].tolist(),
                "se2_residual_xy": se2.residuals[index].tolist(),
                "se2_error_m": float(se2.errors[index]),
                "sim2_predicted_map_xy": sim2.predicted[index].tolist(),
                "sim2_residual_xy": sim2.residuals[index].tolist(),
                "sim2_error_m": float(sim2.errors[index]),
            }
            for index, item in enumerate(group_observations)
        ],
        "se2": fit_summary(se2),
        "sim2": fit_summary(sim2),
        "se2_minus_sim2_rmse_improvement_m": (
            error_statistics(se2.errors)["rmse_m"] -
            error_statistics(sim2.errors)["rmse_m"]
        ),
        "closure": closure,
        "sim2_fit": sim2,
    }


def main() -> int:
    args = parse_args()
    stops_path = require_file(args.stops, "stops CSV")
    controls_path = require_file(args.control_points, "control-point YAML")
    reference_path = require_file(args.reference_trajectory, "reference trajectory")
    replay_path = require_file(args.replay_trajectory, "replay trajectory")
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise ValueError(f"output directory exists; refusing overwrite: {output_dir}")
    forbidden_reference = "2026_07_24_16_38_14_restore_test"
    if forbidden_reference in str(reference_path) or reference_path.name.endswith("_part.csv"):
        raise ValueError("forbidden reference trajectory path")

    stops = read_stops(stops_path)
    lever, groups, _ = read_controls(controls_path)
    reference = read_trajectory(reference_path)
    replay = read_trajectory(replay_path)

    control_segment_ids = [value for group in groups for value in group.segment_ids]
    validate_segment_coverage(reference, stops, control_segment_ids, "reference")
    validate_segment_coverage(replay, stops, control_segment_ids, "replay")

    output_dir.mkdir(parents=True, exist_ok=False)
    reference_result = process_trajectory(
        "reference", reference_path, reference, stops, groups, lever, output_dir
    )
    replay_result = process_trajectory(
        "replay", replay_path, replay, stops, groups, lever, output_dir
    )
    reference_sim2 = reference_result.pop("sim2_fit")
    replay_sim2 = replay_result.pop("sim2_fit")
    write_sim2_yaml(
        output_dir / "map_from_reference_vins_sim2.yaml", "reference", reference_path,
        stops_path, controls_path, lever, reference_sim2, reference_result["closure"],
    )
    write_sim2_yaml(
        output_dir / "map_from_replay_vins_sim2.yaml", "replay", replay_path,
        stops_path, controls_path, lever, replay_sim2, replay_result["closure"],
    )
    yaw_reference = float(reference_result["sim2"]["yaw_map_vins_deg"])
    yaw_replay = float(replay_result["sim2"]["yaw_map_vins_deg"])
    translation_reference = np.asarray(reference_result["sim2"]["t_map_vins"])
    translation_replay = np.asarray(replay_result["sim2"]["t_map_vins"])
    summary = {
        "inputs": {
            "stops": str(stops_path),
            "control_points": str(controls_path),
            "reference_trajectory": str(reference_path),
            "replay_trajectory": str(replay_path),
        },
        "geometry": {
            "coordinate_frame": "map",
            "coordinate_dimension": "xy",
            "point_definition": "uwb_tag_antenna_ground_projection",
            "P_UWB_IMU": lever.tolist(),
            "transform_equation": (
                "map_xy = scale_map_per_vins * R_map_vins * vins_xy + t_map_vins"
            ),
            "group_weighting": "G01 through G13 equally weighted",
            "residual_filtering": "none",
        },
        "reference": reference_result,
        "replay": replay_result,
        "cross_comparison": {
            "scale_reference_minus_replay": (
                float(reference_result["sim2"]["scale_map_per_vins"]) -
                float(replay_result["sim2"]["scale_map_per_vins"])
            ),
            "yaw_reference_minus_replay_deg": yaw_reference - yaw_replay,
            "translation_reference_minus_replay": (
                translation_reference - translation_replay
            ).tolist(),
            "translation_difference_norm_m": float(np.linalg.norm(
                translation_reference - translation_replay
            )),
        },
        "interpretation": (
            "Residuals after a fixed all-control Sim(2) include time-varying no-loop "
            "trajectory error; no control visit was removed or downweighted."
        ),
    }
    with (output_dir / "stop_control_alignment_summary.yaml").open("w") as stream:
        yaml.safe_dump(summary, stream, sort_keys=False)

    print(f"Stops: {stops_path}")
    print(f"Control points: {controls_path}")
    print(f"Reference trajectory: {reference_path}")
    print(f"Replay trajectory: {replay_path}")
    print(f"Output directory: {output_dir}")
    for label, result in (("reference", reference_result), ("replay", replay_result)):
        print(f"{label} segment observations:")
        for segment_id, observation in result["segment_observations"].items():
            print(f"  S{int(segment_id):02d}: {observation}")
        print(f"{label} SE(2): {result['se2']}")
        print(f"{label} Sim(2): {result['sim2']}")
        print(f"{label} control residuals:")
        for group in result["control_groups"]:
            print(f"  {group}")
        print(f"{label} closure: {result['closure']}")
    print(f"Cross comparison: {summary['cross_comparison']}")
    print("Generated files:")
    for path in sorted(output_dir.iterdir()):
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
