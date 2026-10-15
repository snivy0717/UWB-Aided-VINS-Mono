#!/usr/bin/env python3
"""Compare complete VINS no-loop replays without map or UWB assumptions."""

import argparse
import csv
import hashlib
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


FIELDS = (
    "timestamp_ns", "Px", "Py", "Pz", "Qw", "Qx", "Qy", "Qz",
    "Vx", "Vy", "Vz",
)
EVENTS = ("Initialization finish!", "failure detection!", "system reboot!")
RPE_HORIZONS_S = (0.1, 1.0, 5.0)


@dataclass
class Trajectory:
    label: str
    path: Path
    sha256: str
    timestamps: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray
    rotations: np.ndarray
    velocities: np.ndarray
    line_indices: np.ndarray
    diagnostics: Dict[str, object]
    large_gaps: List[Dict[str, object]]


@dataclass
class Segment:
    segment_id: int
    begin: int
    end: int


@dataclass
class AlignmentFit:
    scope: str
    segment_id: Optional[int]
    model: str
    count: int
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    source_rank: int
    source_singular_values: np.ndarray
    target_rank: int
    target_singular_values: np.ndarray
    position_errors: np.ndarray
    orientation_errors_deg: np.ndarray
    velocity_errors: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare two complete VINS no-loop trajectories by exact timestamp_ns, "
            "including SE(3), Sim(3), and relative-pose consistency diagnostics."
        )
    )
    parser.add_argument("--reference-trajectory", required=True, type=Path)
    parser.add_argument("--replay-trajectory", required=True, type=Path)
    parser.add_argument("--runtime-log", required=True, type=Path)
    parser.add_argument("--previous-summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def require_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"{label} does not exist at the specified path: {resolved}")
    return resolved


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stats(values: Sequence[float], rmse: bool = False) -> Dict[str, float]:
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("statistics require a nonempty finite array")
    result = {
        "count": int(array.size),
        "minimum": float(np.min(array)),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "maximum": float(np.max(array)),
    }
    if rmse:
        result["rmse"] = float(math.sqrt(np.mean(np.square(array))))
    return result


def quaternion_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(quaternion))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("quaternion must have a finite nonzero norm")
    w, x, y, z = quaternion / norm
    return np.asarray([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),
         2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z),
         2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w),
         1.0 - 2.0 * (x * x + y * y)],
    ], dtype=float)


def rotation_angle_deg(rotation: np.ndarray) -> float:
    cosine = float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def batch_rotation_difference_deg(reference: np.ndarray, replay: np.ndarray) -> np.ndarray:
    return np.asarray([
        rotation_angle_deg(reference[index].T @ replay[index])
        for index in range(reference.shape[0])
    ])


def rotation_to_zyx_deg(rotation: np.ndarray) -> Tuple[float, float, float]:
    pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
    if abs(math.cos(pitch)) > 1e-12:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = 0.0
        yaw = math.atan2(-rotation[0, 1], rotation[1, 1])
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def read_trajectory(path: Path, label: str) -> Trajectory:
    raw_lines = 0
    empty_lines = 0
    mismatch_lines = 0
    malformed_lines = 0
    trailing_empty_lines = 0
    field_counts: Dict[int, int] = {}
    timestamps: List[int] = []
    positions: List[List[float]] = []
    quaternions: List[List[float]] = []
    velocities: List[List[float]] = []
    source_lines: List[int] = []
    nonfinite_position = 0
    nonfinite_quaternion = 0
    nonfinite_velocity = 0

    with path.open("r", newline="") as stream:
        for source_line, row in enumerate(csv.reader(stream), start=1):
            raw_lines += 1
            field_counts[len(row)] = field_counts.get(len(row), 0) + 1
            if not row or all(not value.strip() for value in row):
                empty_lines += 1
                continue
            values = list(row)
            if values and not values[-1].strip():
                values.pop()
                trailing_empty_lines += 1
            if len(values) != len(FIELDS):
                mismatch_lines += 1
                continue
            if re.fullmatch(r"[+-]?\d+", values[0].strip()) is None:
                malformed_lines += 1
                continue
            try:
                timestamp = int(values[0].strip())
                numbers = np.asarray([float(value.strip()) for value in values[1:]], dtype=float)
            except ValueError:
                malformed_lines += 1
                continue
            position = numbers[0:3]
            quaternion = numbers[3:7]
            velocity = numbers[7:10]
            nonfinite_position += int(not np.all(np.isfinite(position)))
            nonfinite_quaternion += int(not np.all(np.isfinite(quaternion)))
            nonfinite_velocity += int(not np.all(np.isfinite(velocity)))
            timestamps.append(timestamp)
            positions.append(position.tolist())
            quaternions.append(quaternion.tolist())
            velocities.append(velocity.tolist())
            source_lines.append(source_line)

    if not timestamps:
        raise ValueError(f"no trajectory rows parsed from {path}")
    timestamp_array = np.asarray(timestamps, dtype=np.int64)
    position_array = np.asarray(positions, dtype=float)
    quaternion_array = np.asarray(quaternions, dtype=float)
    velocity_array = np.asarray(velocities, dtype=float)
    intervals_s = np.diff(timestamp_array).astype(float) * 1e-9
    unique_count = int(np.unique(timestamp_array).size)
    quaternion_norms = np.linalg.norm(quaternion_array, axis=1)
    if (nonfinite_position or nonfinite_quaternion or nonfinite_velocity or
            np.any(~np.isfinite(quaternion_norms)) or np.any(quaternion_norms <= 0.0)):
        raise ValueError(f"nonfinite data or zero quaternion prevents comparison: {path}")
    if unique_count != len(timestamp_array):
        raise ValueError(f"duplicate timestamp_ns makes exact matching ambiguous: {path}")
    reverse_count = int(np.count_nonzero(intervals_s < 0.0))
    if reverse_count:
        raise ValueError(f"out-of-order timestamp_ns prevents comparison: {path}")
    rotations = np.asarray([quaternion_to_rotation(value) for value in quaternion_array])
    interval_summary = stats(intervals_s)
    large_gap_threshold_s = 2.0 * float(np.median(intervals_s))
    large_gaps: List[Dict[str, object]] = []
    for interval_index in np.flatnonzero(intervals_s > large_gap_threshold_s):
        pose_jump = position_array[interval_index + 1] - position_array[interval_index]
        attitude_jump = rotation_angle_deg(
            rotations[interval_index].T @ rotations[interval_index + 1]
        )
        large_gaps.append({
            "trajectory": label,
            "before_row_index": int(source_lines[interval_index]),
            "after_row_index": int(source_lines[interval_index + 1]),
            "before_timestamp_ns": int(timestamp_array[interval_index]),
            "after_timestamp_ns": int(timestamp_array[interval_index + 1]),
            "gap_s": float(intervals_s[interval_index]),
            "position_jump_x_m": float(pose_jump[0]),
            "position_jump_y_m": float(pose_jump[1]),
            "position_jump_z_m": float(pose_jump[2]),
            "position_jump_norm_m": float(np.linalg.norm(pose_jump)),
            "orientation_jump_deg": attitude_jump,
        })
    diagnostics: Dict[str, object] = {
        "label": label,
        "absolute_path": str(path),
        "file_size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "is_named_full_no_loop_file": path.name == "vins_result_no_loop.csv",
        "raw_line_count": raw_lines,
        "parsed_line_count": len(timestamps),
        "empty_line_count": empty_lines,
        "column_mismatch_line_count": mismatch_lines,
        "malformed_numeric_line_count": malformed_lines,
        "column_count_distribution": {
            str(key): field_counts[key] for key in sorted(field_counts)
        },
        "trailing_empty_field_line_count": trailing_empty_lines,
        "first_timestamp_ns": int(timestamp_array[0]),
        "last_timestamp_ns": int(timestamp_array[-1]),
        "duration_s": float((timestamp_array[-1] - timestamp_array[0]) * 1e-9),
        "interval_minimum_s": interval_summary["minimum"],
        "interval_median_s": interval_summary["median"],
        "interval_p95_s": interval_summary["p95"],
        "interval_maximum_s": interval_summary["maximum"],
        "large_gap_definition": "adjacent interval > 2 * this file's median interval",
        "large_gap_threshold_s": large_gap_threshold_s,
        "large_gap_count": len(large_gaps),
        "duplicate_timestamp_count": len(timestamp_array) - unique_count,
        "out_of_order_timestamp_count": reverse_count,
        "nonfinite_position_count": nonfinite_position,
        "nonfinite_quaternion_count": nonfinite_quaternion,
        "nonfinite_velocity_count": nonfinite_velocity,
        "quaternion_order": "Qw,Qx,Qy,Qz",
        "quaternion_norm_minimum": float(np.min(quaternion_norms)),
        "quaternion_norm_median": float(np.median(quaternion_norms)),
        "quaternion_norm_maximum": float(np.max(quaternion_norms)),
    }
    return Trajectory(
        label=label, path=path, sha256=diagnostics["sha256"],
        timestamps=timestamp_array, positions=position_array,
        quaternions=quaternion_array, rotations=rotations,
        velocities=velocity_array, line_indices=np.asarray(source_lines, dtype=np.int64),
        diagnostics=diagnostics, large_gaps=large_gaps,
    )


def exact_join(reference: Trajectory, replay: Trajectory) -> Tuple[np.ndarray, np.ndarray]:
    replay_by_timestamp = {int(value): index for index, value in enumerate(replay.timestamps)}
    reference_indices: List[int] = []
    replay_indices: List[int] = []
    for reference_index, timestamp in enumerate(reference.timestamps):
        replay_index = replay_by_timestamp.get(int(timestamp))
        if replay_index is not None:
            reference_indices.append(reference_index)
            replay_indices.append(replay_index)
    return np.asarray(reference_indices, dtype=np.int64), np.asarray(replay_indices, dtype=np.int64)


def segment_matches(reference: Trajectory, replay: Trajectory,
                    reference_indices: np.ndarray, replay_indices: np.ndarray) -> Tuple[List[Segment], float]:
    if reference_indices.size == 0:
        return [], math.nan
    reference_median = float(reference.diagnostics["interval_median_s"])
    replay_median = float(replay.diagnostics["interval_median_s"])
    gap_threshold_s = 2.0 * max(reference_median, replay_median)
    timestamps = reference.timestamps[reference_indices]
    starts = [0]
    for index in range(1, reference_indices.size):
        timestamp_gap_s = float((timestamps[index] - timestamps[index - 1]) * 1e-9)
        if (reference_indices[index] != reference_indices[index - 1] + 1 or
                replay_indices[index] != replay_indices[index - 1] + 1 or
                timestamp_gap_s > gap_threshold_s):
            starts.append(index)
    starts.append(int(reference_indices.size))
    return ([Segment(index + 1, starts[index], starts[index + 1])
             for index in range(len(starts) - 1)], gap_threshold_s)


def centered_geometry(points: np.ndarray) -> Tuple[int, np.ndarray]:
    centered = points - np.mean(points, axis=0)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    return int(np.linalg.matrix_rank(centered)), singular_values


def fit_alignment(source_positions: np.ndarray, target_positions: np.ndarray,
                  source_rotations: np.ndarray, target_rotations: np.ndarray,
                  source_velocities: np.ndarray, target_velocities: np.ndarray,
                  scope: str, segment_id: Optional[int], model: str) -> AlignmentFit:
    if source_positions.shape[0] < 3:
        raise ValueError("at least three points are required")
    source_rank, source_singular_values = centered_geometry(source_positions)
    target_rank, target_singular_values = centered_geometry(target_positions)
    if source_rank < 2 or target_rank < 2:
        raise ValueError(
            f"degenerate 3D geometry: source rank {source_rank}, target rank {target_rank}"
        )
    source_mean = np.mean(source_positions, axis=0)
    target_mean = np.mean(target_positions, axis=0)
    source_centered = source_positions - source_mean
    target_centered = target_positions - target_mean
    covariance = target_centered.T @ source_centered / source_positions.shape[0]
    u_matrix, singular_values, vt_matrix = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u_matrix @ vt_matrix) < 0.0:
        correction[-1, -1] = -1.0
    rotation = u_matrix @ correction @ vt_matrix
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-9):
        raise ValueError("alignment rotation does not have determinant +1")
    if model == "SE3":
        scale = 1.0
    elif model == "Sim3":
        variance = float(np.mean(np.sum(np.square(source_centered), axis=1)))
        scale = float(np.sum(singular_values * np.diag(correction)) / variance)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("Sim(3) scale is not finite and positive")
    else:
        raise ValueError(f"unknown model {model}")
    translation = target_mean - scale * rotation @ source_mean
    aligned_positions = scale * (rotation @ source_positions.T).T + translation
    aligned_rotations = np.einsum("ij,njk->nik", rotation, source_rotations)
    aligned_velocities = scale * (rotation @ source_velocities.T).T
    return AlignmentFit(
        scope=scope, segment_id=segment_id, model=model,
        count=source_positions.shape[0], scale=scale, rotation=rotation,
        translation=translation, source_rank=source_rank,
        source_singular_values=source_singular_values,
        target_rank=target_rank, target_singular_values=target_singular_values,
        position_errors=np.linalg.norm(aligned_positions - target_positions, axis=1),
        orientation_errors_deg=batch_rotation_difference_deg(target_rotations, aligned_rotations),
        velocity_errors=np.linalg.norm(aligned_velocities - target_velocities, axis=1),
    )


def apply_alignment(points: np.ndarray, fit: AlignmentFit) -> np.ndarray:
    return fit.scale * (fit.rotation @ points.T).T + fit.translation


def fit_row(fit: AlignmentFit) -> Dict[str, object]:
    yaw_deg, pitch_deg, roll_deg = rotation_to_zyx_deg(fit.rotation)
    position = stats(fit.position_errors, rmse=True)
    orientation = stats(fit.orientation_errors_deg, rmse=True)
    velocity = stats(fit.velocity_errors, rmse=True)
    row: Dict[str, object] = {
        "scope": fit.scope,
        "segment_id": "" if fit.segment_id is None else fit.segment_id,
        "model": fit.model,
        "count": fit.count,
        "scale": fit.scale,
        "yaw_deg": yaw_deg,
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "translation_x_m": float(fit.translation[0]),
        "translation_y_m": float(fit.translation[1]),
        "translation_z_m": float(fit.translation[2]),
        "rotation_determinant": float(np.linalg.det(fit.rotation)),
        "source_centered_rank": fit.source_rank,
        "target_centered_rank": fit.target_rank,
    }
    for row_index in range(3):
        for column_index in range(3):
            row[f"r{row_index}{column_index}"] = float(fit.rotation[row_index, column_index])
    for index in range(3):
        row[f"source_singular_value_{index + 1}"] = float(fit.source_singular_values[index])
        row[f"target_singular_value_{index + 1}"] = float(fit.target_singular_values[index])
    for prefix, values in (("position_error_m", position),
                           ("orientation_error_deg", orientation),
                           ("velocity_error_mps", velocity)):
        for key, value in values.items():
            row[f"{prefix}_{key}"] = value
    return row


def extract_log_events(path: Path, radius: int = 5) -> Dict[str, object]:
    # Split only on physical LF bytes so line numbers agree with grep -n even when
    # concurrent processes leave carriage returns inside a physical log line.
    raw_lines = path.read_bytes().split(b"\n")
    lines = [line.decode("utf-8", errors="replace") for line in raw_lines]
    counts = {event: 0 for event in EVENTS}
    records: List[Dict[str, object]] = []
    for line_index, line in enumerate(lines):
        for event in EVENTS:
            if event in line:
                counts[event] += 1
                first = max(0, line_index - radius)
                last = min(len(lines), line_index + radius + 1)
                records.append({
                    "event": event,
                    "physical_log_line": line_index + 1,
                    "raw_line": line,
                    "context_first_physical_line": first + 1,
                    "context": lines[first:last],
                    "direct_time_information": (
                        "ROS log timestamp present; no exact VINS timestamp_ns field on event line"
                    ),
                })
    return {
        "path": str(path),
        "counts": counts,
        "events": records,
        "exact_trajectory_timestamp_mapping_possible": False,
        "reason": (
            "The event lines do not contain a VINS header timestamp_ns. Nearby output is "
            "not used to infer an exact trajectory row."
        ),
    }


def find_rpe_pairs(timestamps: np.ndarray, segment: Segment, horizon_s: float,
                   tolerance_s: float) -> List[Tuple[int, int, float]]:
    result: List[Tuple[int, int, float]] = []
    segment_timestamps = timestamps[segment.begin:segment.end]
    horizon_ns = int(round(horizon_s * 1e9))
    for local_start, timestamp in enumerate(segment_timestamps):
        target = int(timestamp) + horizon_ns
        insertion = int(np.searchsorted(segment_timestamps, target))
        candidates = []
        if insertion < segment_timestamps.size:
            candidates.append(insertion)
        if insertion > local_start + 1:
            candidates.append(insertion - 1)
        candidates = [candidate for candidate in candidates if candidate > local_start]
        if not candidates:
            continue
        local_end = min(candidates, key=lambda candidate: abs(int(segment_timestamps[candidate]) - target))
        actual_s = float((segment_timestamps[local_end] - timestamp) * 1e-9)
        if abs(actual_s - horizon_s) <= tolerance_s:
            result.append((segment.begin + local_start, segment.begin + local_end, actual_s))
    return result


def relative_pose_records(timestamps: np.ndarray, segments: Sequence[Segment],
                          reference_positions: np.ndarray, replay_positions: np.ndarray,
                          reference_rotations: np.ndarray, replay_rotations: np.ndarray,
                          tolerance_s: float) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    records: List[Dict[str, object]] = []
    summaries: Dict[str, object] = {}
    for horizon_s in RPE_HORIZONS_S:
        horizon_records: List[Dict[str, object]] = []
        for segment in segments:
            for begin, end, actual_s in find_rpe_pairs(
                    timestamps, segment, horizon_s, tolerance_s):
                reference_relative_translation = (
                    reference_rotations[begin].T @
                    (reference_positions[end] - reference_positions[begin])
                )
                replay_relative_translation = (
                    replay_rotations[begin].T @
                    (replay_positions[end] - replay_positions[begin])
                )
                reference_relative_rotation = reference_rotations[begin].T @ reference_rotations[end]
                replay_relative_rotation = replay_rotations[begin].T @ replay_rotations[end]
                translation_error = float(np.linalg.norm(
                    replay_relative_translation - reference_relative_translation
                ))
                rotation_error = rotation_angle_deg(
                    reference_relative_rotation.T @ replay_relative_rotation
                )
                record = {
                    "requested_horizon_s": horizon_s,
                    "actual_horizon_s": actual_s,
                    "segment_id": segment.segment_id,
                    "start_timestamp_ns": int(timestamps[begin]),
                    "end_timestamp_ns": int(timestamps[end]),
                    "relative_translation_error_m": translation_error,
                    "relative_rotation_error_deg": rotation_error,
                }
                records.append(record)
                horizon_records.append(record)
        if not horizon_records:
            summaries[str(horizon_s)] = {"count": 0}
            continue
        summaries[str(horizon_s)] = {
            "pairing": {
                "method": "nearest timestamp to requested horizon within same common segment",
                "maximum_allowed_horizon_deviation_s": tolerance_s,
                "actual_horizon_s": stats([item["actual_horizon_s"] for item in horizon_records]),
            },
            "relative_translation_error_m": stats(
                [item["relative_translation_error_m"] for item in horizon_records], rmse=True
            ),
            "relative_rotation_error_deg": stats(
                [item["relative_rotation_error_deg"] for item in horizon_records], rmse=True
            ),
        }
    return records, summaries


def write_integrity_csv(path: Path, trajectories: Sequence[Trajectory]) -> None:
    fields = [
        "trajectory", "record_type", "metric", "value", "before_row_index",
        "after_row_index", "before_timestamp_ns", "after_timestamp_ns", "gap_s",
        "position_jump_x_m", "position_jump_y_m", "position_jump_z_m",
        "position_jump_norm_m", "orientation_jump_deg",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for trajectory in trajectories:
            for metric, value in trajectory.diagnostics.items():
                writer.writerow({
                    "trajectory": trajectory.label, "record_type": "summary",
                    "metric": metric, "value": yaml.safe_dump(value, default_flow_style=True).strip(),
                })
            for gap in trajectory.large_gaps:
                row = {"trajectory": trajectory.label, "record_type": "large_gap",
                       "metric": "adjacent_timestamp_gap", "value": ""}
                row.update({key: value for key, value in gap.items() if key in fields})
                writer.writerow(row)


def write_metric_statistics(path: Path,
                            scopes: Iterable[Tuple[str, Optional[int], np.ndarray]],
                            metrics: Sequence[Tuple[str, np.ndarray]]) -> None:
    fieldnames = [
        "scope", "segment_id", "metric", "count", "minimum", "mean", "std",
        "median", "p90", "p95", "p99", "maximum", "rmse",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for scope, segment_id, indices in scopes:
            for metric, values in metrics:
                row: Dict[str, object] = {
                    "scope": scope, "segment_id": "" if segment_id is None else segment_id,
                    "metric": metric,
                }
                row.update(stats(values[indices], rmse=True))
                writer.writerow(row)


def yaml_value(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): yaml_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [yaml_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def plot_xy(path: Path, series: Sequence[Tuple[np.ndarray, str, str]], title: str) -> None:
    figure, axis = plt.subplots(figsize=(10, 8))
    for points, label, color in series:
        axis.plot(points[:, 0], points[:, 1], linewidth=0.9, label=label, color=color)
    axis.set_title(title)
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    axis.set_aspect("equal", adjustable="box")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_series(path: Path, times_s: np.ndarray,
                series: Sequence[Tuple[np.ndarray, str, str]], title: str,
                ylabel: str) -> None:
    figure, axis = plt.subplots(figsize=(12, 5))
    for values, label, color in series:
        axis.plot(times_s, values, linewidth=0.85, label=label, color=color)
    axis.set_title(title)
    axis.set_xlabel("time since first exact match (s)")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    args = parse_args()
    reference_path = require_file(args.reference_trajectory, "reference trajectory")
    replay_path = require_file(args.replay_trajectory, "replay trajectory")
    runtime_log_path = require_file(args.runtime_log, "replay runtime log")
    previous_summary_path = require_file(args.previous_summary, "previous comparison summary")
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise ValueError(f"output directory exists; refusing overwrite: {output_dir}")
    if reference_path.name != "vins_result_no_loop.csv":
        raise ValueError(
            "reference must be the explicitly specified full vins_result_no_loop.csv, not a part file"
        )

    reference = read_trajectory(reference_path, "reference")
    replay = read_trajectory(replay_path, "replay")
    with previous_summary_path.open("r") as stream:
        previous_summary = yaml.safe_load(stream)
    if not isinstance(previous_summary, dict):
        raise ValueError("previous comparison summary root is not a YAML mapping")
    log_events = extract_log_events(runtime_log_path)

    reference_indices, replay_indices = exact_join(reference, replay)
    if reference_indices.size < 3:
        raise ValueError("fewer than three exact timestamp_ns matches")
    segments, segment_gap_threshold_s = segment_matches(
        reference, replay, reference_indices, replay_indices
    )
    timestamps = reference.timestamps[reference_indices]
    reference_positions = reference.positions[reference_indices]
    replay_positions = replay.positions[replay_indices]
    reference_rotations = reference.rotations[reference_indices]
    replay_rotations = replay.rotations[replay_indices]
    reference_velocities = reference.velocities[reference_indices]
    replay_velocities = replay.velocities[replay_indices]

    position_delta = replay_positions - reference_positions
    direct_xy = np.linalg.norm(position_delta[:, :2], axis=1)
    direct_xyz = np.linalg.norm(position_delta, axis=1)
    direct_orientation = batch_rotation_difference_deg(reference_rotations, replay_rotations)
    direct_velocity = np.linalg.norm(replay_velocities - reference_velocities, axis=1)
    all_indices = np.arange(timestamps.size, dtype=np.int64)
    scopes: List[Tuple[str, Optional[int], np.ndarray]] = [("overall", None, all_indices)]
    for segment in segments:
        scopes.append((
            f"segment_{segment.segment_id}", segment.segment_id,
            np.arange(segment.begin, segment.end, dtype=np.int64),
        ))

    fits: List[AlignmentFit] = []
    fit_failures: List[Dict[str, object]] = []
    global_fits: Dict[str, AlignmentFit] = {}
    for scope, segment_id, indices in scopes:
        if indices.size < 3:
            fit_failures.append({
                "scope": scope, "segment_id": segment_id,
                "reason": "fewer than three exact timestamp matches",
            })
            continue
        for model in ("SE3", "Sim3"):
            try:
                fit = fit_alignment(
                    replay_positions[indices], reference_positions[indices],
                    replay_rotations[indices], reference_rotations[indices],
                    replay_velocities[indices], reference_velocities[indices],
                    scope, segment_id, model,
                )
            except ValueError as error:
                fit_failures.append({
                    "scope": scope, "segment_id": segment_id,
                    "model": model, "reason": str(error),
                })
                continue
            fits.append(fit)
            if scope == "overall":
                global_fits[model] = fit
    if "SE3" not in global_fits or "Sim3" not in global_fits:
        raise ValueError("global SE(3) or Sim(3) fit failed")

    rpe_tolerance_s = 0.5 * max(
        float(reference.diagnostics["interval_median_s"]),
        float(replay.diagnostics["interval_median_s"]),
    )
    rpe_records, rpe_summary = relative_pose_records(
        timestamps, segments, reference_positions, replay_positions,
        reference_rotations, replay_rotations, rpe_tolerance_s,
    )

    reference_set = set(map(int, reference.timestamps))
    replay_set = set(map(int, replay.timestamps))
    matching = {
        "matching_method": "exact integer timestamp_ns inner join",
        "reference_unique_timestamp_count": len(reference_set),
        "replay_unique_timestamp_count": len(replay_set),
        "exact_match_count": int(timestamps.size),
        "exact_match_fraction_of_reference": float(timestamps.size / len(reference_set)),
        "exact_match_fraction_of_replay": float(timestamps.size / len(replay_set)),
        "reference_only_timestamp_count": len(reference_set - replay_set),
        "replay_only_timestamp_count": len(replay_set - reference_set),
        "matched_first_timestamp_ns": int(timestamps[0]),
        "matched_last_timestamp_ns": int(timestamps[-1]),
        "matched_duration_s": float((timestamps[-1] - timestamps[0]) * 1e-9),
        "common_segment_definition": (
            "both raw row indices increment by one and timestamp gap does not exceed "
            "2 * max(reference median interval, replay median interval)"
        ),
        "common_segment_gap_threshold_s": segment_gap_threshold_s,
        "common_segment_count": len(segments),
    }

    segment_rows: List[Dict[str, object]] = []
    for index, segment in enumerate(segments):
        begin = segment.begin
        end = segment.end - 1
        previous = segments[index - 1] if index else None
        following = segments[index + 1] if index + 1 < len(segments) else None
        segment_rows.append({
            "segment_id": segment.segment_id,
            "exact_match_count": segment.end - segment.begin,
            "start_timestamp_ns": int(timestamps[begin]),
            "end_timestamp_ns": int(timestamps[end]),
            "duration_s": float((timestamps[end] - timestamps[begin]) * 1e-9),
            "reference_start_row_index": int(reference.line_indices[reference_indices[begin]]),
            "reference_end_row_index": int(reference.line_indices[reference_indices[end]]),
            "replay_start_row_index": int(replay.line_indices[replay_indices[begin]]),
            "replay_end_row_index": int(replay.line_indices[replay_indices[end]]),
            "previous_timestamp_jump_s": "" if previous is None else float(
                (timestamps[begin] - timestamps[previous.end - 1]) * 1e-9
            ),
            "next_timestamp_jump_s": "" if following is None else float(
                (timestamps[following.begin] - timestamps[end]) * 1e-9
            ),
        })

    previous_reference_path = str(previous_summary.get("reference_integrity", {}).get("path", ""))
    previous_replay_path = str(previous_summary.get("replay_integrity", {}).get("path", ""))
    previous_matching = previous_summary.get("timestamp_matching", {})
    previous_segments = previous_summary.get("segments", [])
    previous_start_offset_s = None
    try:
        previous_start_offset_s = float(
            (int(previous_summary["reference_integrity"]["start_timestamp_ns"]) -
             int(previous_summary["replay_integrity"]["start_timestamp_ns"])) * 1e-9
        )
    except (KeyError, TypeError, ValueError):
        pass
    previous_check = {
        "summary_path": str(previous_summary_path),
        "previous_reference_path": previous_reference_path,
        "previous_replay_path": previous_replay_path,
        "previous_reference_was_full_no_loop": Path(previous_reference_path).name == "vins_result_no_loop.csv",
        "previous_reference_was_part_file": Path(previous_reference_path).name == "vins_result_no_loop_part.csv",
        "previous_reference_start_minus_replay_start_s": previous_start_offset_s,
        "previous_exact_match_count": previous_matching.get("exact_matched_count"),
        "previous_segment_count": len(previous_segments),
        "new_segment_count": len(segments),
        "evidence_about_previous_segments": (
            "The previous start truncation excluded early replay timestamps. Its internal "
            "segment boundary also had a 7.518245 s replay gap and 74 reference-only "
            "timestamps, so that boundary was not caused solely by the part-file start."
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    write_integrity_csv(output_dir / "full_no_loop_input_integrity.csv", (reference, replay))
    with (output_dir / "full_no_loop_timestamp_matching.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "value"))
        writer.writerows(matching.items())
    with (output_dir / "full_no_loop_segments.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(segment_rows[0].keys()))
        writer.writeheader()
        writer.writerows(segment_rows)
    write_metric_statistics(output_dir / "full_no_loop_direct_statistics.csv", scopes, (
        ("direct_xy_position_difference_m", direct_xy),
        ("direct_xyz_position_difference_m", direct_xyz),
        ("direct_orientation_difference_deg", direct_orientation),
        ("direct_velocity_difference_mps", direct_velocity),
    ))
    fit_rows = [fit_row(fit) for fit in fits]
    with (output_dir / "full_no_loop_alignment_fits.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fit_rows)
    with (output_dir / "full_no_loop_relative_pose_error.csv").open("w", newline="") as stream:
        fieldnames = [
            "requested_horizon_s", "actual_horizon_s", "segment_id",
            "start_timestamp_ns", "end_timestamp_ns",
            "relative_translation_error_m", "relative_rotation_error_deg",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rpe_records)

    summary = {
        "purpose": "same-bag complete no-loop VINS replay consistency; no map Sim(2) used",
        "input_format": {
            "has_header": False,
            "exact_fields": list(FIELDS),
            "one_trailing_empty_field_allowed": True,
            "timestamp_unit": "ns",
            "position_unit": "m",
            "velocity_unit": "m/s",
            "quaternion_order": "Qw,Qx,Qy,Qz",
        },
        "reference": reference.diagnostics,
        "replay": replay.diagnostics,
        "large_timestamp_gaps": reference.large_gaps + replay.large_gaps,
        "timestamp_matching": matching,
        "segments": segment_rows,
        "direct_statistics": {
            scope: {
                "xy_position_difference_m": stats(direct_xy[indices], rmse=True),
                "xyz_position_difference_m": stats(direct_xyz[indices], rmse=True),
                "orientation_difference_deg": stats(direct_orientation[indices], rmse=True),
                "velocity_difference_mps": stats(direct_velocity[indices], rmse=True),
            }
            for scope, _, indices in scopes
        },
        "alignment_fits": [fit_row(fit) for fit in fits],
        "alignment_fit_failures": fit_failures,
        "relative_pose_error": {
            "horizon_pairing_tolerance_s": rpe_tolerance_s,
            "statistics": rpe_summary,
        },
        "replay_runtime_log_events": log_events,
        "previous_comparison_check": previous_check,
        "evidence_limits": [
            "Coordinate-frame differences are not positioning-accuracy differences.",
            "No map ground truth is used, so neither trajectory is declared more accurate.",
            "Log reboot events lack exact VINS timestamp_ns and are not assigned to trajectory rows.",
            "No old map Sim(2), UWB range, or UWB map residual is read or evaluated.",
        ],
    }
    with (output_dir / "full_no_loop_comparison_summary.yaml").open("w") as stream:
        yaml.safe_dump(yaml_value(summary), stream, sort_keys=False, allow_unicode=True)

    reference_xy = reference_positions[:, :2]
    replay_xy = replay_positions[:, :2]
    se3_aligned = apply_alignment(replay_positions, global_fits["SE3"])
    sim3_aligned = apply_alignment(replay_positions, global_fits["Sim3"])
    plot_xy(output_dir / "full_no_loop_xy_raw.png", (
        (reference_xy, "reference raw", "tab:blue"),
        (replay_xy, "replay raw", "tab:orange"),
    ), "Complete no-loop trajectories at exact common timestamps")
    plot_xy(output_dir / "full_no_loop_xy_se3_aligned.png", (
        (reference_xy, "reference", "tab:blue"),
        (se3_aligned[:, :2], "replay after SE(3)", "tab:green"),
    ), "Replay aligned to reference with global SE(3)")
    plot_xy(output_dir / "full_no_loop_xy_sim3_aligned.png", (
        (reference_xy, "reference", "tab:blue"),
        (sim3_aligned[:, :2], "replay after Sim(3)", "tab:purple"),
    ), "Replay aligned to reference with global Sim(3)")
    relative_time_s = (timestamps - timestamps[0]).astype(float) * 1e-9
    plot_series(output_dir / "full_no_loop_position_difference_vs_time.png", relative_time_s, (
        (direct_xy, "direct XY", "tab:red"),
        (direct_xyz, "direct XYZ", "tab:purple"),
    ), "Direct position differences", "difference (m)")
    plot_series(output_dir / "full_no_loop_orientation_difference_vs_time.png", relative_time_s, (
        (direct_orientation, "direct 3D orientation", "tab:brown"),
    ), "Direct orientation difference", "angle (deg)")
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    colors = {0.1: "tab:blue", 1.0: "tab:orange", 5.0: "tab:green"}
    for horizon_s in RPE_HORIZONS_S:
        selected = [record for record in rpe_records if record["requested_horizon_s"] == horizon_s]
        time_values = np.asarray([
            (record["start_timestamp_ns"] - int(timestamps[0])) * 1e-9 for record in selected
        ])
        axes[0].plot(time_values,
                     [record["relative_translation_error_m"] for record in selected],
                     linewidth=0.8, color=colors[horizon_s], label=f"{horizon_s:g} s")
        axes[1].plot(time_values,
                     [record["relative_rotation_error_deg"] for record in selected],
                     linewidth=0.8, color=colors[horizon_s], label=f"{horizon_s:g} s")
    axes[0].set_ylabel("translation RPE (m)")
    axes[1].set_ylabel("rotation RPE (deg)")
    axes[1].set_xlabel("time since first exact match (s)")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.suptitle("Relative pose error at requested time horizons")
    figure.tight_layout()
    figure.savefig(output_dir / "full_no_loop_relative_pose_error_vs_time.png", dpi=180)
    plt.close(figure)

    print(f"Reference full no-loop: {reference_path}")
    print(f"Replay full no-loop: {replay_path}")
    print(f"Reference is the specified full filename: {reference.diagnostics['is_named_full_no_loop_file']}")
    print("Input integrity:")
    print(f"  reference: {reference.diagnostics}")
    print(f"  replay: {replay.diagnostics}")
    print("Large timestamp gaps (data-derived threshold shown in integrity):")
    for gap in reference.large_gaps + replay.large_gaps:
        print(f"  {gap}")
    print(f"Timestamp matching: {matching}")
    print("Common segments:")
    for row in segment_rows:
        print(f"  {row}")
    print("Alignment fits:")
    for row in fit_rows:
        print(f"  {row}")
    for failure in fit_failures:
        print(f"  not fitted: {failure}")
    print(f"Relative pose error: {rpe_summary}")
    print("Replay log events:")
    print(f"  counts: {log_events['counts']}")
    for event in log_events["events"]:
        print(f"  {event['event']} physical line {event['physical_log_line']}: {event['raw_line']}")
        for context_line in event["context"]:
            print(f"    {context_line}")
    print(f"Previous comparison check: {previous_check}")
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
