#!/usr/bin/env python3
"""Compare two VINS no-loop trajectories at exactly equal timestamps.

This is an offline diagnostic.  It neither interpolates trajectories nor applies
any result to the online VINS/UWB implementation.
"""

import argparse
import csv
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


EXPECTED_COLUMNS = (
    "timestamp_ns", "Px", "Py", "Pz", "Qw", "Qx", "Qy", "Qz",
    "Vx", "Vy", "Vz",
)
EVENT_TEXTS = ("Initialization finish!", "failure detection!", "system reboot!")


@dataclass
class Trajectory:
    path: Path
    timestamps: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray
    velocities: np.ndarray
    line_indices: np.ndarray
    diagnostics: Dict[str, object]


@dataclass
class Segment:
    segment_id: int
    pair_start: int
    pair_end: int


@dataclass
class Fit:
    scope: str
    model: str
    count: int
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    yaw_rad: float
    determinant: float
    source_rank: int
    source_singular_values: np.ndarray
    target_rank: int
    target_singular_values: np.ndarray
    errors: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare reference and replay VINS no-loop trajectories using exact "
            "integer timestamp_ns matches, then diagnose old and composed Sim(2)."
        )
    )
    parser.add_argument("--reference-trajectory", required=True, type=Path)
    parser.add_argument("--replay-trajectory", required=True, type=Path)
    parser.add_argument("--sim2", required=True, type=Path)
    parser.add_argument("--runtime-log", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def require_input_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"{label} is not an existing file: {resolved}")
    return resolved


def percentile_stats(values: Sequence[float], include_rmse: bool = False) -> Dict[str, float]:
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("statistics require at least one finite value")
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
    if include_rmse:
        result["rmse"] = float(math.sqrt(np.mean(np.square(array))))
    return result


def read_trajectory(path: Path) -> Trajectory:
    timestamps: List[int] = []
    positions: List[List[float]] = []
    quaternions: List[List[float]] = []
    velocities: List[List[float]] = []
    line_indices: List[int] = []
    raw_count = 0
    empty_count = 0
    column_mismatch_count = 0
    nonfinite_position_count = 0
    nonfinite_quaternion_count = 0
    nonfinite_velocity_count = 0
    malformed_numeric_count = 0
    raw_field_counts: Dict[int, int] = {}
    trailing_empty_field_lines = 0

    with path.open("r", newline="") as stream:
        reader = csv.reader(stream)
        for source_line, fields in enumerate(reader, start=1):
            raw_count += 1
            raw_field_counts[len(fields)] = raw_field_counts.get(len(fields), 0) + 1
            if not fields or all(not field.strip() for field in fields):
                empty_count += 1
                continue
            trimmed = list(fields)
            had_trailing_empty = False
            while trimmed and not trimmed[-1].strip():
                trimmed.pop()
                had_trailing_empty = True
            if had_trailing_empty:
                trailing_empty_field_lines += 1
            if len(trimmed) != len(EXPECTED_COLUMNS):
                column_mismatch_count += 1
                continue
            timestamp_text = trimmed[0].strip()
            if re.fullmatch(r"[+-]?\d+", timestamp_text) is None:
                malformed_numeric_count += 1
                continue
            try:
                timestamp = int(timestamp_text)
                numeric = np.asarray([float(value.strip()) for value in trimmed[1:]], dtype=float)
            except ValueError:
                malformed_numeric_count += 1
                continue
            position = numeric[0:3]
            quaternion = numeric[3:7]
            velocity = numeric[7:10]
            position_finite = bool(np.all(np.isfinite(position)))
            quaternion_finite = bool(np.all(np.isfinite(quaternion)))
            velocity_finite = bool(np.all(np.isfinite(velocity)))
            nonfinite_position_count += int(not position_finite)
            nonfinite_quaternion_count += int(not quaternion_finite)
            nonfinite_velocity_count += int(not velocity_finite)
            timestamps.append(timestamp)
            positions.append(position.tolist())
            quaternions.append(quaternion.tolist())
            velocities.append(velocity.tolist())
            line_indices.append(source_line)

    if not timestamps:
        raise ValueError(f"trajectory contains no parseable rows: {path}")
    stamp_array = np.asarray(timestamps, dtype=np.int64)
    position_array = np.asarray(positions, dtype=float)
    quaternion_array = np.asarray(quaternions, dtype=float)
    velocity_array = np.asarray(velocities, dtype=float)
    intervals_ns = np.diff(stamp_array)
    unique_count = int(np.unique(stamp_array).size)
    quaternion_norms = np.linalg.norm(quaternion_array, axis=1)
    valid_quaternion_norms = quaternion_norms[
        np.isfinite(quaternion_norms) & (quaternion_norms > 0.0)
    ]
    if valid_quaternion_norms.size == 0:
        raise ValueError(f"trajectory has no finite nonzero quaternion: {path}")
    interval_seconds = intervals_ns.astype(float) * 1e-9
    interval_summary = percentile_stats(interval_seconds) if interval_seconds.size else None
    diagnostics: Dict[str, object] = {
        "path": str(path),
        "expected_columns": list(EXPECTED_COLUMNS),
        "raw_line_count": raw_count,
        "parsed_line_count": len(timestamps),
        "empty_line_count": empty_count,
        "column_mismatch_line_count": column_mismatch_count,
        "malformed_numeric_line_count": malformed_numeric_count,
        "raw_field_count_distribution": {
            str(key): raw_field_counts[key] for key in sorted(raw_field_counts)
        },
        "trailing_empty_field_line_count": trailing_empty_field_lines,
        "nonfinite_position_count": nonfinite_position_count,
        "nonfinite_quaternion_count": nonfinite_quaternion_count,
        "nonfinite_velocity_count": nonfinite_velocity_count,
        "duplicate_timestamp_ns_count": len(timestamps) - unique_count,
        "timestamp_out_of_order_count": int(np.count_nonzero(intervals_ns < 0)),
        "start_timestamp_ns": int(stamp_array[0]),
        "end_timestamp_ns": int(stamp_array[-1]),
        "duration_s": float((stamp_array[-1] - stamp_array[0]) * 1e-9),
        "adjacent_timestamp_interval_s": interval_summary,
        "quaternion_order": "Qw,Qx,Qy,Qz",
        "quaternion_norm": {
            "valid_count": int(valid_quaternion_norms.size),
            "minimum": float(np.min(valid_quaternion_norms)),
            "median": float(np.median(valid_quaternion_norms)),
            "maximum": float(np.max(valid_quaternion_norms)),
            "maximum_absolute_difference_from_one": float(
                np.max(np.abs(valid_quaternion_norms - 1.0))
            ),
        },
    }
    return Trajectory(
        path=path,
        timestamps=stamp_array,
        positions=position_array,
        quaternions=quaternion_array,
        velocities=velocity_array,
        line_indices=np.asarray(line_indices, dtype=np.int64),
        diagnostics=diagnostics,
    )


def validate_trajectory_for_matching(trajectory: Trajectory) -> None:
    diagnostics = trajectory.diagnostics
    if diagnostics["duplicate_timestamp_ns_count"]:
        raise ValueError(
            f"exact timestamp pairing is ambiguous because duplicate timestamps exist: {trajectory.path}"
        )
    if diagnostics["timestamp_out_of_order_count"]:
        raise ValueError(f"timestamps are out of order: {trajectory.path}")
    for key in (
        "nonfinite_position_count", "nonfinite_quaternion_count", "nonfinite_velocity_count"
    ):
        if diagnostics[key]:
            raise ValueError(f"{key} is nonzero in {trajectory.path}")
    norms = np.linalg.norm(trajectory.quaternions, axis=1)
    if np.any(norms <= 0.0):
        raise ValueError(f"zero-norm quaternion exists in {trajectory.path}")


def exact_inner_join(reference: Trajectory, replay: Trajectory) -> Tuple[np.ndarray, np.ndarray]:
    replay_lookup = {int(stamp): index for index, stamp in enumerate(replay.timestamps)}
    reference_indices: List[int] = []
    replay_indices: List[int] = []
    for reference_index, stamp in enumerate(reference.timestamps):
        replay_index = replay_lookup.get(int(stamp))
        if replay_index is not None:
            reference_indices.append(reference_index)
            replay_indices.append(replay_index)
    return np.asarray(reference_indices, dtype=np.int64), np.asarray(replay_indices, dtype=np.int64)


def make_segments(reference_indices: np.ndarray, replay_indices: np.ndarray) -> List[Segment]:
    if reference_indices.size == 0:
        return []
    starts = [0]
    for pair_index in range(1, reference_indices.size):
        if (reference_indices[pair_index] != reference_indices[pair_index - 1] + 1 or
                replay_indices[pair_index] != replay_indices[pair_index - 1] + 1):
            starts.append(pair_index)
    starts.append(int(reference_indices.size))
    return [
        Segment(segment_id=index + 1, pair_start=starts[index], pair_end=starts[index + 1])
        for index in range(len(starts) - 1)
    ]


def normalize_quaternions(quaternions: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(quaternions, axis=1)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0.0):
        raise ValueError("quaternion normalization requires finite nonzero norms")
    return quaternions / norms[:, None]


def orientation_differences_deg(reference: np.ndarray, replay: np.ndarray) -> np.ndarray:
    reference_normalized = normalize_quaternions(reference)
    replay_normalized = normalize_quaternions(replay)
    absolute_dots = np.abs(np.sum(reference_normalized * replay_normalized, axis=1))
    absolute_dots = np.clip(absolute_dots, 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(absolute_dots))


def geometry_diagnostics(points: np.ndarray) -> Tuple[int, np.ndarray]:
    centered = points - np.mean(points, axis=0)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    rank = int(np.linalg.matrix_rank(centered))
    if singular_values.size < 2:
        singular_values = np.pad(singular_values, (0, 2 - singular_values.size))
    return rank, singular_values[:2]


def fit_relative(source: np.ndarray, target: np.ndarray, scope: str, model: str) -> Fit:
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("relative fit inputs must have matching Nx2 shapes")
    if source.shape[0] < 3:
        raise ValueError("relative fit requires at least three points")
    source_rank, source_singular_values = geometry_diagnostics(source)
    target_rank, target_singular_values = geometry_diagnostics(target)
    if source_rank < 2 or target_rank < 2:
        raise ValueError(
            f"geometrically degenerate {scope} {model} fit: "
            f"source_rank={source_rank}, target_rank={target_rank}"
        )
    source_mean = np.mean(source, axis=0)
    target_mean = np.mean(target, axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / source.shape[0]
    u_matrix, singular_values, vt_matrix = np.linalg.svd(covariance)
    correction = np.eye(2)
    if np.linalg.det(u_matrix @ vt_matrix) < 0.0:
        correction[-1, -1] = -1.0
    rotation = u_matrix @ correction @ vt_matrix
    determinant = float(np.linalg.det(rotation))
    if not np.isclose(determinant, 1.0, atol=1e-10):
        raise ValueError(f"{scope} {model} fit did not produce det(R)=+1")
    if model == "SE2":
        scale = 1.0
    elif model == "Sim2":
        variance = float(np.mean(np.sum(np.square(source_centered), axis=1)))
        scale = float(np.sum(singular_values * np.diag(correction)) / variance)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"{scope} Sim2 produced invalid positive scale")
    else:
        raise ValueError(f"unknown fit model: {model}")
    translation = target_mean - scale * rotation @ source_mean
    fitted = scale * (rotation @ source.T).T + translation
    errors = np.linalg.norm(fitted - target, axis=1)
    return Fit(
        scope=scope,
        model=model,
        count=source.shape[0],
        scale=scale,
        rotation=rotation,
        translation=translation,
        yaw_rad=float(math.atan2(rotation[1, 0], rotation[0, 0])),
        determinant=determinant,
        source_rank=source_rank,
        source_singular_values=source_singular_values,
        target_rank=target_rank,
        target_singular_values=target_singular_values,
        errors=errors,
    )


def apply_sim2(points: np.ndarray, scale: float, rotation: np.ndarray,
               translation: np.ndarray) -> np.ndarray:
    return scale * (rotation @ points.T).T + translation


def read_old_sim2(path: Path) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, object]]:
    with path.open("r") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("Sim(2) YAML root must be a mapping")
    for key in ("scale_map_per_vins", "R_map_vins", "t_map_vins"):
        if key not in data:
            raise ValueError(f"Sim(2) YAML is missing exact key: {key}")
    scale = float(data["scale_map_per_vins"])
    rotation = np.asarray(data["R_map_vins"], dtype=float)
    translation = np.asarray(data["t_map_vins"], dtype=float)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale_map_per_vins must be finite and positive")
    if rotation.shape != (2, 2) or translation.shape != (2,):
        raise ValueError("R_map_vins must be 2x2 and t_map_vins must have length two")
    if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
        raise ValueError("Sim(2) matrix and translation must be finite")
    if not np.allclose(rotation.T @ rotation, np.eye(2), atol=1e-9):
        raise ValueError("R_map_vins is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-9):
        raise ValueError("R_map_vins does not have determinant +1")
    return scale, rotation, translation, data


def extract_log_events(path: Path, context_radius: int = 5) -> Dict[str, object]:
    with path.open("r", errors="replace") as stream:
        lines = [line.rstrip("\n") for line in stream]
    events: List[Dict[str, object]] = []
    counts = {text: 0 for text in EVENT_TEXTS}
    for index, line in enumerate(lines):
        for event_text in EVENT_TEXTS:
            if event_text in line:
                counts[event_text] += 1
                first = max(0, index - context_radius)
                last = min(len(lines), index + context_radius + 1)
                events.append({
                    "event": event_text,
                    "line_number": index + 1,
                    "raw_line": line,
                    "context_first_line_number": first + 1,
                    "context": lines[first:last],
                })
    return {
        "path": str(path),
        "counts": counts,
        "events": events,
        "event_timestamp_correspondence": {
            "can_map_exactly_to_trajectory_timestamp_ns": False,
            "reason": (
                "The event lines contain ROS log timestamps, but no exact VINS "
                "header timestamp_ns field. Nearby diagnostic target values are not "
                "used to infer an event timestamp."
            ),
        },
    }


def fit_stats(fit: Fit) -> Dict[str, object]:
    errors = percentile_stats(fit.errors, include_rmse=True)
    return {
        "scope": fit.scope,
        "model": fit.model,
        "count": fit.count,
        "scale": fit.scale,
        "yaw_rad": fit.yaw_rad,
        "yaw_deg": math.degrees(fit.yaw_rad),
        "rotation": fit.rotation.tolist(),
        "translation_x": float(fit.translation[0]),
        "translation_y": float(fit.translation[1]),
        "rotation_determinant": fit.determinant,
        "source_centered_rank": fit.source_rank,
        "source_centered_singular_value_1": float(fit.source_singular_values[0]),
        "source_centered_singular_value_2": float(fit.source_singular_values[1]),
        "target_centered_rank": fit.target_rank,
        "target_centered_singular_value_1": float(fit.target_singular_values[0]),
        "target_centered_singular_value_2": float(fit.target_singular_values[1]),
        "xy_rmse_m": errors["rmse"],
        "xy_mean_error_m": errors["mean"],
        "xy_median_error_m": errors["median"],
        "xy_p90_error_m": errors["p90"],
        "xy_p95_error_m": errors["p95"],
        "xy_p99_error_m": errors["p99"],
        "xy_max_error_m": errors["maximum"],
    }


def write_key_value_csv(path: Path, rows: Iterable[Tuple[str, object]]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "value"))
        writer.writerows(rows)


def write_statistics_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    fieldnames = [
        "scope", "segment_id", "metric", "count", "minimum", "mean", "std",
        "median", "p90", "p95", "p99", "maximum",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def statistics_rows(scopes: Iterable[Tuple[str, Optional[int], np.ndarray]],
                    metrics: Sequence[Tuple[str, np.ndarray]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for scope, segment_id, indices in scopes:
        for metric_name, values in metrics:
            row: Dict[str, object] = {
                "scope": scope, "segment_id": "" if segment_id is None else segment_id,
                "metric": metric_name,
            }
            row.update(percentile_stats(values[indices]))
            rows.append(row)
    return rows


def plot_xy(path: Path, series: Sequence[Tuple[np.ndarray, str, str]], title: str) -> None:
    figure, axis = plt.subplots(figsize=(10, 8))
    for points, label, color in series:
        axis.plot(points[:, 0], points[:, 1], linewidth=1.0, label=label, color=color)
    axis.set_title(title)
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    axis.set_aspect("equal", adjustable="box")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_vs_time(path: Path, times_s: np.ndarray,
                 series: Sequence[Tuple[np.ndarray, str, str]], title: str,
                 ylabel: str) -> None:
    figure, axis = plt.subplots(figsize=(12, 5))
    for values, label, color in series:
        axis.plot(times_s, values, linewidth=0.9, label=label, color=color)
    axis.set_title(title)
    axis.set_xlabel("time since first exact match (s)")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def yaml_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): yaml_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [yaml_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def main() -> int:
    args = parse_args()
    reference_path = require_input_file(args.reference_trajectory, "reference trajectory")
    replay_path = require_input_file(args.replay_trajectory, "replay trajectory")
    sim2_path = require_input_file(args.sim2, "old Sim(2)")
    runtime_log_path = require_input_file(args.runtime_log, "runtime log")
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise ValueError(f"output directory already exists; refusing overwrite: {output_dir}")

    reference = read_trajectory(reference_path)
    replay = read_trajectory(replay_path)
    validate_trajectory_for_matching(reference)
    validate_trajectory_for_matching(replay)
    old_scale, old_rotation, old_translation, old_sim2_yaml = read_old_sim2(sim2_path)
    log_events = extract_log_events(runtime_log_path)

    reference_indices, replay_indices = exact_inner_join(reference, replay)
    matched_count = int(reference_indices.size)
    if matched_count < 3:
        raise ValueError(f"only {matched_count} exact timestamp matches; at least three are required")
    segments = make_segments(reference_indices, replay_indices)
    timestamps = reference.timestamps[reference_indices]
    reference_positions = reference.positions[reference_indices]
    replay_positions = replay.positions[replay_indices]
    reference_quaternions = reference.quaternions[reference_indices]
    replay_quaternions = replay.quaternions[replay_indices]

    deltas = replay_positions - reference_positions
    delta_xy_norm = np.linalg.norm(deltas[:, :2], axis=1)
    delta_xyz_norm = np.linalg.norm(deltas, axis=1)
    orientation_difference = orientation_differences_deg(
        reference_quaternions, replay_quaternions
    )

    all_indices = np.arange(matched_count, dtype=np.int64)
    scopes: List[Tuple[str, Optional[int], np.ndarray]] = [("overall", None, all_indices)]
    for segment in segments:
        scopes.append((
            f"segment_{segment.segment_id}", segment.segment_id,
            np.arange(segment.pair_start, segment.pair_end, dtype=np.int64),
        ))

    fits: List[Fit] = []
    fit_failures: List[Dict[str, object]] = []
    global_sim2: Optional[Fit] = None
    for scope, segment_id, indices in scopes:
        if indices.size < 3:
            fit_failures.append({
                "scope": scope, "segment_id": segment_id, "count": int(indices.size),
                "reason": "fewer than three exact matches",
            })
            continue
        for model in ("SE2", "Sim2"):
            try:
                fit = fit_relative(
                    replay_positions[indices, :2], reference_positions[indices, :2],
                    scope, model,
                )
            except ValueError as error:
                fit_failures.append({
                    "scope": scope, "segment_id": segment_id, "count": int(indices.size),
                    "model": model, "reason": str(error),
                })
                continue
            fits.append(fit)
            if scope == "overall" and model == "Sim2":
                global_sim2 = fit
    if global_sim2 is None:
        raise ValueError("overall replay-to-reference Sim(2) fit is geometrically degenerate")

    reference_xy = reference_positions[:, :2]
    replay_xy = replay_positions[:, :2]
    replay_aligned_xy = apply_sim2(
        replay_xy, global_sim2.scale, global_sim2.rotation, global_sim2.translation
    )
    reference_map_xy = apply_sim2(reference_xy, old_scale, old_rotation, old_translation)
    replay_map_direct_xy = apply_sim2(replay_xy, old_scale, old_rotation, old_translation)
    composed_scale = old_scale * global_sim2.scale
    composed_rotation = old_rotation @ global_sim2.rotation
    composed_translation = (
        old_scale * old_rotation @ global_sim2.translation + old_translation
    )
    replay_map_composed_xy = apply_sim2(
        replay_xy, composed_scale, composed_rotation, composed_translation
    )
    sequential_map_xy = apply_sim2(
        replay_aligned_xy, old_scale, old_rotation, old_translation
    )
    composition_check = float(np.max(np.abs(sequential_map_xy - replay_map_composed_xy)))
    map_direct_difference = np.linalg.norm(replay_map_direct_xy - reference_map_xy, axis=1)
    map_composed_difference = np.linalg.norm(replay_map_composed_xy - reference_map_xy, axis=1)

    output_dir.mkdir(parents=True, exist_ok=False)

    pair_path = output_dir / "exact_timestamp_pairs.csv"
    pair_fields = [
        "timestamp_ns", "reference_row_index", "replay_row_index", "segment_id",
        "reference_x", "reference_y", "reference_z", "replay_x", "replay_y", "replay_z",
        "delta_x_m", "delta_y_m", "delta_z_m", "delta_xy_norm_m", "delta_xyz_norm_m",
        "orientation_difference_deg", "reference_map_x", "reference_map_y",
        "replay_map_direct_x", "replay_map_direct_y", "replay_map_composed_x",
        "replay_map_composed_y", "map_direct_difference_m", "map_composed_difference_m",
    ]
    segment_ids = np.empty(matched_count, dtype=np.int64)
    for segment in segments:
        segment_ids[segment.pair_start:segment.pair_end] = segment.segment_id
    with pair_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(pair_fields)
        for index in range(matched_count):
            writer.writerow([
                int(timestamps[index]), int(reference.line_indices[reference_indices[index]]),
                int(replay.line_indices[replay_indices[index]]), int(segment_ids[index]),
                *reference_positions[index].tolist(), *replay_positions[index].tolist(),
                *deltas[index].tolist(), float(delta_xy_norm[index]), float(delta_xyz_norm[index]),
                float(orientation_difference[index]), *reference_map_xy[index].tolist(),
                *replay_map_direct_xy[index].tolist(), *replay_map_composed_xy[index].tolist(),
                float(map_direct_difference[index]), float(map_composed_difference[index]),
            ])

    reference_stamp_set = set(map(int, reference.timestamps))
    replay_stamp_set = set(map(int, replay.timestamps))
    matching_summary = [
        ("reference_unique_timestamp_count", len(reference_stamp_set)),
        ("replay_unique_timestamp_count", len(replay_stamp_set)),
        ("exact_matched_count", matched_count),
        ("reference_only_timestamp_count", len(reference_stamp_set - replay_stamp_set)),
        ("replay_only_timestamp_count", len(replay_stamp_set - reference_stamp_set)),
        ("matched_fraction_of_reference", matched_count / len(reference_stamp_set)),
        ("matched_fraction_of_replay", matched_count / len(replay_stamp_set)),
        ("matched_start_timestamp_ns", int(timestamps[0])),
        ("matched_end_timestamp_ns", int(timestamps[-1])),
        ("matched_duration_s", float((timestamps[-1] - timestamps[0]) * 1e-9)),
        ("matching_method", "exact_timestamp_ns"),
    ]
    write_key_value_csv(output_dir / "timestamp_matching_summary.csv", matching_summary)

    segment_rows: List[Dict[str, object]] = []
    for segment_index, segment in enumerate(segments):
        start = segment.pair_start
        end = segment.pair_end - 1
        previous = segments[segment_index - 1] if segment_index > 0 else None
        following = segments[segment_index + 1] if segment_index + 1 < len(segments) else None
        segment_rows.append({
            "segment_id": segment.segment_id,
            "matched_count": segment.pair_end - segment.pair_start,
            "start_timestamp_ns": int(timestamps[start]),
            "end_timestamp_ns": int(timestamps[end]),
            "duration_s": float((timestamps[end] - timestamps[start]) * 1e-9),
            "reference_start_row_index": int(reference.line_indices[reference_indices[start]]),
            "reference_end_row_index": int(reference.line_indices[reference_indices[end]]),
            "replay_start_row_index": int(replay.line_indices[replay_indices[start]]),
            "replay_end_row_index": int(replay.line_indices[replay_indices[end]]),
            "previous_timestamp_jump_ns": "" if previous is None else int(
                timestamps[start] - timestamps[previous.pair_end - 1]
            ),
            "previous_reference_row_index_jump": "" if previous is None else int(
                reference.line_indices[reference_indices[start]] -
                reference.line_indices[reference_indices[previous.pair_end - 1]]
            ),
            "previous_replay_row_index_jump": "" if previous is None else int(
                replay.line_indices[replay_indices[start]] -
                replay.line_indices[replay_indices[previous.pair_end - 1]]
            ),
            "next_timestamp_jump_ns": "" if following is None else int(
                timestamps[following.pair_start] - timestamps[end]
            ),
            "next_reference_row_index_jump": "" if following is None else int(
                reference.line_indices[reference_indices[following.pair_start]] -
                reference.line_indices[reference_indices[end]]
            ),
            "next_replay_row_index_jump": "" if following is None else int(
                replay.line_indices[replay_indices[following.pair_start]] -
                replay.line_indices[replay_indices[end]]
            ),
        })
    with (output_dir / "matched_segments.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(segment_rows[0].keys()))
        writer.writeheader()
        writer.writerows(segment_rows)

    direct_rows = statistics_rows(scopes, [
        ("delta_x_m", deltas[:, 0]), ("delta_y_m", deltas[:, 1]),
        ("delta_z_m", deltas[:, 2]), ("delta_xy_norm_m", delta_xy_norm),
        ("delta_xyz_norm_m", delta_xyz_norm),
    ])
    write_statistics_rows(output_dir / "direct_difference_statistics.csv", direct_rows)
    orientation_rows = statistics_rows(
        scopes, [("orientation_difference_deg", orientation_difference)]
    )
    write_statistics_rows(output_dir / "orientation_difference_statistics.csv", orientation_rows)

    fit_rows = [fit_stats(fit) for fit in fits]
    fit_fieldnames = list(fit_rows[0].keys())
    fit_fieldnames.remove("rotation")
    rotation_insert = fit_fieldnames.index("translation_x")
    for key in reversed(("r00", "r01", "r10", "r11")):
        fit_fieldnames.insert(rotation_insert, key)
    flattened_fit_rows: List[Dict[str, object]] = []
    for row in fit_rows:
        rotation = np.asarray(row.pop("rotation"))
        row.update({
            "r00": rotation[0, 0], "r01": rotation[0, 1],
            "r10": rotation[1, 0], "r11": rotation[1, 1],
        })
        flattened_fit_rows.append(row)
    with (output_dir / "relative_transform_fits.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fit_fieldnames)
        writer.writeheader()
        writer.writerows(flattened_fit_rows)

    map_rows: List[Dict[str, object]] = []
    for scope, segment_id, indices in scopes:
        for method, values in (
                ("old_sim2_direct", map_direct_difference),
                ("composed_sim2", map_composed_difference)):
            row = {"scope": scope, "segment_id": "" if segment_id is None else segment_id,
                   "method": method}
            row.update(percentile_stats(values[indices], include_rmse=True))
            map_rows.append(row)
    with (output_dir / "map_transform_comparison_statistics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(map_rows[0].keys()))
        writer.writeheader()
        writer.writerows(map_rows)

    direct_overall = percentile_stats(map_direct_difference, include_rmse=True)
    composed_overall = percentile_stats(map_composed_difference, include_rmse=True)
    summary = {
        "input_format": {
            "has_header": False,
            "fields": list(EXPECTED_COLUMNS),
            "timestamp_unit": "ns",
            "position_unit": "m",
            "quaternion_order": "Qw,Qx,Qy,Qz",
            "source_writer": "vins_estimator/src/utility/visualization.cpp",
            "source_position_expression": "estimator.Ps[WINDOW_SIZE]",
            "trailing_empty_csv_field_is_accepted": True,
            "source_row_indices_are_one_based_file_line_numbers": True,
        },
        "reference_integrity": reference.diagnostics,
        "replay_integrity": replay.diagnostics,
        "timestamp_matching": dict(matching_summary),
        "segments": segment_rows,
        "runtime_log_events": log_events,
        "fit_failures": fit_failures,
        "relative_transform_fits": [fit_stats(fit) for fit in fits],
        "old_sim2": {
            "path": str(sim2_path),
            "scale_map_per_vins": old_scale,
            "R_map_vins": old_rotation.tolist(),
            "t_map_vins": old_translation.tolist(),
            "complete_input_yaml": old_sim2_yaml,
        },
        "composed_sim2": {
            "scale_map_per_replay": composed_scale,
            "R_map_replay": composed_rotation.tolist(),
            "t_map_replay": composed_translation.tolist(),
            "composition_check_max_abs_coordinate_difference": composition_check,
        },
        "map_difference_overall": {
            "old_sim2_direct": direct_overall,
            "composed_sim2": composed_overall,
        },
        "interpretation_limits": [
            "This comparison does not establish which VINS trajectory is more accurate.",
            "The old Sim(2) is not asserted to be map ground truth.",
            "No conclusion is made about UWB ranges, tag height, optimizer readiness, or a runtime gate threshold.",
            "Runtime reboot events cannot be assigned exact trajectory timestamps from this log.",
        ],
    }
    with (output_dir / "trajectory_sim2_consistency_summary.yaml").open("w") as stream:
        yaml.safe_dump(yaml_ready(summary), stream, sort_keys=False, allow_unicode=True)

    diagnostic_yaml = {
        "reference_trajectory": str(reference_path),
        "replay_trajectory": str(replay_path),
        "source_sim2": str(sim2_path),
        "matching_method": "exact_timestamp_ns",
        "matched_count": matched_count,
        "fit_scope": "all_exact_timestamp_matches",
        "scale_map_per_replay": composed_scale,
        "R_map_replay": composed_rotation.tolist(),
        "t_map_replay": composed_translation.tolist(),
        "composition_check_max_abs_coordinate_difference": composition_check,
    }
    with (output_dir / "diagnostic_sim2_map_from_replay.yaml").open("w") as stream:
        yaml.safe_dump(yaml_ready(diagnostic_yaml), stream, sort_keys=False)

    plot_xy(output_dir / "trajectory_xy_reference_vs_replay_raw.png", [
        (reference_xy, "reference raw", "tab:blue"),
        (replay_xy, "replay raw", "tab:orange"),
    ], "Exact-timestamp VINS trajectories before alignment")
    plot_xy(output_dir / "trajectory_xy_after_relative_alignment.png", [
        (reference_xy, "reference", "tab:blue"),
        (replay_aligned_xy, "replay after replay-to-reference Sim(2)", "tab:green"),
    ], "Replay trajectory after relative Sim(2) alignment")
    relative_times_s = (timestamps - timestamps[0]).astype(float) * 1e-9
    plot_vs_time(output_dir / "direct_position_difference_vs_time.png", relative_times_s, [
        (delta_xy_norm, "XY norm", "tab:red"),
        (delta_xyz_norm, "XYZ norm", "tab:purple"),
    ], "Direct position difference without alignment", "difference (m)")
    plot_vs_time(output_dir / "orientation_difference_vs_time.png", relative_times_s, [
        (orientation_difference, "3D shortest rotation angle", "tab:brown"),
    ], "Orientation difference", "angle (deg)")
    plot_xy(output_dir / "map_xy_old_sim2_direct_comparison.png", [
        (reference_map_xy, "reference through old Sim(2)", "tab:blue"),
        (replay_map_direct_xy, "replay directly through old Sim(2)", "tab:red"),
    ], "Old map Sim(2) directly applied to both trajectories")
    plot_xy(output_dir / "map_xy_composed_sim2_comparison.png", [
        (reference_map_xy, "reference through old Sim(2)", "tab:blue"),
        (replay_map_composed_xy, "replay through composed Sim(2)", "tab:green"),
    ], "Reference map trajectory and composed replay map trajectory")
    plot_vs_time(output_dir / "map_difference_vs_time.png", relative_times_s, [
        (map_direct_difference, "old Sim(2) direct", "tab:red"),
        (map_composed_difference, "composed Sim(2)", "tab:green"),
    ], "Map XY difference", "difference (m)")

    print(f"Reference trajectory: {reference_path}")
    print(f"Replay trajectory: {replay_path}")
    print(f"Old Sim(2): {sim2_path}")
    print(f"Runtime log: {runtime_log_path}")
    print(f"Output directory: {output_dir}")
    print(f"Reference integrity: {reference.diagnostics}")
    print(f"Replay integrity: {replay.diagnostics}")
    print(f"Exact matches: {matched_count} "
          f"({matched_count / len(reference_stamp_set):.9%} of reference, "
          f"{matched_count / len(replay_stamp_set):.9%} of replay)")
    print("Matched segments:")
    for row in segment_rows:
        print(f"  {row}")
    print("Runtime event counts:")
    for event_text, count in log_events["counts"].items():
        print(f"  {event_text}: {count}")
    print("Runtime event contexts (no exact trajectory timestamp correspondence):")
    for event in log_events["events"]:
        print(f"  {event['event']} at log line {event['line_number']}")
        for context_line in event["context"]:
            print(f"    {context_line}")
    print("Relative fits:")
    for fit in fits:
        print(f"  {fit_stats(fit)}")
    for failure in fit_failures:
        print(f"  fit not performed: {failure}")
    print(f"Old-Sim(2) direct map difference: {direct_overall}")
    print(f"Composed Sim(2): scale={composed_scale:.15g}, "
          f"R={composed_rotation.tolist()}, t={composed_translation.tolist()}")
    print(f"Composition check max absolute coordinate difference: {composition_check:.15g}")
    print(f"Composed map difference: {composed_overall}")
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
