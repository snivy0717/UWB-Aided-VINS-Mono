#!/usr/bin/env python3
"""Fit primary SE(2) transforms and a diagnostic Sim(2) from stop controls."""

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


TRAJECTORY_COLUMNS = (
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


@dataclass(frozen=True)
class StopWindow:
    segment_id: int
    start_timestamp: int
    center_timestamp: int
    end_timestamp: int


@dataclass(frozen=True)
class ObservationGroup:
    name: str
    segment_ids: Tuple[int, ...]
    map_xy: Tuple[float, float]


@dataclass
class FitResult:
    name: str
    rotation: np.ndarray
    translation: np.ndarray
    yaw_rad: float
    fit_groups: List[ObservationGroup]
    errors: np.ndarray
    rmse_m: float
    median_error_m: float
    max_error_m: float
    return_error_m: float


@dataclass
class Sim2FitResult(FitResult):
    scale_map_per_vins: float
    scale_vins_per_map: float
    relative_scale_error_percent: float


PRIMARY_GROUPS = [
    ObservationGroup("start_S3_S4", (3, 4), (2.0, 3.0)),
    ObservationGroup("stop_S5_S8", (5, 6, 7, 8), (5.0, 3.0)),
    ObservationGroup("stop_S9_S10", (9, 10), (9.5, 3.0)),
    ObservationGroup("stop_S11_S12", (11, 12), (14.01, 3.0)),
    ObservationGroup("stop_S13_S16", (13, 14, 15, 16), (23.2, 3.0)),
    ObservationGroup("stop_S17_S18", (17, 18), (32.0, 3.0)),
    ObservationGroup("stop_S19_S21", (19, 20, 21), (45.373, 6.346)),
    ObservationGroup("stop_S22_S24", (22, 23, 24), (45.373, 14.06)),
    ObservationGroup("stop_S25", (25,), (41.03, 25.975)),
    ObservationGroup("stop_S26", (26,), (32.0, 25.975)),
    ObservationGroup("stop_S27", (27,), (5.0, 25.975)),
    ObservationGroup("stop_S28", (28,), (2.0, 18.04)),
]
RETURN_GROUP = ObservationGroup("return_S29_S31", (29, 30, 31), (2.0, 3.0))
ALL_GROUPS = PRIMARY_GROUPS + [RETURN_GROUP]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit primary metric SE(2) map alignment from stop windows and also "
            "report a diagnostic primary Sim(2) scale fit."
        )
    )
    parser.add_argument("--trajectory", required=True, type=Path,
                        help="Headerless VINS no-loop CSV")
    parser.add_argument("--stops", required=True, type=Path,
                        help="Stop-segment CSV containing timestamp windows")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New directory for calibration outputs")
    return parser.parse_args()


def require_input_file(path: Path, description: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"{description} does not exist or is not a file: {resolved}")
    return resolved


def read_trajectory(path: Path) -> Tuple[List[List[str]], np.ndarray, np.ndarray]:
    rows: List[List[str]] = []
    timestamps: List[int] = []
    positions: List[Tuple[float, float, float]] = []

    with path.open("r", newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream), start=1):
            while row and row[-1].strip() == "":
                row.pop()
            if not row:
                continue
            if len(row) != len(TRAJECTORY_COLUMNS):
                raise ValueError(
                    f"trajectory line {line_number} has {len(row)} non-empty fields; "
                    f"expected {len(TRAJECTORY_COLUMNS)}"
                )
            try:
                timestamp = int(row[0].strip())
                numeric = [float(value) for value in row[1:]]
            except ValueError as error:
                raise ValueError(f"invalid trajectory value on line {line_number}: {error}") from error
            if not all(math.isfinite(value) for value in numeric):
                raise ValueError(f"non-finite trajectory value on line {line_number}")
            rows.append(row)
            timestamps.append(timestamp)
            positions.append((numeric[0], numeric[1], numeric[2]))

    if not rows:
        raise ValueError("trajectory contains no samples")
    return rows, np.asarray(timestamps, dtype=np.int64), np.asarray(positions, dtype=float)


def read_stop_windows(path: Path) -> Dict[int, StopWindow]:
    required = {"segment_id", "start_timestamp", "center_timestamp", "end_timestamp"}
    windows: Dict[int, StopWindow] = {}
    with path.open("r", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            missing = sorted(required.difference(reader.fieldnames or []))
            raise ValueError(f"stop file is missing required columns: {', '.join(missing)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                segment_id = int(row["segment_id"])
                window = StopWindow(
                    segment_id=segment_id,
                    start_timestamp=int(row["start_timestamp"]),
                    center_timestamp=int(row["center_timestamp"]),
                    end_timestamp=int(row["end_timestamp"]),
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid stop window on line {line_number}: {error}") from error
            if segment_id in windows:
                raise ValueError(f"duplicate segment_id {segment_id} in stop file")
            if not (window.start_timestamp <= window.center_timestamp <= window.end_timestamp):
                raise ValueError(f"invalid timestamp order for segment_id {segment_id}")
            windows[segment_id] = window

    expected = set(range(1, 32))
    missing = sorted(expected.difference(windows))
    extra = sorted(set(windows).difference(expected))
    if missing or extra:
        raise ValueError(f"stop segment IDs must be exactly 1..31; missing={missing}, extra={extra}")
    return windows


def extract_segment_medians(
    windows: Dict[int, StopWindow], timestamps: np.ndarray, positions: np.ndarray
) -> Tuple[Dict[int, np.ndarray], Dict[int, int]]:
    medians: Dict[int, np.ndarray] = {}
    counts: Dict[int, int] = {}
    for segment_id in range(1, 32):
        window = windows[segment_id]
        mask = ((timestamps >= window.start_timestamp) &
                (timestamps <= window.end_timestamp))
        count = int(np.count_nonzero(mask))
        counts[segment_id] = count
        if count:
            medians[segment_id] = np.median(positions[mask], axis=0)

    missing_fit_segments = [segment_id for segment_id in range(3, 32)
                            if counts[segment_id] == 0]
    if missing_fit_segments:
        labels = ", ".join(f"S{segment_id}" for segment_id in missing_fit_segments)
        raise ValueError(f"trajectory has no samples in required stop windows: {labels}")
    return medians, counts


def group_vins_xy(group: ObservationGroup,
                  segment_medians: Dict[int, np.ndarray]) -> np.ndarray:
    # Arithmetic mean gives every segment median exactly one vote.
    return np.mean([segment_medians[segment_id][:2]
                    for segment_id in group.segment_ids], axis=0)


def fit_se2(name: str, fit_groups: Sequence[ObservationGroup],
            segment_medians: Dict[int, np.ndarray]) -> FitResult:
    vins = np.asarray([group_vins_xy(group, segment_medians)
                       for group in fit_groups], dtype=float)
    map_points = np.asarray([group.map_xy for group in fit_groups], dtype=float)
    vins_centroid = np.mean(vins, axis=0)
    map_centroid = np.mean(map_points, axis=0)
    cross_covariance = (vins - vins_centroid).T @ (map_points - map_centroid)
    u_matrix, _, vt_matrix = np.linalg.svd(cross_covariance)
    rotation = vt_matrix.T @ u_matrix.T
    if np.linalg.det(rotation) < 0.0:
        vt_matrix[-1, :] *= -1.0
        rotation = vt_matrix.T @ u_matrix.T
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-10):
        raise ValueError(f"{name} fit did not produce a proper rotation")
    translation = map_centroid - rotation @ vins_centroid
    fitted = (rotation @ vins.T).T + translation
    errors = np.linalg.norm(fitted - map_points, axis=1)
    return_xy = group_vins_xy(RETURN_GROUP, segment_medians)
    return_fitted = rotation @ return_xy + translation
    return_error = float(np.linalg.norm(return_fitted - np.asarray(RETURN_GROUP.map_xy)))
    return FitResult(
        name=name,
        rotation=rotation,
        translation=translation,
        yaw_rad=float(math.atan2(rotation[1, 0], rotation[0, 0])),
        fit_groups=list(fit_groups),
        errors=errors,
        rmse_m=float(math.sqrt(np.mean(np.square(errors)))),
        median_error_m=float(np.median(errors)),
        max_error_m=float(np.max(errors)),
        return_error_m=return_error,
    )


def fit_diagnostic_sim2(fit_groups: Sequence[ObservationGroup],
                        segment_medians: Dict[int, np.ndarray]) -> Sim2FitResult:
    vins = np.asarray([group_vins_xy(group, segment_medians)
                       for group in fit_groups], dtype=float)
    map_points = np.asarray([group.map_xy for group in fit_groups], dtype=float)
    vins_centroid = np.mean(vins, axis=0)
    map_centroid = np.mean(map_points, axis=0)
    vins_centered = vins - vins_centroid
    map_centered = map_points - map_centroid

    cross_covariance = vins_centered.T @ map_centered
    u_matrix, _, vt_matrix = np.linalg.svd(cross_covariance)
    rotation = vt_matrix.T @ u_matrix.T
    if np.linalg.det(rotation) < 0.0:
        vt_matrix[-1, :] *= -1.0
        rotation = vt_matrix.T @ u_matrix.T
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-10):
        raise ValueError("diagnostic_sim2 fit did not produce a proper rotation")

    rotated_vins_centered = (rotation @ vins_centered.T).T
    scale_denominator = float(np.sum(np.square(vins_centered)))
    if not math.isfinite(scale_denominator) or scale_denominator <= 0.0:
        raise ValueError("diagnostic_sim2 scale denominator is not finite and positive")
    scale = float(np.sum(rotated_vins_centered * map_centered) / scale_denominator)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("diagnostic_sim2 scale_map_per_vins is not finite and positive")

    translation = map_centroid - scale * rotation @ vins_centroid
    fitted = scale * (rotation @ vins.T).T + translation
    errors = np.linalg.norm(fitted - map_points, axis=1)
    return_xy = group_vins_xy(RETURN_GROUP, segment_medians)
    return_fitted = scale * rotation @ return_xy + translation
    return_error = float(np.linalg.norm(return_fitted - np.asarray(RETURN_GROUP.map_xy)))
    return Sim2FitResult(
        name="diagnostic_sim2",
        rotation=rotation,
        translation=translation,
        yaw_rad=float(math.atan2(rotation[1, 0], rotation[0, 0])),
        fit_groups=list(fit_groups),
        errors=errors,
        rmse_m=float(math.sqrt(np.mean(np.square(errors)))),
        median_error_m=float(np.median(errors)),
        max_error_m=float(np.max(errors)),
        return_error_m=return_error,
        scale_map_per_vins=scale,
        scale_vins_per_map=1.0 / scale,
        relative_scale_error_percent=(scale - 1.0) * 100.0,
    )


TransformFit = Union[FitResult, Sim2FitResult]


def apply_transform(fit: TransformFit, points: np.ndarray) -> np.ndarray:
    if isinstance(fit, Sim2FitResult):
        return fit.scale_map_per_vins * (fit.rotation @ points.T).T + fit.translation
    return (fit.rotation @ points.T).T + fit.translation


def transformed_group(fit: TransformFit, group: ObservationGroup,
                      segment_medians: Dict[int, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    vins_xy = group_vins_xy(group, segment_medians)
    map_xy = np.asarray(group.map_xy, dtype=float)
    fitted_xy = apply_transform(fit, vins_xy.reshape(1, 2))[0]
    return vins_xy, map_xy, fitted_xy


def write_fit_yaml(path: Path, fit: FitResult) -> None:
    payload = {
        "yaw_rad": fit.yaw_rad,
        "yaw_deg": math.degrees(fit.yaw_rad),
        "R_map_vins": fit.rotation.tolist(),
        "t_map_vins": fit.translation.tolist(),
        "rmse_m": fit.rmse_m,
        "median_error_m": fit.median_error_m,
        "max_error_m": fit.max_error_m,
        "return_error_m": fit.return_error_m,
    }
    with path.open("x") as stream:
        yaml.safe_dump(payload, stream, sort_keys=False, default_flow_style=False)


def write_sim2_yaml(path: Path, fit: Sim2FitResult,
                    segment_medians: Dict[int, np.ndarray]) -> None:
    start_fitted = transformed_group(fit, PRIMARY_GROUPS[0], segment_medians)[2]
    start_error = float(np.linalg.norm(start_fitted - np.asarray(PRIMARY_GROUPS[0].map_xy)))
    payload = {
        "fit_name": "diagnostic_sim2",
        "scale_map_per_vins": fit.scale_map_per_vins,
        "scale_vins_per_map": fit.scale_vins_per_map,
        "relative_scale_error_percent": fit.relative_scale_error_percent,
        "yaw_rad": fit.yaw_rad,
        "yaw_deg": math.degrees(fit.yaw_rad),
        "R_map_vins": fit.rotation.tolist(),
        "t_map_vins": fit.translation.tolist(),
        "rmse_m": fit.rmse_m,
        "median_error_m": fit.median_error_m,
        "max_error_m": fit.max_error_m,
        "start_error_m": start_error,
        "return_error_m": fit.return_error_m,
    }
    with path.open("x") as stream:
        yaml.safe_dump(payload, stream, sort_keys=False, default_flow_style=False)


def write_residuals(path: Path, fits: Iterable[TransformFit],
                    segment_medians: Dict[int, np.ndarray]) -> None:
    columns = (
        "fit_name", "group_name", "segment_ids", "vins_x", "vins_y",
        "map_x", "map_y", "fitted_map_x", "fitted_map_y", "error_x",
        "error_y", "error_norm",
    )
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for fit in fits:
            for group in ALL_GROUPS:
                vins_xy, map_xy, fitted_xy = transformed_group(fit, group, segment_medians)
                error = fitted_xy - map_xy
                writer.writerow({
                    "fit_name": fit.name,
                    "group_name": group.name,
                    "segment_ids": ";".join(str(value) for value in group.segment_ids),
                    "vins_x": f"{vins_xy[0]:.12g}",
                    "vins_y": f"{vins_xy[1]:.12g}",
                    "map_x": f"{map_xy[0]:.12g}",
                    "map_y": f"{map_xy[1]:.12g}",
                    "fitted_map_x": f"{fitted_xy[0]:.12g}",
                    "fitted_map_y": f"{fitted_xy[1]:.12g}",
                    "error_x": f"{error[0]:.12g}",
                    "error_y": f"{error[1]:.12g}",
                    "error_norm": f"{np.linalg.norm(error):.12g}",
                })


def write_aligned_trajectory(path: Path, original_rows: Sequence[Sequence[str]],
                             positions: np.ndarray, fit: TransformFit) -> None:
    aligned_xy = apply_transform(fit, positions[:, :2])
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(TRAJECTORY_COLUMNS + ("map_x", "map_y", "map_z_unmodified"))
        for row, map_xy, position in zip(original_rows, aligned_xy, positions):
            writer.writerow(list(row) + [
                f"{map_xy[0]:.12g}",
                f"{map_xy[1]:.12g}",
                f"{position[2]:.12g}",
            ])


def write_plot(path: Path, positions: np.ndarray, fit: TransformFit,
               segment_medians: Dict[int, np.ndarray]) -> None:
    aligned_xy = apply_transform(fit, positions[:, :2])
    figure, axis = plt.subplots(figsize=(12, 8))
    trajectory_label = ("Diagnostic Sim(2)-aligned VINS trajectory"
                        if isinstance(fit, Sim2FitResult)
                        else "Primary-aligned VINS trajectory")
    axis.plot(aligned_xy[:, 0], aligned_xy[:, 1], color="tab:blue", linewidth=1.0,
              label=trajectory_label)

    measured_route = np.asarray([
        (2.0, 3.0),
        (45.373, 3.0),
        (45.373, 25.975),
        (2.0, 25.975),
        (2.0, 3.0),
    ])
    axis.plot(measured_route[:, 0], measured_route[:, 1], color="purple",
              linestyle="--", linewidth=2.5, marker="s", markersize=4,
              zorder=2, label="Measured rectangular route")

    unique_map_points = sorted({group.map_xy for group in ALL_GROUPS})
    map_array = np.asarray(unique_map_points)
    axis.scatter(map_array[:, 0], map_array[:, 1], marker="x", s=75,
                 linewidths=2.0, color="black", label="Map control points")

    first_stop = True
    first_error = True
    segment_to_map = {
        segment_id: np.asarray(group.map_xy, dtype=float)
        for group in ALL_GROUPS for segment_id in group.segment_ids
    }
    for segment_id in range(3, 32):
        vins_xy = segment_medians[segment_id][:2]
        fitted_xy = apply_transform(fit, vins_xy.reshape(1, 2))[0]
        map_xy = segment_to_map[segment_id]
        axis.scatter(fitted_xy[0], fitted_xy[1], color="tab:orange", s=28,
                     label="Aligned stop segments" if first_stop else None)
        axis.plot([fitted_xy[0], map_xy[0]], [fitted_xy[1], map_xy[1]],
                  color="tab:red", linewidth=0.8, alpha=0.65,
                  label="Stop-to-map error" if first_error else None)
        axis.annotate(f"S{segment_id}", fitted_xy, xytext=(4, 4),
                      textcoords="offset points", fontsize=8)
        first_stop = False
        first_error = False

    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("map x [m]")
    axis.set_ylabel("map y [m]")
    if isinstance(fit, Sim2FitResult):
        axis.set_title("Diagnostic primary Sim(2) alignment: VINS trajectory and stop controls")
    else:
        axis.set_title("Primary SE(2) alignment: VINS trajectory and stop controls")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def print_fit(fit: FitResult, segment_medians: Dict[int, np.ndarray]) -> None:
    start_error = np.linalg.norm(
        transformed_group(fit, PRIMARY_GROUPS[0], segment_medians)[2] -
        np.asarray(PRIMARY_GROUPS[0].map_xy)
    )
    print(f"{fit.name} R_map_vins:")
    print(np.array2string(fit.rotation, precision=12, suppress_small=False))
    print(f"{fit.name} t_map_vins: {fit.translation[0]:.12f}, {fit.translation[1]:.12f}")
    print(f"{fit.name} yaw: {fit.yaw_rad:.12f} rad, {math.degrees(fit.yaw_rad):.12f} deg")
    print(f"{fit.name} fit errors: RMSE={fit.rmse_m:.12f} m, "
          f"median={fit.median_error_m:.12f} m, max={fit.max_error_m:.12f} m")
    print(f"{fit.name} start group error: {start_error:.12f} m")
    print(f"{fit.name} return group error: {fit.return_error_m:.12f} m")


def print_sim2_fit(fit: Sim2FitResult,
                   segment_medians: Dict[int, np.ndarray]) -> None:
    print_fit(fit, segment_medians)
    print(f"{fit.name} scale_map_per_vins: {fit.scale_map_per_vins:.12f}")
    print(f"{fit.name} scale_vins_per_map: {fit.scale_vins_per_map:.12f}")
    print(f"{fit.name} relative_scale_error_percent: "
          f"{fit.relative_scale_error_percent:.12f}%")


def write_edge_scale_diagnostics(path: Path,
                                 segment_medians: Dict[int, np.ndarray]) -> Dict[str, float]:
    edge_rows = []
    ratios = []
    for edge_index, (first, second) in enumerate(zip(ALL_GROUPS[:-1], ALL_GROUPS[1:]), start=1):
        first_vins = group_vins_xy(first, segment_medians)
        second_vins = group_vins_xy(second, segment_medians)
        map_distance = float(np.linalg.norm(np.asarray(second.map_xy) - np.asarray(first.map_xy)))
        vins_distance = float(np.linalg.norm(second_vins - first_vins))
        if (math.isfinite(map_distance) and math.isfinite(vins_distance) and
                map_distance > 0.0 and vins_distance > 0.0):
            ratio = map_distance / vins_distance
            if math.isfinite(ratio) and ratio > 0.0:
                ratios.append(ratio)
                edge_rows.append((edge_index, first.name, second.name,
                                  map_distance, vins_distance, ratio))

    if not ratios:
        raise ValueError("edge scale diagnostics contain no valid edges")
    ratio_array = np.asarray(ratios, dtype=float)
    summary = {
        "median": float(np.median(ratio_array)),
        "mean": float(np.mean(ratio_array)),
        "standard_deviation": float(np.std(ratio_array, ddof=0)),
        "minimum": float(np.min(ratio_array)),
        "maximum": float(np.max(ratio_array)),
    }
    columns = (
        "row_type", "edge_index", "from_group", "to_group", "map_distance",
        "vins_distance", "map_distance_per_vins_distance", "statistic", "value",
    )
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for edge_index, first_name, second_name, map_distance, vins_distance, ratio in edge_rows:
            writer.writerow({
                "row_type": "edge",
                "edge_index": edge_index,
                "from_group": first_name,
                "to_group": second_name,
                "map_distance": f"{map_distance:.12g}",
                "vins_distance": f"{vins_distance:.12g}",
                "map_distance_per_vins_distance": f"{ratio:.12g}",
                "statistic": "",
                "value": "",
            })
        for statistic, value in summary.items():
            writer.writerow({
                "row_type": "summary",
                "edge_index": "",
                "from_group": "",
                "to_group": "",
                "map_distance": "",
                "vins_distance": "",
                "map_distance_per_vins_distance": "",
                "statistic": statistic,
                "value": f"{value:.12g}",
            })

    print("edge scale diagnostics:")
    for edge_index, first_name, second_name, map_distance, vins_distance, ratio in edge_rows:
        print(f"  {edge_index}: {first_name} -> {second_name}: "
              f"map_distance={map_distance:.12f} m, vins_distance={vins_distance:.12f} m, "
              f"map/vins={ratio:.12f}")
    print("edge scale ratio summary (population standard deviation): "
          f"median={summary['median']:.12f}, mean={summary['mean']:.12f}, "
          f"std={summary['standard_deviation']:.12f}, min={summary['minimum']:.12f}, "
          f"max={summary['maximum']:.12f}")
    return summary


def main() -> int:
    args = parse_args()
    try:
        trajectory_path = require_input_file(args.trajectory, "trajectory")
        stops_path = require_input_file(args.stops, "stop file")
        output_dir = args.output_dir.expanduser().resolve()
        if output_dir.exists():
            raise ValueError(f"output directory already exists; refusing to overwrite: {output_dir}")

        original_rows, timestamps, positions = read_trajectory(trajectory_path)
        windows = read_stop_windows(stops_path)
        segment_medians, counts = extract_segment_medians(windows, timestamps, positions)
        primary = fit_se2("primary", PRIMARY_GROUPS, segment_medians)
        with_return = fit_se2("with_return", ALL_GROUPS, segment_medians)
        diagnostic_sim2 = fit_diagnostic_sim2(PRIMARY_GROUPS, segment_medians)

        output_dir.mkdir(parents=True, exist_ok=False)
        write_fit_yaml(output_dir / "se2_primary.yaml", primary)
        write_fit_yaml(output_dir / "se2_with_return.yaml", with_return)
        write_sim2_yaml(output_dir / "diagnostic_sim2_primary.yaml",
                        diagnostic_sim2, segment_medians)
        write_residuals(output_dir / "stop_alignment_residuals.csv",
                        (primary, with_return, diagnostic_sim2), segment_medians)
        write_aligned_trajectory(output_dir / "trajectory_aligned_primary.csv",
                                 original_rows, positions, primary)
        write_aligned_trajectory(output_dir / "trajectory_aligned_diagnostic_sim2.csv",
                                 original_rows, positions, diagnostic_sim2)
        write_plot(output_dir / "trajectory_and_stops_primary.png",
                   positions, primary, segment_medians)
        write_plot(output_dir / "trajectory_and_stops_diagnostic_sim2.png",
                   positions, diagnostic_sim2, segment_medians)
        write_edge_scale_diagnostics(output_dir / "edge_scale_diagnostics.csv",
                                     segment_medians)

        print(f"trajectory: {trajectory_path}")
        print(f"stops: {stops_path}")
        print(f"output directory: {output_dir}")
        print(f"trajectory samples: {len(original_rows)}")
        for segment_id in range(1, 32):
            print(f"S{segment_id} window samples: {counts[segment_id]}")
        print_fit(primary, segment_medians)
        print_fit(with_return, segment_medians)
        print_sim2_fit(diagnostic_sim2, segment_medians)

        start_vins = group_vins_xy(PRIMARY_GROUPS[0], segment_medians)
        return_vins = group_vins_xy(RETURN_GROUP, segment_medians)
        displacement = return_vins - start_vins
        print("S3/S4 to S29/S30/S31 relative displacement in VINS xy: "
              f"dx={displacement[0]:.12f} m, dy={displacement[1]:.12f} m, "
              f"norm={np.linalg.norm(displacement):.12f} m")
        return 0
    except (OSError, ValueError, csv.Error, np.linalg.LinAlgError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
