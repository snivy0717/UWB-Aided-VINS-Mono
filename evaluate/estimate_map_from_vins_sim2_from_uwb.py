#!/usr/bin/env python3
"""Estimate map-from-VINS SE(2)/Sim(2) from causal UWB ranges only.

Stop controls are deliberately loaded only after every UWB estimate has been
computed and frozen.  They are evaluation data, never estimator input.
"""

import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
import yaml


TRAJECTORY_FIELDS = (
    "timestamp_ns", "Px", "Py", "Pz", "Qw", "Qx", "Qy", "Qz",
    "Vx", "Vy", "Vz",
)
RAW_MEASUREMENT_ALLOWLIST = (
    "header_stamp_s", "responder_id", "measured_range_m",
)
PREFIX_SECONDS = (30, 60, 120, 180)
SLIDING_SECONDS = (30, 60, 120)
HISTORY_SIZE = 4
MAX_OPTIMIZATION_SAMPLE_COUNT = 1800
SCALE_BOUNDS = (0.5, 2.0)
YAW_INITIAL_DEG = (-180.0, -90.0, 0.0, 90.0)
SCALE_INITIAL = (0.75, 1.0, 1.25)
TRANSLATION_OFFSETS_M = ((0.0, 0.0), (10.0, 0.0), (0.0, 10.0))
LOSS_CONFIGS = (
    ("ordinary_least_squares", "linear", False),
    ("huber", "huber", False),
    ("cauchy", "cauchy", False),
    ("responder_balanced_huber", "huber", True),
)
PRIMARY_METHOD = "responder_balanced_huber"


@dataclass
class Trajectory:
    timestamps: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray


@dataclass
class Estimate:
    label: str
    model: str
    method: str
    start_ns: int
    end_ns: int
    causal: bool
    converged: bool
    failure_reason: str
    scale: float = math.nan
    yaw: float = math.nan
    translation: np.ndarray = None
    cost: float = math.nan
    optimality: float = math.nan
    condition: float = math.nan
    measurement_count: int = 0
    unique_source_count: int = 0
    responder_ids: tuple = ()
    residuals: np.ndarray = None


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Estimate causal prefix and noncausal full-range map_from_vins SE(2)/Sim(2) "
            "using Replay VINS, raw UWB ranges, anchors, lever arm, and fixed tag height."
        )
    )
    parser.add_argument("--replay-trajectory", required=True, type=Path)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--control-points", required=True, type=Path)
    parser.add_argument("--stops", required=True, type=Path)
    parser.add_argument("--start-stamp-ns", required=True, type=int)
    parser.add_argument("--end-stamp-ns", required=True, type=int)
    parser.add_argument("--tag-height-m", required=True, type=float)
    parser.add_argument("--max-age-s", required=True, type=float)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path, label):
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"{label} does not exist: {resolved}")
    return resolved


def normalize_quaternion(value, label):
    result = np.asarray(value, dtype=float)
    norm = float(np.linalg.norm(result))
    if result.shape != (4,) or not np.all(np.isfinite(result)) or norm <= 1e-12:
        raise ValueError(f"{label} is not a finite nonzero WXYZ quaternion")
    return result / norm


def quaternion_rotation(value):
    w, x, y, z = normalize_quaternion(value, "quaternion")
    return np.asarray([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def slerp(first, second, fraction):
    first = normalize_quaternion(first, "SLERP first")
    second = normalize_quaternion(second, "SLERP second")
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second, dot = -second, -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return normalize_quaternion(first + fraction*(second-first), "SLERP result")
    theta = math.acos(dot)
    sine = math.sin(theta)
    return (math.sin((1-fraction)*theta)/sine*first
            + math.sin(fraction*theta)/sine*second)


def load_trajectory(path):
    timestamps, positions, quaternions = [], [], []
    with path.open(newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream), 1):
            if len(row) == 12 and row[-1] == "":
                row = row[:-1]
            if len(row) != len(TRAJECTORY_FIELDS):
                raise ValueError(f"trajectory row {line_number} does not have exactly 11 fields")
            timestamp = int(row[0])
            values = np.asarray([float(item) for item in row[1:]], dtype=float)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"trajectory row {line_number} contains non-finite values")
            timestamps.append(timestamp)
            positions.append(values[:3])
            quaternions.append(normalize_quaternion(values[3:7], f"trajectory row {line_number}"))
    timestamps = np.asarray(timestamps, dtype=np.int64)
    if timestamps.size < 2 or np.any(np.diff(timestamps) <= 0):
        raise ValueError("trajectory timestamps must be strictly increasing")
    return Trajectory(timestamps, np.asarray(positions), np.asarray(quaternions))


def load_raw_measurements(path, start_ns, end_ns):
    rows = []
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        missing = [name for name in RAW_MEASUREMENT_ALLOWLIST if name not in header]
        if missing:
            raise ValueError("measurement CSV lacks exact raw fields: " + ", ".join(missing))
        indices = {name: header.index(name) for name in RAW_MEASUREMENT_ALLOWLIST}
        for source_index, raw in enumerate(reader):
            stamp_s = float(raw[indices["header_stamp_s"]])
            stamp_ns = int(round(stamp_s * 1e9))
            responder_id = int(raw[indices["responder_id"]])
            measured = float(raw[indices["measured_range_m"]])
            if not math.isfinite(stamp_s) or not math.isfinite(measured) or measured <= 0.0:
                continue
            if start_ns <= stamp_ns <= end_ns:
                rows.append({"source_index": source_index, "stamp_ns": stamp_ns,
                             "responder_id": responder_id, "measured_range_m": measured})
    rows.sort(key=lambda item: (item["stamp_ns"], item["source_index"]))
    if not rows:
        raise ValueError("no valid raw UWB measurement lies in the requested interval")
    return rows, tuple(header)


def load_anchors(path):
    with path.open() as stream:
        data = yaml.safe_load(stream)
    if data.get("anchor_frame") != "map":
        raise ValueError("anchor_frame must be map")
    lever = np.asarray(data.get("P_UWB_IMU"), dtype=float)
    if lever.shape != (3,) or not np.all(np.isfinite(lever)):
        raise ValueError("P_UWB_IMU must contain three finite body-frame values")
    anchors = {}
    for raw_id, raw_position in data.get("anchors", {}).items():
        responder_id = int(raw_id)
        position = np.asarray(raw_position, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError(f"anchor {responder_id} is invalid")
        anchors[responder_id] = position
    if len(anchors) < 3:
        raise ValueError("at least three finite map-frame anchors are required")
    return lever, anchors, tuple(data.keys())


def causal_pose(trajectory, source_ns, current_target_ns):
    index = int(np.searchsorted(trajectory.timestamps, source_ns, side="left"))
    if index < len(trajectory.timestamps) and int(trajectory.timestamps[index]) == source_ns:
        if source_ns > current_target_ns:
            return None
        return trajectory.positions[index], trajectory.quaternions[index]
    if index == 0 or index == len(trajectory.timestamps):
        return None
    left, right = index-1, index
    if int(trajectory.timestamps[right]) > current_target_ns:
        return None
    fraction = ((source_ns-int(trajectory.timestamps[left]))
                / float(int(trajectory.timestamps[right])-int(trajectory.timestamps[left])))
    position = ((1-fraction)*trajectory.positions[left] + fraction*trajectory.positions[right])
    return position, slerp(trajectory.quaternions[left], trajectory.quaternions[right], fraction)


def build_causal_associations(trajectory, measurements, anchors, start_ns, end_ns, max_age_s):
    histories = defaultdict(lambda: deque(maxlen=HISTORY_SIZE))
    source_pose_cache = {}
    associations, measurement_index = [], 0
    use_counts = Counter()
    update_counts = Counter()
    for trajectory_index, target_ns in enumerate(trajectory.timestamps):
        target_ns = int(target_ns)
        if target_ns < start_ns or target_ns > end_ns:
            continue
        while measurement_index < len(measurements) and measurements[measurement_index]["stamp_ns"] <= target_ns:
            item = measurements[measurement_index]
            if item["responder_id"] in anchors:
                histories[item["responder_id"]].append(item)
            measurement_index += 1
        associated_now = 0
        for responder_id in sorted(histories):
            source = histories[responder_id][-1]
            age_s = (target_ns-source["stamp_ns"])*1e-9
            if age_s < 0.0 or age_s > max_age_s:
                continue
            cache_key = source["source_index"]
            if cache_key not in source_pose_cache:
                source_pose_cache[cache_key] = causal_pose(trajectory, source["stamp_ns"], target_ns)
            pose = source_pose_cache[cache_key]
            if pose is None:
                continue
            position, quaternion = pose
            associations.append({
                "target_ns": target_ns, "trajectory_index": trajectory_index,
                "source_index": source["source_index"], "source_ns": source["stamp_ns"],
                "responder_id": responder_id, "measured_range_m": source["measured_range_m"],
                "age_s": age_s, "source_position": position.copy(),
                "source_body_rotation": quaternion_rotation(quaternion),
            })
            use_counts[source["source_index"]] += 1
            associated_now += 1
        update_counts[associated_now] += 1
    return associations, use_counts, update_counts


def arrays_from_records(records, lever, anchors):
    positions = np.asarray([row["source_position"][:2] for row in records])
    lever_vins = np.asarray([(row["source_body_rotation"] @ lever)[:2] for row in records])
    anchor_xy = np.asarray([anchors[row["responder_id"]][:2] for row in records])
    anchor_z = np.asarray([anchors[row["responder_id"]][2] for row in records])
    measured = np.asarray([row["measured_range_m"] for row in records])
    responder_ids = np.asarray([row["responder_id"] for row in records], dtype=int)
    return positions, lever_vins, anchor_xy, anchor_z, measured, responder_ids


def transform_components(parameters, model):
    yaw, tx, ty = parameters[:3]
    scale = 1.0 if model == "SE2" else math.exp(float(parameters[3]))
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]])
    return scale, rotation, np.asarray([tx, ty])


def predict(parameters, model, arrays, tag_height):
    positions, lever_vins, anchor_xy, anchor_z, _, _ = arrays
    scale, rotation, translation = transform_components(parameters, model)
    tag_xy = scale*(positions @ rotation.T) + (lever_vins @ rotation.T) + translation
    horizontal = tag_xy-anchor_xy
    return np.sqrt(np.sum(horizontal*horizontal, axis=1) + (tag_height-anchor_z)**2)


def parameter_condition(parameters, model, arrays, tag_height):
    epsilon = 1e-5
    base = predict(parameters, model, arrays, tag_height)
    jacobian = np.empty((base.size, len(parameters)))
    for column in range(len(parameters)):
        shifted = parameters.copy()
        shifted[column] += epsilon
        jacobian[:, column] = (predict(shifted, model, arrays, tag_height)-base)/epsilon
    singular = np.linalg.svd(jacobian, compute_uv=False)
    if singular[-1] <= 1e-12:
        return math.inf
    return float(singular[0]/singular[-1])


def deterministic_subset(records, maximum):
    if len(records) <= maximum:
        return records
    indices = np.unique(np.linspace(0, len(records)-1, maximum, dtype=int))
    return [records[index] for index in indices]


def initial_parameters(records, model, anchors):
    source_xy = np.asarray([row["source_position"][:2] for row in records])
    map_center = np.mean(np.asarray([anchors[key][:2] for key in sorted(anchors)]), axis=0)
    vins_center = np.mean(source_xy, axis=0)
    scale_values = (1.0,) if model == "SE2" else SCALE_INITIAL
    for yaw_deg in YAW_INITIAL_DEG:
        yaw = math.radians(yaw_deg)
        rotation = np.asarray([[math.cos(yaw), -math.sin(yaw)],
                               [math.sin(yaw), math.cos(yaw)]])
        for scale in scale_values:
            base = map_center-scale*(rotation @ vins_center)
            for offset in TRANSLATION_OFFSETS_M:
                translation = base+np.asarray(offset)
                values = [yaw, translation[0], translation[1]]
                if model == "Sim2":
                    values.append(math.log(scale))
                yield np.asarray(values, dtype=float), yaw_deg, scale, offset


def fit_one(records, model, method, scipy_loss, balanced, lever, anchors, tag_height,
            label, start_ns, end_ns, causal, trial_rows):
    responder_ids = sorted({row["responder_id"] for row in records})
    unique_sources = len({row["source_index"] for row in records})
    required_parameter_count = 3 if model == "SE2" else 4
    if len(records) < required_parameter_count or len(responder_ids) < 3:
        return Estimate(label, model, method, start_ns, end_ns, causal, False,
                        "fewer than three responders or insufficient equations",
                        measurement_count=len(records), unique_source_count=unique_sources,
                        responder_ids=tuple(responder_ids))
    coarse_records = deterministic_subset(records, MAX_OPTIMIZATION_SAMPLE_COUNT)
    coarse_arrays = arrays_from_records(coarse_records, lever, anchors)
    full_arrays = arrays_from_records(records, lever, anchors)
    counts = Counter(row["responder_id"] for row in coarse_records)
    weights = np.ones(len(coarse_records))
    if balanced:
        weights = np.asarray([math.sqrt(len(coarse_records)/(len(counts)*counts[row["responder_id"]]))
                              for row in coarse_records])
    lower = np.asarray([-math.inf, -math.inf, -math.inf]
                       + ([math.log(SCALE_BOUNDS[0])] if model == "Sim2" else []))
    upper = np.asarray([math.inf, math.inf, math.inf]
                       + ([math.log(SCALE_BOUNDS[1])] if model == "Sim2" else []))
    coarse_results = []
    for trial_index, (initial, yaw_deg, scale_initial, offset) in enumerate(
            initial_parameters(coarse_records, model, anchors)):
        def coarse_residual(parameters):
            return weights*(predict(parameters, model, coarse_arrays, tag_height)-coarse_arrays[4])
        result = least_squares(coarse_residual, initial, bounds=(lower, upper),
                               loss=scipy_loss, f_scale=1.0, max_nfev=250)
        coarse_results.append(result)
        trial_rows.append({
            "fit_label": label, "model": model, "method": method, "stage": "coarse",
            "trial_index": trial_index, "initial_yaw_deg": yaw_deg,
            "initial_scale": scale_initial, "translation_offset_x_m": offset[0],
            "translation_offset_y_m": offset[1], "sample_count": len(coarse_records),
            "success": bool(result.success), "status": int(result.status),
            "cost": float(result.cost), "optimality": float(result.optimality),
            "nfev": int(result.nfev), "message": str(result.message).replace("\n", " "),
        })
    candidates = sorted(coarse_results, key=lambda item: (not item.success, item.cost))[:2]
    full_counts = Counter(row["responder_id"] for row in records)
    full_weights = np.ones(len(records))
    if balanced:
        full_weights = np.asarray([math.sqrt(len(records)/(len(full_counts)*full_counts[row["responder_id"]]))
                                   for row in records])
    final_results = []
    for final_index, candidate in enumerate(candidates):
        def full_residual(parameters):
            return full_weights*(predict(parameters, model, full_arrays, tag_height)-full_arrays[4])
        result = least_squares(full_residual, candidate.x, bounds=(lower, upper),
                               loss=scipy_loss, f_scale=1.0, max_nfev=500)
        final_results.append(result)
        trial_rows.append({
            "fit_label": label, "model": model, "method": method, "stage": "full",
            "trial_index": final_index, "initial_yaw_deg": math.degrees(candidate.x[0]),
            "initial_scale": transform_components(candidate.x, model)[0],
            "translation_offset_x_m": "", "translation_offset_y_m": "",
            "sample_count": len(records), "success": bool(result.success),
            "status": int(result.status), "cost": float(result.cost),
            "optimality": float(result.optimality), "nfev": int(result.nfev),
            "message": str(result.message).replace("\n", " "),
        })
    best = min(final_results, key=lambda item: (not item.success, item.cost))
    scale, _, translation = transform_components(best.x, model)
    residuals = predict(best.x, model, full_arrays, tag_height)-full_arrays[4]
    boundary = model == "Sim2" and (abs(scale-SCALE_BOUNDS[0]) < 1e-5
                                     or abs(scale-SCALE_BOUNDS[1]) < 1e-5)
    condition = parameter_condition(best.x, model, full_arrays, tag_height)
    converged = bool(best.success and np.all(np.isfinite(best.x)) and not boundary
                     and math.isfinite(condition))
    reason = "" if converged else ("scale reached configured bound" if boundary
                                     else str(best.message).replace("\n", " "))
    canonical_yaw = math.atan2(math.sin(float(best.x[0])), math.cos(float(best.x[0])))
    return Estimate(label, model, method, start_ns, end_ns, causal, converged, reason,
                    scale, canonical_yaw, translation, float(best.cost),
                    float(best.optimality), condition, len(records), unique_sources,
                    tuple(responder_ids), residuals)


def estimate_set(records, label, start_ns, end_ns, causal, lever, anchors, tag_height,
                 trial_rows, methods=LOSS_CONFIGS, models=("SE2", "Sim2")):
    estimates = []
    for model in models:
        for method, scipy_loss, balanced in methods:
            estimates.append(fit_one(records, model, method, scipy_loss, balanced, lever,
                                     anchors, tag_height, label, start_ns, end_ns, causal,
                                     trial_rows))
    return estimates


def stats(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {key: math.nan for key in ("mean", "median", "rmse", "p90", "p95", "p99", "maximum")}
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "rmse": float(math.sqrt(np.mean(values*values))),
            "p90": float(np.percentile(values, 90)), "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)), "maximum": float(np.max(values))}


def estimate_row(estimate):
    residual_stats = stats(np.abs(estimate.residuals)) if estimate.residuals is not None else stats([])
    rotation = ([[math.cos(estimate.yaw), -math.sin(estimate.yaw)],
                 [math.sin(estimate.yaw), math.cos(estimate.yaw)]]
                if math.isfinite(estimate.yaw) else [[math.nan]*2]*2)
    translation = estimate.translation if estimate.translation is not None else [math.nan, math.nan]
    return {
        "fit_label": estimate.label, "model": estimate.model, "method": estimate.method,
        "causal": estimate.causal, "start_stamp_ns": estimate.start_ns,
        "end_stamp_ns": estimate.end_ns, "converged": estimate.converged,
        "failure_reason": estimate.failure_reason, "scale_map_per_vins": estimate.scale,
        "yaw_deg": math.degrees(estimate.yaw) if math.isfinite(estimate.yaw) else math.nan,
        "r00": rotation[0][0], "r01": rotation[0][1], "r10": rotation[1][0],
        "r11": rotation[1][1], "translation_x_m": translation[0],
        "translation_y_m": translation[1], "cost": estimate.cost,
        "optimality": estimate.optimality, "jacobian_condition": estimate.condition,
        "association_count": estimate.measurement_count,
        "unique_source_measurement_count": estimate.unique_source_count,
        "used_responder_ids": ";".join(map(str, estimate.responder_ids)),
        **{f"abs_residual_{key}_m": value for key, value in residual_stats.items()},
    }


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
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
        return [yaml_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def frozen_primary(estimates, label):
    matches = [item for item in estimates if item.label == label and item.model == "Sim2"
               and item.method == PRIMARY_METHOD]
    return matches[0] if matches else None


def write_transform_yaml(path, estimate, hashes):
    converged = estimate is not None and estimate.converged
    if converged:
        rotation = [[math.cos(estimate.yaw), -math.sin(estimate.yaw)],
                    [math.sin(estimate.yaw), math.cos(estimate.yaw)]]
        translation = estimate.translation.tolist()
    else:
        rotation, translation = None, None
    payload = {
        "transform_direction": "map_from_vins",
        "transform_equation": "map_xy = scale * R(yaw) * body_vins_xy + t; lever_map = R(yaw) * R_vins_body * P_UWB_IMU",
        "model": "Sim2", "scale": float(estimate.scale) if converged else None,
        "rotation_matrix": rotation,
        "yaw_deg": math.degrees(estimate.yaw) if converged else None,
        "translation_xy_m": translation,
        "estimation_start_stamp_ns": estimate.start_ns if estimate else None,
        "estimation_end_stamp_ns": estimate.end_ns if estimate else None,
        "frozen_after_estimation": True, "causal": estimate.causal if estimate else None,
        "input_hashes": hashes, "optimization_method": PRIMARY_METHOD,
        "converged": converged,
        "failure_reason": "" if converged else (estimate.failure_reason if estimate else "missing estimate"),
        "used_responder_ids": list(estimate.responder_ids) if estimate else [],
        "scale_bounds": list(SCALE_BOUNDS),
    }
    with path.open("w") as stream:
        yaml.safe_dump(payload, stream, sort_keys=False, allow_unicode=True)


def transform_tag_samples(group_observations, estimate):
    rotation = np.asarray([[math.cos(estimate.yaw), -math.sin(estimate.yaw)],
                           [math.sin(estimate.yaw), math.cos(estimate.yaw)]])
    return np.asarray([estimate.scale*(rotation @ item.tag_mean_xy)+estimate.translation
                       for item in group_observations])


def evaluate_stops(estimates, trajectory_path, stops_path, controls_path):
    # Importing is safe: that module has a guarded main and performs no I/O at import.
    import fit_vins_map_sim2_from_stop_controls as stop_fit
    trajectory = stop_fit.read_trajectory(trajectory_path)
    stops = stop_fit.read_stops(stops_path)
    lever, groups, _ = stop_fit.read_controls(controls_path)
    segments = stop_fit.extract_segments(trajectory, stops, range(3, 32), lever)
    observations = stop_fit.combine_groups(groups, segments)
    control_sim2 = stop_fit.fit_transform(observations, "sim2")
    rows = []
    group_by_segment = {segment_id: group for group in groups for segment_id in group.segment_ids}
    for estimate in estimates:
        if not estimate.converged:
            continue
        predicted = transform_tag_samples(observations, estimate)
        for index, item in enumerate(observations):
            error_xy = predicted[index]-item.group.map_xy
            rows.append({
                "fit_label": estimate.label, "model": estimate.model,
                "method": estimate.method, "evaluation_level": "control_group",
                "group_id": item.group.group_id,
                "segment_ids": ";".join(map(str, item.group.segment_ids)),
                "center_stamp_ns": (item.first_timestamp+item.last_timestamp)//2,
                "map_x": item.group.map_xy[0], "map_y": item.group.map_xy[1],
                "estimated_map_x": predicted[index, 0], "estimated_map_y": predicted[index, 1],
                "error_x_m": error_xy[0], "error_y_m": error_xy[1],
                "error_norm_m": float(np.linalg.norm(error_xy)),
            })
        rotation = np.asarray([[math.cos(estimate.yaw), -math.sin(estimate.yaw)],
                               [math.sin(estimate.yaw), math.cos(estimate.yaw)]])
        for segment_id, segment in sorted(segments.items()):
            group = group_by_segment[segment_id]
            vins_xy = np.mean(segment.tag_samples_xy, axis=0)
            predicted_xy = estimate.scale*(rotation @ vins_xy)+estimate.translation
            error_xy = predicted_xy-group.map_xy
            rows.append({
                "fit_label": estimate.label, "model": estimate.model,
                "method": estimate.method, "evaluation_level": "stop_segment",
                "group_id": group.group_id, "segment_ids": str(segment_id),
                "center_stamp_ns": (segment.actual_first_timestamp+segment.actual_last_timestamp)//2,
                "map_x": group.map_xy[0], "map_y": group.map_xy[1],
                "estimated_map_x": predicted_xy[0], "estimated_map_y": predicted_xy[1],
                "error_x_m": error_xy[0], "error_y_m": error_xy[1],
                "error_norm_m": float(np.linalg.norm(error_xy)),
            })
    return rows, observations, control_sim2, trajectory, lever


def main():
    args = build_parser().parse_args()
    if not math.isfinite(args.tag_height_m) or not math.isfinite(args.max_age_s) or args.max_age_s <= 0:
        raise ValueError("tag height must be finite and max age must be finite and positive")
    if args.end_stamp_ns <= args.start_stamp_ns:
        raise ValueError("end stamp must be later than start stamp")
    paths = {
        "replay_trajectory": require_file(args.replay_trajectory, "Replay trajectory"),
        "measurements": require_file(args.measurements, "measurement CSV"),
        "anchors": require_file(args.anchors, "anchor YAML"),
        "control_points": require_file(args.control_points, "control-point YAML"),
        "stops": require_file(args.stops, "stop CSV"),
    }
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise ValueError(f"output directory already exists; refusing overwrite: {output_dir}")
    hashes = {key: sha256_file(value) for key, value in paths.items()}
    trajectory = load_trajectory(paths["replay_trajectory"])
    measurements, measurement_header = load_raw_measurements(
        paths["measurements"], args.start_stamp_ns, args.end_stamp_ns)
    lever, anchors, anchor_keys = load_anchors(paths["anchors"])
    associations, use_counts, update_counts = build_causal_associations(
        trajectory, measurements, anchors, args.start_stamp_ns, args.end_stamp_ns,
        args.max_age_s)
    if not associations:
        raise ValueError("causal association produced no measurements")

    trial_rows, estimates = [], []
    for seconds in PREFIX_SECONDS:
        end_ns = min(args.end_stamp_ns, args.start_stamp_ns+int(seconds*1e9))
        records = [row for row in associations if row["target_ns"] <= end_ns]
        estimates.extend(estimate_set(records, f"prefix_{seconds}s", args.start_stamp_ns,
                                      end_ns, True, lever, anchors, args.tag_height_m,
                                      trial_rows))
    estimates.extend(estimate_set(associations, "full_range_noncausal",
                                  args.start_stamp_ns, args.end_stamp_ns, False,
                                  lever, anchors, args.tag_height_m, trial_rows))

    # Sliding diagnostics use a fixed robust method and deterministic starts.
    sliding_rows = []
    stride_ns = int(60e9)
    for window_seconds in SLIDING_SECONDS:
        window_ns = int(window_seconds*1e9)
        for end_ns in range(args.start_stamp_ns+window_ns, args.end_stamp_ns+1, stride_ns):
            start_ns = end_ns-window_ns
            records = [row for row in associations if start_ns <= row["target_ns"] <= end_ns]
            local_trials = []
            result = estimate_set(records, f"sliding_{window_seconds}s_{end_ns}", start_ns,
                                  end_ns, False, lever, anchors, args.tag_height_m,
                                  local_trials, methods=(LOSS_CONFIGS[-1],), models=("Sim2",))[0]
            sliding_rows.append({"window_seconds": window_seconds, **estimate_row(result)})

    # Full-range leave-one-anchor-out diagnosis, never automatic anchor rejection.
    leave_rows = []
    full_primary = frozen_primary(estimates, "full_range_noncausal")
    for responder_id in sorted(anchors):
        records = [row for row in associations if row["responder_id"] != responder_id]
        local_trials = []
        result = estimate_set(records, f"leave_out_{responder_id}", args.start_stamp_ns,
                              args.end_stamp_ns, False, lever, anchors, args.tag_height_m,
                              local_trials, methods=(LOSS_CONFIGS[-1],), models=("SE2", "Sim2"))
        for item in result:
            row = {"left_out_responder_id": responder_id, **estimate_row(item)}
            if item.converged:
                all_arrays = arrays_from_records(associations, lever, anchors)
                parameters = np.asarray([item.yaw, *item.translation]
                                        + ([math.log(item.scale)] if item.model == "Sim2" else []))
                all_residuals = predict(parameters, item.model, all_arrays, args.tag_height_m)-all_arrays[4]
                held_indices = [index for index, record in enumerate(associations)
                                if record["responder_id"] == responder_id]
                row["all_anchor_abs_residual_rmse_m"] = stats(np.abs(all_residuals))["rmse"]
                row["held_out_anchor_abs_residual_rmse_m"] = stats(
                    np.abs(all_residuals[held_indices]))["rmse"] if held_indices else math.nan
            if full_primary and full_primary.converged and item.converged and item.model == "Sim2":
                row.update({"scale_change": item.scale-full_primary.scale,
                            "yaw_change_deg": math.degrees(math.atan2(
                                math.sin(item.yaw-full_primary.yaw), math.cos(item.yaw-full_primary.yaw))),
                            "translation_change_m": float(np.linalg.norm(item.translation-full_primary.translation))})
            leave_rows.append(row)

    # From this line onward only: independent stop/control evaluation is allowed.
    primary_estimates = [item for item in estimates if item.method == PRIMARY_METHOD]
    stop_rows, group_observations, control_fit, evaluation_trajectory, evaluation_lever = evaluate_stops(
        primary_estimates, paths["replay_trajectory"], paths["stops"], paths["control_points"])
    comparison_rows, location_rows = [], []
    control_yaw = math.atan2(control_fit.rotation[1, 0], control_fit.rotation[0, 0])
    for estimate in primary_estimates:
        matching = [row for row in stop_rows if row["fit_label"] == estimate.label
                    and row["model"] == estimate.model
                    and row["evaluation_level"] == "control_group"]
        if not matching:
            comparison_rows.append({
                "fit_label": estimate.label, "model": estimate.model,
                "converged": False, "failure_reason": estimate.failure_reason,
                "uwb_scale": estimate.scale, "control_fit_scale": control_fit.scale,
            })
            continue
        errors = np.asarray([row["error_norm_m"] for row in matching])
        overall = stats(errors)
        split_ns = args.start_stamp_ns+int(0.6*(args.end_stamp_ns-args.start_stamp_ns))
        early = stats([row["error_norm_m"] for row in matching
                       if int(row["center_stamp_ns"]) <= split_ns])
        late = stats([row["error_norm_m"] for row in matching
                      if int(row["center_stamp_ns"]) > split_ns])
        start_row = next(row for row in matching if row["group_id"] == "G01")
        return_row = next(row for row in matching if row["group_id"] == "G13")
        comparison_rows.append({
            "fit_label": estimate.label, "model": estimate.model,
            "converged": True, "failure_reason": "",
            "uwb_scale": estimate.scale, "control_fit_scale": control_fit.scale,
            "scale_difference": estimate.scale-control_fit.scale,
            "yaw_difference_deg": math.degrees(math.atan2(
                math.sin(estimate.yaw-control_yaw), math.cos(estimate.yaw-control_yaw))),
            "translation_difference_m": float(np.linalg.norm(estimate.translation-control_fit.translation)),
            **{f"stop_error_{key}_m": value for key, value in overall.items()},
            **{f"first_60_percent_error_{key}_m": value for key, value in early.items()},
            **{f"last_40_percent_error_{key}_m": value for key, value in late.items()},
            "start_G01_error_m": start_row["error_norm_m"],
            "return_G13_error_m": return_row["error_norm_m"],
            "start_return_predicted_closure_m": math.hypot(
                start_row["estimated_map_x"]-return_row["estimated_map_x"],
                start_row["estimated_map_y"]-return_row["estimated_map_y"]),
        })
        by_location = defaultdict(list)
        for row in matching:
            by_location[(row["map_x"], row["map_y"])].append(row["error_norm_m"])
        for location, values in sorted(by_location.items()):
            location_rows.append({"fit_label": estimate.label, "model": estimate.model,
                                  "map_x": location[0], "map_y": location[1],
                                  **{f"error_{key}_m": value for key, value in stats(values).items()}})

    # Per-anchor residuals use frozen parameters and the same estimator records.
    anchor_residual_rows = []
    for estimate in primary_estimates:
        if not estimate.converged:
            continue
        selected = [row for row in associations if row["target_ns"] >= estimate.start_ns]
        residuals = predict(np.asarray([estimate.yaw, *estimate.translation]
                                       + ([math.log(estimate.scale)] if estimate.model == "Sim2" else [])),
                            estimate.model, arrays_from_records(selected, lever, anchors),
                            args.tag_height_m)-np.asarray([row["measured_range_m"] for row in selected])
        grouped = defaultdict(list)
        for row, residual in zip(selected, residuals):
            phase = "estimation_window" if row["target_ns"] <= estimate.end_ns else "frozen_future"
            grouped[(phase, row["responder_id"])].append(float(residual))
        for (phase, responder_id), values in sorted(grouped.items()):
            anchor_residual_rows.append({"fit_label": estimate.label, "model": estimate.model,
                                         "evaluation_phase": phase,
                                         "responder_id": responder_id, "count": len(values),
                                         **{f"abs_residual_{key}_m": value for key, value in stats(np.abs(values)).items()},
                                         "mean_signed_residual_m": float(np.mean(values))})

    output_dir.mkdir(parents=True)
    fit_rows = [estimate_row(item) for item in estimates]
    write_csv(output_dir/"uwb_sim2_prefix_fit_results.csv", fit_rows)
    write_csv(output_dir/"uwb_sim2_optimizer_trials.csv", trial_rows)
    write_csv(output_dir/"uwb_sim2_per_anchor_residuals.csv", anchor_residual_rows)
    write_csv(output_dir/"uwb_sim2_leave_one_anchor_out.csv", leave_rows)
    write_csv(output_dir/"uwb_sim2_sliding_window_results.csv", sliding_rows)
    write_csv(output_dir/"uwb_sim2_stop_evaluation.csv", stop_rows)
    write_csv(output_dir/"uwb_sim2_map_location_statistics.csv", location_rows)
    write_csv(output_dir/"uwb_sim2_comparison_to_control_fit.csv", comparison_rows)
    for seconds in PREFIX_SECONDS:
        write_transform_yaml(output_dir/f"map_from_vins_uwb_prefix_{seconds}s.yaml",
                             frozen_primary(estimates, f"prefix_{seconds}s"), hashes)
    write_transform_yaml(output_dir/"map_from_vins_uwb_full_range_noncausal.yaml",
                         full_primary, hashes)

    summary = {
        "inputs": {key: str(value) for key, value in paths.items()},
        "input_hashes": hashes,
        "trajectory_fields": list(TRAJECTORY_FIELDS),
        "measurement_csv_actual_header": list(measurement_header),
        "measurement_fields_read_by_estimator": list(RAW_MEASUREMENT_ALLOWLIST),
        "prohibited_derived_measurement_fields_used": [],
        "anchor_yaml_keys": list(anchor_keys),
        "transform_direction": "map_from_vins",
        "lever_convention": "P_UWB_IMU is body/IMU-origin to UWB tag, expressed in body; lever is rotated but never Sim2-scaled",
        "association": {"history_size_per_responder": HISTORY_SIZE,
                        "latest_past_only": True, "max_age_s": args.max_age_s,
                        "same_source_may_be_reused": True,
                        "source_pose_right_bracket_must_not_exceed_current_target": True,
                        "association_count": len(associations),
                        "unique_used_source_count": len(use_counts),
                        "reused_source_count": sum(count > 1 for count in use_counts.values()),
                        "reuse_instances_beyond_first": sum(max(0, count-1) for count in use_counts.values()),
                        "updates_by_associated_anchor_count": dict(sorted(update_counts.items()))},
        "optimization": {"losses": [item[0] for item in LOSS_CONFIGS], "robust_f_scale_m": 1.0,
                         "primary_method": PRIMARY_METHOD,
                         "yaw_initial_deg": list(YAW_INITIAL_DEG),
                         "scale_initial": list(SCALE_INITIAL),
                         "translation_offsets_m": [list(item) for item in TRANSLATION_OFFSETS_M],
                         "scale_bounds": list(SCALE_BOUNDS),
                         "deterministic_coarse_sample_cap": MAX_OPTIMIZATION_SAMPLE_COUNT},
        "control_evaluation_loaded_only_after_all_estimates_frozen": True,
        "control_fit_is_posthoc_reference_not_truth": True,
        "control_fit_sim2": {"scale": control_fit.scale,
                             "yaw_deg": math.degrees(control_yaw),
                             "rotation": control_fit.rotation.tolist(),
                             "translation": control_fit.translation.tolist()},
        "fits": fit_rows,
        "failed_fits": [row for row in fit_rows if not row["converged"]],
    }
    with (output_dir/"uwb_sim2_estimation_summary.yaml").open("w") as stream:
        yaml.safe_dump(yaml_safe(summary), stream, sort_keys=False, allow_unicode=True)

    # Diagnostics plots.
    converged = [row for row in fit_rows if row["converged"] and row["method"] == PRIMARY_METHOD]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    x = np.arange(len(converged)); labels = [row["fit_label"]+" "+row["model"] for row in converged]
    for axis, key, title in zip(axes.flat, ("scale_map_per_vins", "yaw_deg", "translation_x_m", "translation_y_m"),
                                ("Scale", "Yaw (deg)", "Translation x (m)", "Translation y (m)")):
        axis.plot(x, [row[key] for row in converged], "o-"); axis.set_title(title); axis.grid(True)
        axis.set_xticks(x); axis.set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
    figure.tight_layout(); figure.savefig(output_dir/"uwb_sim2_parameters_vs_time.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 5))
    if full_primary and full_primary.converged:
        parameters = np.asarray([full_primary.yaw, *full_primary.translation, math.log(full_primary.scale)])
        residuals = predict(parameters, "Sim2", arrays_from_records(associations, lever, anchors),
                            args.tag_height_m)-np.asarray([row["measured_range_m"] for row in associations])
        for responder_id in sorted({row["responder_id"] for row in associations}):
            indices = [index for index, row in enumerate(associations) if row["responder_id"] == responder_id]
            indices = indices[::max(1, len(indices)//1500)]
            axis.scatter([(associations[index]["target_ns"]-args.start_stamp_ns)*1e-9 for index in indices],
                         [residuals[index] for index in indices], s=3, alpha=0.45, label=str(responder_id))
    axis.set_title("Full-range frozen Sim(2) UWB residual versus time"); axis.set_xlabel("time from start (s)")
    axis.set_ylabel("predicted - measured (m)"); axis.grid(True); axis.legend(); figure.tight_layout()
    figure.savefig(output_dir/"uwb_sim2_residual_vs_time.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 5))
    for model in ("SE2", "Sim2"):
        selected = [row for row in comparison_rows
                    if row["model"] == model and "stop_error_rmse_m" in row]
        axis.plot(range(len(selected)), [row["stop_error_rmse_m"] for row in selected], "o-", label=model)
    axis.set_title("Independent stop error after each frozen UWB estimate"); axis.set_ylabel("RMSE (m)")
    axis.grid(True); axis.legend(); figure.tight_layout(); figure.savefig(output_dir/"uwb_sim2_stop_error_by_prefix.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5))
    selected = [row for row in leave_rows if row["model"] == "Sim2" and row["converged"]]
    axis.bar([str(row["left_out_responder_id"]) for row in selected], [row.get("translation_change_m", math.nan) for row in selected])
    axis.set_title("Leave-one-anchor-out translation sensitivity"); axis.set_xlabel("removed responder")
    axis.set_ylabel("translation change (m)"); axis.grid(True, axis="y"); figure.tight_layout()
    figure.savefig(output_dir/"uwb_sim2_leave_one_anchor_out.png", dpi=160); plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 7))
    map_points = np.asarray([item.group.map_xy for item in group_observations])
    axis.scatter(map_points[:, 0], map_points[:, 1], marker="x", s=70, label="stop controls")
    for estimate in primary_estimates:
        if estimate.converged and estimate.model == "Sim2" and estimate.label in ("prefix_180s", "full_range_noncausal"):
            rotation = np.asarray([[math.cos(estimate.yaw), -math.sin(estimate.yaw)],
                                   [math.sin(estimate.yaw), math.cos(estimate.yaw)]])
            step = max(1, len(evaluation_trajectory.timestamps)//5000)
            indices = range(0, len(evaluation_trajectory.timestamps), step)
            tag_points = []
            for index in indices:
                lever_vins = (quaternion_rotation(evaluation_trajectory.quaternions[index])
                              @ evaluation_lever)[:2]
                tag_points.append(estimate.scale*(rotation @ evaluation_trajectory.positions[index, :2])
                                  + rotation @ lever_vins + estimate.translation)
            tag_points = np.asarray(tag_points)
            axis.plot(tag_points[:, 0], tag_points[:, 1], linewidth=1.0, label=estimate.label)
    axis.set_aspect("equal", adjustable="box"); axis.grid(True); axis.legend(); axis.set_xlabel("map x (m)")
    axis.set_ylabel("map y (m)"); axis.set_title("Posthoc stop-control comparison")
    figure.tight_layout(); figure.savefig(output_dir/"uwb_sim2_trajectory_map_comparison.png", dpi=160); plt.close(figure)

    print("Input hashes:")
    for key, value in hashes.items(): print(f"  {key}: {value}")
    print("Raw UWB fields read:", ", ".join(RAW_MEASUREMENT_ALLOWLIST))
    print("Associations:", len(associations), "unique sources:", len(use_counts))
    for row in fit_rows:
        if row["method"] == PRIMARY_METHOD:
            print(row["fit_label"], row["model"], "converged=", row["converged"],
                  "scale=", row["scale_map_per_vins"], "yaw_deg=", row["yaw_deg"],
                  "t=", (row["translation_x_m"], row["translation_y_m"]),
                  "UWB_abs_RMSE=", row["abs_residual_rmse_m"])
    print("Output directory:", output_dir)


if __name__ == "__main__":
    main()
