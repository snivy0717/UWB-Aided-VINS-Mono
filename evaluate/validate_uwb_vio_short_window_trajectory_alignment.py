#!/usr/bin/env python3
"""Validate short-window UWB-position/VIO trajectory alignment in map XY.

The UWB trajectory is estimated from ranges and map anchors before stop-control
data are loaded. Stop controls are used only for post-fit evaluation.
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


TRAJECTORY_FIELDS = ("timestamp_ns", "Px", "Py", "Pz", "Qw", "Qx", "Qy", "Qz",
                     "Vx", "Vy", "Vz")
UWB_FIELDS = ("phone_timestamp_ns", "phone_timestamp_s", "host_timestamp_s",
              "embedded_timestamp_ms", "embedded_unwrapped_ms", "responder_id",
              "range_status", "precision_range_m", "precision_range_error_m",
              "noise", "vpeak", "snr_db")
STOP_FIELDS = ("segment_id", "start_idx", "end_idx", "sample_count", "duration_s",
               "center_idx", "start_timestamp", "center_timestamp", "end_timestamp",
               "start_time_from_trajectory_s", "center_time_from_trajectory_s",
               "end_time_from_trajectory_s", "mean_x", "mean_y", "mean_z",
               "std_x", "std_y", "std_z")
PREFIX_SECONDS = (30, 60, 120, 180)
SLIDING_SECONDS = (30, 60, 120)
SLIDING_STRIDE_SECONDS = 60
HISTORY_SIZE = 4
SCALE_BOUNDS = (0.5, 2.0)
HUBER_F_SCALE_M = 1.0
ALIGNMENT_METHODS = ("ordinary_least_squares", "huber",
                     "responder_source_combination_balanced_huber")
PRIMARY_METHOD = "responder_source_combination_balanced_huber"


@dataclass
class Trajectory:
    stamps: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--trajectory", required=True, type=Path)
    value.add_argument("--uwb", required=True, type=Path)
    value.add_argument("--stops", required=True, type=Path)
    value.add_argument("--controls", required=True, type=Path)
    value.add_argument("--anchors", required=True, type=Path)
    value.add_argument("--current-d-summary", required=True, type=Path)
    value.add_argument("--tag-height-m", required=True, type=float)
    value.add_argument("--max-age-s", required=True, type=float)
    value.add_argument("--output-dir", required=True, type=Path)
    value.add_argument("--overwrite", action="store_true",
                       help="Allow replacement of files in an existing output directory.")
    return value


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_vector(value, size, label):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{label} must contain {size} finite values")
    return result


def normalize_quaternion(value):
    result = finite_vector(value, 4, "WXYZ quaternion")
    norm = float(np.linalg.norm(result))
    if norm <= 1e-12:
        raise ValueError("quaternion norm is zero")
    return result / norm


def quaternion_rotation(value):
    w, x, y, z = normalize_quaternion(value)
    return np.asarray([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                       [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                       [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def load_trajectory(path):
    stamps, positions, quaternions = [], [], []
    column_counts = Counter()
    with path.open(newline="") as stream:
        for line_number, row in enumerate(csv.reader(stream), 1):
            column_counts[len(row)] += 1
            if len(row) == 12 and row[-1] == "":
                row = row[:-1]
            if len(row) != 11:
                raise ValueError(f"trajectory line {line_number} does not have 11 fields")
            stamp = int(row[0])
            numeric = finite_vector([float(item) for item in row[1:]], 10,
                                    f"trajectory line {line_number}")
            stamps.append(stamp); positions.append(numeric[:3])
            quaternions.append(normalize_quaternion(numeric[3:7]))
    stamps = np.asarray(stamps, dtype=np.int64)
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
        raise ValueError("trajectory timestamps must be strictly increasing")
    return (Trajectory(stamps, np.asarray(positions), np.asarray(quaternions)),
            dict(sorted(column_counts.items())))


def load_uwb(path, anchors):
    measurements = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != UWB_FIELDS:
            raise ValueError("UWB CSV header does not exactly match the aligned text3 schema")
        for index, row in enumerate(reader, 1):
            stamp = int(row["phone_timestamp_ns"])
            responder = int(row["responder_id"])
            status = int(row["range_status"])
            measured = float(row["precision_range_m"])
            if responder not in anchors or status != 0 or not math.isfinite(measured) or measured <= 0:
                continue
            measurements.append({"source_row": index, "stamp_ns": stamp,
                                 "responder_id": responder, "measured_range_m": measured,
                                 "range_error_m": float(row["precision_range_error_m"]),
                                 "noise": int(row["noise"]), "vpeak": int(row["vpeak"]),
                                 "snr_db": float(row["snr_db"])})
    measurements.sort(key=lambda item: (item["stamp_ns"], item["source_row"]))
    if not measurements:
        raise ValueError("no valid known-anchor UWB measurements")
    return measurements


def load_anchors(path):
    data = yaml.safe_load(path.read_text())
    if data.get("anchor_frame") != "map":
        raise ValueError("anchor_frame must be map")
    lever = finite_vector(data.get("P_UWB_IMU"), 3, "P_UWB_IMU")
    anchors = {int(key): finite_vector(value, 3, f"anchor {key}")
               for key, value in data.get("anchors", {}).items()}
    if len(anchors) < 3:
        raise ValueError("at least three anchors are required")
    return data, anchors, lever


def load_stops(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != STOP_FIELDS:
            raise ValueError("stop CSV header mismatch")
        rows = {int(row["segment_id"]): row for row in reader}
    return rows


def load_controls(path, lever):
    data = yaml.safe_load(path.read_text())
    if data.get("coordinate_frame") != "map" or data.get("coordinate_dimension") != "xy":
        raise ValueError("control coordinates must be map XY")
    if not np.array_equal(finite_vector(data.get("P_UWB_IMU"), 3, "control P_UWB_IMU"), lever):
        raise ValueError("anchor and control lever definitions differ")
    groups = {}
    for raw in data.get("control_groups", []):
        groups[raw["group_id"]] = {"segments": tuple(int(x) for x in raw["segment_ids"]),
                                    "map_xy": finite_vector(raw["map_xy_m"], 2, raw["group_id"])}
    expected = tuple(f"G{index:02d}" for index in range(1, 12))
    if tuple(groups) != expected:
        raise ValueError("text3 controls must contain ordered G01 through G11")
    if tuple(segment for group in groups.values() for segment in group["segments"]) != tuple(range(6, 17)):
        raise ValueError("text3 controls must cover S6 through S16 exactly")
    return data, groups


def pose_at_exact_trajectory_index(trajectory, index):
    return trajectory.positions[index], trajectory.quaternions[index]


def range_residual(point, selected, anchors, tag_height):
    point = np.asarray(point, dtype=float)
    values = []
    for item in selected:
        anchor = anchors[item["responder_id"]]
        predicted = math.sqrt(float(np.sum((point-anchor[:2])**2))
                              + (tag_height-anchor[2])**2)
        values.append(predicted-item["measured_range_m"])
    return np.asarray(values)


def position_geometry(selected, anchors, point, tag_height):
    jacobian = []
    for item in selected:
        anchor = anchors[item["responder_id"]]
        delta = point-anchor[:2]
        distance = math.sqrt(float(delta @ delta)+(tag_height-anchor[2])**2)
        jacobian.append(delta/max(distance, 1e-12))
    jacobian = np.asarray(jacobian)
    singular = np.linalg.svd(jacobian, compute_uv=False)
    rank = int(np.linalg.matrix_rank(jacobian))
    condition = math.inf if len(singular) < 2 or singular[-1] <= 1e-12 else float(singular[0]/singular[-1])
    information = jacobian.T @ jacobian
    gdop = math.inf
    if rank == 2:
        gdop = float(math.sqrt(np.trace(np.linalg.inv(information))))
    return rank, singular, condition, gdop


def solve_uwb_position(selected, anchors, tag_height, loss, previous=None):
    anchor_center = np.mean([anchors[item["responder_id"]][:2] for item in selected], axis=0)
    initials = [anchor_center]
    if previous is not None and np.all(np.isfinite(previous)):
        initials.insert(0, np.asarray(previous, dtype=float))
    results = []
    for initial in initials:
        result = least_squares(lambda point: range_residual(point, selected, anchors, tag_height),
                               initial, loss=loss, f_scale=HUBER_F_SCALE_M, max_nfev=200)
        raw = range_residual(result.x, selected, anchors, tag_height)
        objective = float(np.sum(raw*raw)) if loss == "linear" else float(result.cost*2)
        results.append((not result.success, objective, result))
    _, _, best = min(results, key=lambda item: (item[0], item[1], tuple(item[2].x)))
    residual = range_residual(best.x, selected, anchors, tag_height)
    rank, singular, condition, gdop = position_geometry(selected, anchors, best.x, tag_height)
    converged = bool(best.success and np.all(np.isfinite(best.x)) and rank == 2)
    return {"converged": converged, "point": best.x, "residual": residual,
            "rmse": float(math.sqrt(np.mean(residual*residual))),
            "median_abs": float(np.median(np.abs(residual))),
            "maximum_abs": float(np.max(np.abs(residual))), "rank": rank,
            "singular": singular, "condition": condition, "gdop": gdop,
            "nfev": int(best.nfev), "status": int(best.status),
            "message": str(best.message).replace("\n", " "),
            "initial_kind": "previous_success" if previous is not None
                            and np.array_equal(initials[0], previous) else "anchor_centroid"}


def build_uwb_trajectory(trajectory, measurements, anchors, tag_height, max_age_s):
    histories = defaultdict(lambda: deque(maxlen=HISTORY_SIZE))
    cursor = 0; previous_ols = None; previous_huber = None
    rows = []; responder_use = Counter(); anchor_count_attempts = Counter(); anchor_count_success = Counter()
    for index, target_ns_raw in enumerate(trajectory.stamps):
        target_ns = int(target_ns_raw)
        while cursor < len(measurements) and measurements[cursor]["stamp_ns"] <= target_ns:
            histories[measurements[cursor]["responder_id"]].append(measurements[cursor]); cursor += 1
        selected = []
        for responder in sorted(histories):
            source = histories[responder][-1]
            age = (target_ns-source["stamp_ns"])*1e-9
            if 0 <= age <= max_age_s:
                selected.append({**source, "age_s": age})
        anchor_count_attempts[len(selected)] += 1
        if len(selected) < 3:
            continue
        combo = tuple((item["responder_id"], item["stamp_ns"]) for item in selected)
        ols = solve_uwb_position(selected, anchors, tag_height, "linear", previous_ols)
        huber = solve_uwb_position(selected, anchors, tag_height, "huber", previous_huber)
        if ols["converged"]: previous_ols = ols["point"].copy()
        if huber["converged"]: previous_huber = huber["point"].copy()
        success = huber["converged"]
        anchor_count_success[len(selected)] += int(success)
        if success:
            responder_use.update(item["responder_id"] for item in selected)
        row = {"target_timestamp_ns": target_ns, "trajectory_index": index,
               "anchor_count": len(selected),
               "responder_ids": ";".join(str(item["responder_id"]) for item in selected),
               "source_timestamps_ns": ";".join(str(item["stamp_ns"]) for item in selected),
               "source_ages_s": ";".join(repr(item["age_s"]) for item in selected),
               "selected_ranges_m": ";".join(repr(item["measured_range_m"]) for item in selected),
               "selected_range_errors_m": ";".join(repr(item["range_error_m"]) for item in selected),
               "selected_noise": ";".join(str(item["noise"]) for item in selected),
               "selected_vpeak": ";".join(str(item["vpeak"]) for item in selected),
               "selected_snr_db": ";".join(repr(item["snr_db"]) for item in selected),
               "source_combination": ";".join(f'{item["responder_id"]}:{item["stamp_ns"]}' for item in selected),
               "huber_converged": int(huber["converged"]), "huber_x": huber["point"][0],
               "huber_y": huber["point"][1], "huber_rmse_m": huber["rmse"],
               "huber_median_abs_residual_m": huber["median_abs"],
               "huber_max_abs_residual_m": huber["maximum_abs"],
               "ols_converged": int(ols["converged"]), "ols_x": ols["point"][0],
               "ols_y": ols["point"][1], "ols_rmse_m": ols["rmse"],
               "ols_median_abs_residual_m": ols["median_abs"],
               "ols_max_abs_residual_m": ols["maximum_abs"],
               "geometry_rank": huber["rank"],
               "geometry_singular_values": ";".join(repr(float(x)) for x in huber["singular"]),
               "geometry_condition": huber["condition"], "geometry_gdop": huber["gdop"],
               "huber_status": huber["status"], "huber_nfev": huber["nfev"],
               "huber_message": huber["message"]}
        rows.append(row)
    return rows, anchor_count_attempts, anchor_count_success, responder_use


def distinct_successful(rows):
    seen = set(); result = []
    for row in rows:
        if not row["huber_converged"]:
            continue
        key = row["source_combination"]
        if key in seen:
            continue
        seen.add(key); result.append(row)
    return result


def rotation2(yaw):
    return np.asarray([[math.cos(yaw), -math.sin(yaw)],
                       [math.sin(yaw), math.cos(yaw)]])


def alignment_arrays(records, trajectory, lever):
    indices = np.asarray([row["trajectory_index"] for row in records], dtype=int)
    body = trajectory.positions[indices, :2]
    lever_vins = np.asarray([(quaternion_rotation(trajectory.quaternions[index]) @ lever)[:2]
                            for index in indices])
    uwb = np.asarray([[row["huber_x"], row["huber_y"]] for row in records])
    combos = [tuple(int(x.split(":")[0]) for x in row["source_combination"].split(";"))
              for row in records]
    return body, lever_vins, uwb, combos


def centered_initial(body, lever_vins, uwb, model):
    approximate_tag = body+lever_vins
    source_center = np.mean(approximate_tag, axis=0); target_center = np.mean(uwb, axis=0)
    source = approximate_tag-source_center; target = uwb-target_center
    u, singular, vt = np.linalg.svd(source.T @ target)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1; rotation = vt.T @ u.T
    scale = 1.0
    if model == "Sim2":
        denominator = float(np.sum(source*source))
        scale = float(np.sum(singular)/denominator) if denominator > 1e-12 else 1.0
        scale = float(np.clip(scale, SCALE_BOUNDS[0], SCALE_BOUNDS[1]))
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    translation = target_center-scale*(rotation @ np.mean(body, axis=0))-(rotation @ np.mean(lever_vins, axis=0))
    return np.asarray([yaw, translation[0], translation[1]]
                      + ([math.log(scale)] if model == "Sim2" else [])), singular


def alignment_prediction(parameters, model, body, lever_vins):
    yaw, tx, ty = parameters[:3]
    scale = 1.0 if model == "SE2" else math.exp(float(parameters[3]))
    rotation = rotation2(yaw)
    return scale*(body @ rotation.T)+(lever_vins @ rotation.T)+[tx, ty]


def fit_alignment(records, trajectory, lever, model, method, label, start_ns, end_ns, causal):
    empty = {"fit_label": label, "model": model, "method": method,
             "start_stamp_ns": start_ns, "end_stamp_ns": end_ns, "causal": int(causal),
             "converged": 0, "failure_reason": "insufficient distinct source combinations"}
    parameter_count = 3 if model == "SE2" else 4
    if len(records) < parameter_count:
        return empty, []
    body, lever_vins, uwb, combos = alignment_arrays(records, trajectory, lever)
    initial, centered_singular = centered_initial(body, lever_vins, uwb, model)
    combo_counts = Counter(combos)
    weights = np.ones(len(records))
    if method == PRIMARY_METHOD:
        weights = np.asarray([math.sqrt(len(records)/(len(combo_counts)*combo_counts[value]))
                              for value in combos])
    loss = "linear" if method == "ordinary_least_squares" else "huber"
    lower = [-math.inf, -math.inf, -math.inf]
    upper = [math.inf, math.inf, math.inf]
    if model == "Sim2":
        lower.append(math.log(SCALE_BOUNDS[0])); upper.append(math.log(SCALE_BOUNDS[1]))
    def residual(parameters):
        return (weights[:, None]*(alignment_prediction(parameters, model, body, lever_vins)-uwb)).ravel()
    result = least_squares(residual, initial, bounds=(lower, upper), loss=loss,
                           f_scale=HUBER_F_SCALE_M, max_nfev=1000)
    predicted = alignment_prediction(result.x, model, body, lever_vins)
    errors = np.linalg.norm(predicted-uwb, axis=1)
    scale = 1.0 if model == "SE2" else math.exp(float(result.x[3]))
    boundary = model == "Sim2" and min(abs(scale-SCALE_BOUNDS[0]),
                                        abs(scale-SCALE_BOUNDS[1])) <= 1e-5
    centered = body-np.mean(body, axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    rank = int(np.linalg.matrix_rank(centered))
    condition = math.inf if len(singular) < 2 or singular[-1] <= 1e-12 else float(singular[0]/singular[-1])
    converged = bool(result.success and np.all(np.isfinite(result.x)) and rank == 2 and not boundary)
    failure = "" if converged else ("scale boundary reached" if boundary else
                                     "centered trajectory rank deficient" if rank < 2 else str(result.message))
    row = {**empty, "converged": int(converged), "failure_reason": failure,
           "pair_count": len(records), "distinct_source_combination_count": len(combo_counts),
           "vins_motion_span_m": float(np.linalg.norm(np.ptp(body, axis=0))),
           "uwb_motion_span_m": float(np.linalg.norm(np.ptp(uwb, axis=0))),
           "centered_rank": rank,
           "centered_singular_values": ";".join(repr(float(x)) for x in singular),
           "centered_condition": condition, "scale_map_per_vins": scale,
           "yaw_rad": math.atan2(math.sin(float(result.x[0])), math.cos(float(result.x[0]))),
           "yaw_deg": math.degrees(math.atan2(math.sin(float(result.x[0])), math.cos(float(result.x[0])))),
           "translation_x_m": float(result.x[1]), "translation_y_m": float(result.x[2]),
           "rmse_m": float(math.sqrt(np.mean(errors*errors))),
           "median_error_m": float(np.median(errors)), "maximum_error_m": float(np.max(errors)),
           "scale_boundary_reached": int(boundary), "optimizer_status": int(result.status),
           "optimizer_nfev": int(result.nfev), "optimizer_cost": float(result.cost),
           "preliminary_centered_cross_singular_values": ";".join(repr(float(x)) for x in centered_singular)}
    trial = {"fit_label": label, "model": model, "method": method,
             "initial_parameters": ";".join(repr(float(x)) for x in initial),
             "final_parameters": ";".join(repr(float(x)) for x in result.x),
             "success": int(result.success), "status": int(result.status),
             "nfev": int(result.nfev), "cost": float(result.cost),
             "message": str(result.message).replace("\n", " ")}
    return row, [trial]


def fit_set(records, trajectory, lever, label, start_ns, end_ns, causal,
            models=("SE2", "Sim2"), methods=ALIGNMENT_METHODS):
    fits, trials = [], []
    for model in models:
        for method in methods:
            fit, local = fit_alignment(records, trajectory, lever, model, method,
                                       label, start_ns, end_ns, causal)
            fits.append(fit); trials.extend(local)
    return fits, trials


def transform_tag(position, quaternion, lever, fit):
    rotation = rotation2(float(fit["yaw_rad"]))
    lever_vins = (quaternion_rotation(quaternion) @ lever)[:2]
    body = float(fit["scale_map_per_vins"])*(rotation @ position[:2])
    return body+rotation @ lever_vins+[float(fit["translation_x_m"]), float(fit["translation_y_m"])]


def metric(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {key: math.nan for key in ("mean", "median", "rmse", "p90", "maximum")}
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "rmse": float(math.sqrt(np.mean(values*values))),
            "p90": float(np.percentile(values, 90)), "maximum": float(np.max(values))}


def stop_observations(trajectory, stops, groups, lever):
    observations = {}
    segment_to_group = {segment: group_id for group_id, group in groups.items()
                        for segment in group["segments"]}
    for segment in range(6, 17):
        stop = stops[segment]
        start, end = int(stop["start_timestamp"]), int(stop["end_timestamp"])
        indices = np.flatnonzero((trajectory.stamps >= start) & (trajectory.stamps <= end))
        if not len(indices):
            raise ValueError(f"S{segment} contains no VINS samples")
        body = trajectory.positions[indices]
        tag = np.asarray([body[pos]+quaternion_rotation(trajectory.quaternions[index]) @ lever
                          for pos, index in enumerate(indices)])
        observations[segment] = {"indices": indices, "body_mean": np.mean(body[:, :2], axis=0),
                                 "tag_mean": np.mean(tag[:, :2], axis=0),
                                 "group_id": segment_to_group[segment],
                                 "map_xy": groups[segment_to_group[segment]]["map_xy"]}
    return observations


def evaluate_fit(fit, trajectory, observations, lever):
    rows = []
    for segment, observation in sorted(observations.items()):
        for index in observation["indices"]:
            predicted = transform_tag(trajectory.positions[index], trajectory.quaternions[index], lever, fit)
            error = float(np.linalg.norm(predicted-observation["map_xy"]))
            rows.append({"fit_label": fit["fit_label"], "model": fit["model"],
                         "method": fit["method"], "causal": fit["causal"],
                         "freeze_stamp_ns": fit["end_stamp_ns"],
                         "target_timestamp_ns": int(trajectory.stamps[index]),
                         "phase": "after_freeze" if int(trajectory.stamps[index]) > int(fit["end_stamp_ns"])
                                  else "before_or_during_freeze",
                         "segment_id": segment, "group_id": observation["group_id"],
                         "map_x": observation["map_xy"][0], "map_y": observation["map_xy"][1],
                         "predicted_tag_map_x": predicted[0], "predicted_tag_map_y": predicted[1],
                         "error_m": error})
    return rows


def aggregate_stop_rows(rows):
    output = []
    for keys, selected in grouped(rows, lambda row: (row["fit_label"], row["model"], row["method"], row["segment_id"])):
        values = [row["error_m"] for row in selected]
        output.append({"fit_label": keys[0], "model": keys[1], "method": keys[2],
                       "segment_id": keys[3], "sample_count": len(values), **metric(values)})
    return output


def grouped(rows, key):
    values = defaultdict(list)
    for row in rows: values[key(row)].append(row)
    return sorted(values.items(), key=lambda item: item[0])


def write_csv(path, rows, fields=None, overwrite=False):
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}")
    fields = fields or list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def yaml_plain(value):
    if isinstance(value, dict): return {key: yaml_plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)): return [yaml_plain(child) for child in value]
    if isinstance(value, np.ndarray): return yaml_plain(value.tolist())
    if isinstance(value, np.generic): return value.item()
    return value


def save_plot(path, plotter, overwrite):
    if path.exists() and not overwrite: raise FileExistsError(f"refusing to overwrite {path}")
    figure, axis = plt.subplots(figsize=(10, 6)); plotter(axis)
    figure.tight_layout(); figure.savefig(path, dpi=170); plt.close(figure)


def main():
    args = parser().parse_args()
    if not math.isfinite(args.tag_height_m): raise ValueError("tag-height-m must be finite")
    if not math.isfinite(args.max_age_s) or args.max_age_s <= 0: raise ValueError("max-age-s must be positive")
    paths = {name: getattr(args, name).expanduser().resolve() for name in
             ("trajectory", "uwb", "stops", "controls", "anchors", "current_d_summary")}
    for name, path in paths.items():
        if not path.is_file(): raise FileNotFoundError(f"{name}: {path}")
    output = args.output_dir.expanduser().resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"output directory already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)

    anchor_yaml, anchors, lever = load_anchors(paths["anchors"])
    trajectory, trajectory_columns = load_trajectory(paths["trajectory"])
    measurements = load_uwb(paths["uwb"], anchors)
    overlap_start = max(int(trajectory.stamps[0]), measurements[0]["stamp_ns"])
    overlap_end = min(int(trajectory.stamps[-1]), measurements[-1]["stamp_ns"])
    if overlap_start >= overlap_end: raise ValueError("VINS/UWB inputs have no overlap")
    uwb_rows, attempts_by_count, successes_by_count, responder_use = build_uwb_trajectory(
        trajectory, measurements, anchors, args.tag_height_m, args.max_age_s)
    distinct = distinct_successful(uwb_rows)
    if not distinct: raise RuntimeError("no successful independent UWB positions")
    first_success = int(distinct[0]["target_timestamp_ns"])

    fits, trials = [], []
    for seconds in PREFIX_SECONDS:
        end = min(first_success+int(seconds*1e9), int(trajectory.stamps[-1]))
        records = [row for row in distinct if int(row["target_timestamp_ns"]) <= end]
        local, local_trials = fit_set(records, trajectory, lever, f"prefix_{seconds}s",
                                      first_success, end, True)
        fits.extend(local); trials.extend(local_trials)
    local, local_trials = fit_set(distinct, trajectory, lever, "full_range_noncausal_upper_bound",
                                  first_success, int(distinct[-1]["target_timestamp_ns"]), False)
    fits.extend(local); trials.extend(local_trials)

    sliding = []
    for seconds in SLIDING_SECONDS:
        length = int(seconds*1e9); stride = int(SLIDING_STRIDE_SECONDS*1e9)
        for start in range(first_success, int(distinct[-1]["target_timestamp_ns"])-length+1, stride):
            end = start+length
            records = [row for row in distinct if start <= int(row["target_timestamp_ns"]) <= end]
            fit, local_trials = fit_alignment(records, trajectory, lever, "Sim2", PRIMARY_METHOD,
                                               f"sliding_{seconds}s_{start}", start, end, False)
            fit["window_seconds"] = seconds; fit["sliding_stride_seconds"] = SLIDING_STRIDE_SECONDS
            sliding.append(fit); trials.extend(local_trials)

    # Stop truth is deliberately loaded only after all trajectory fits are frozen.
    stops = load_stops(paths["stops"])
    control_yaml, groups = load_controls(paths["controls"], lever)
    observations = stop_observations(trajectory, stops, groups, lever)
    current = yaml.safe_load(paths["current_d_summary"].read_text())
    initial = current["initialization"]
    current_fit = {"fit_label": "current_control_point_D", "model": "Sim2", "method": "saved_online_D",
                   "causal": 1, "start_stamp_ns": min(int(stops[x]["start_timestamp"]) for x in range(6,13)),
                   "end_stamp_ns": int(initial["freeze_stamp_ns"]), "converged": 1,
                   "scale_map_per_vins": float(initial["scale"]),
                   "yaw_rad": math.radians(float(initial["yaw_deg"])),
                   "yaw_deg": float(initial["yaw_deg"]),
                   "translation_x_m": float(initial["translation"][0]),
                   "translation_y_m": float(initial["translation"][1]),
                   "rmse_m": float(initial["rmse_m"]), "failure_reason": ""}
    evaluation_fits = [current_fit]+[fit for fit in fits if fit.get("converged")]
    stop_evaluation = []
    for fit in evaluation_fits: stop_evaluation.extend(evaluate_fit(fit, trajectory, observations, lever))
    per_stop = aggregate_stop_rows(stop_evaluation)
    per_location = []
    for keys, selected in grouped(stop_evaluation, lambda row: (row["fit_label"], row["model"], row["method"], row["map_x"], row["map_y"])):
        per_location.append({"fit_label": keys[0], "model": keys[1], "method": keys[2],
                             "map_x": keys[3], "map_y": keys[4], "sample_count": len(selected),
                             **metric([row["error_m"] for row in selected])})

    repeat_rows = []
    drift_rows = []
    for first_segment, second_segment, label in ((7,13,"S7_S13"),(12,16,"S12_S16")):
        first, second = observations[first_segment], observations[second_segment]
        body_delta = second["body_mean"]-first["body_mean"]
        tag_delta = second["tag_mean"]-first["tag_mean"]
        drift_rows.append({"diagnostic": label, "first_segment": first_segment,
                           "second_segment": second_segment,
                           "body_delta_x_vins": body_delta[0], "body_delta_y_vins": body_delta[1],
                           "body_closure_vins_m": float(np.linalg.norm(body_delta)),
                           "tag_delta_x_vins": tag_delta[0], "tag_delta_y_vins": tag_delta[1],
                           "tag_closure_vins_m": float(np.linalg.norm(tag_delta))})
        for fit in evaluation_fits:
            rotation = rotation2(float(fit["yaw_rad"])); scale = float(fit["scale_map_per_vins"])
            map_delta = scale*(rotation @ body_delta)+rotation @ (tag_delta-body_delta)
            repeat_rows.append({"fit_label": fit["fit_label"], "model": fit["model"],
                                "method": fit["method"], "repeat_pair": label,
                                "map_delta_x": map_delta[0], "map_delta_y": map_delta[1],
                                "fixed_transform_closure_m": float(np.linalg.norm(map_delta))})
    first_route = observations[12]["tag_mean"]-observations[7]["tag_mean"]
    second_route = observations[16]["tag_mean"]-observations[13]["tag_mean"]
    drift_rows.append({"diagnostic": "first_vs_second_route",
                       "first_route_length_vins_m": float(np.linalg.norm(first_route)),
                       "second_route_length_vins_m": float(np.linalg.norm(second_route)),
                       "local_scale_second_per_first": float(np.linalg.norm(second_route)/np.linalg.norm(first_route)),
                       "local_yaw_change_deg": math.degrees(math.atan2(second_route[1],second_route[0])
                                                            -math.atan2(first_route[1],first_route[0]))})

    comparison = []
    primary_labels = {f"prefix_{x}s" for x in PREFIX_SECONDS}|{"full_range_noncausal_upper_bound"}
    selected_fits = [current_fit]+[fit for fit in fits if fit.get("converged")
                                   and fit["method"] == PRIMARY_METHOD and fit["fit_label"] in primary_labels]
    for fit in selected_fits:
        independent = [row for row in stop_evaluation if row["fit_label"] == fit["fit_label"]
                       and row["model"] == fit["model"] and row["method"] == fit["method"]
                       and int(row["segment_id"]) in range(13,17)]
        initial_rows = [row for row in stop_evaluation if row["fit_label"] == fit["fit_label"]
                        and row["model"] == fit["model"] and row["method"] == fit["method"]
                        and int(row["segment_id"]) in range(6,13)]
        held_out_metric = metric([x["error_m"] for x in independent])
        held_out_start = min(int(x["target_timestamp_ns"]) for x in independent)
        held_out_end = max(int(x["target_timestamp_ns"]) for x in independent)
        held_out_split = held_out_start+int(0.6*(held_out_end-held_out_start))
        early_metric = metric([x["error_m"] for x in independent
                               if int(x["target_timestamp_ns"]) <= held_out_split])
        late_metric = metric([x["error_m"] for x in independent
                              if int(x["target_timestamp_ns"]) > held_out_split])
        held_out_locations = defaultdict(list)
        for row in independent:
            held_out_locations[(row["map_x"], row["map_y"])].append(row["error_m"])
        location_equal = float(np.mean([metric(values)["rmse"]
                                        for values in held_out_locations.values()]))
        comparison.append({"fit_label": fit["fit_label"], "model": fit["model"],
                           "method": fit["method"], "causal": fit["causal"],
                           "scale": fit["scale_map_per_vins"], "yaw_deg": fit["yaw_deg"],
                           "translation_x_m": fit["translation_x_m"],
                           "translation_y_m": fit["translation_y_m"],
                           "alignment_rmse_m": fit.get("rmse_m", math.nan),
                           "initial_S6_S12_rmse_m": metric([x["error_m"] for x in initial_rows])["rmse"],
                           "independent_S13_S16_mean_m": held_out_metric["mean"],
                           "independent_S13_S16_median_m": held_out_metric["median"],
                           "independent_S13_S16_rmse_m": held_out_metric["rmse"],
                           "independent_S13_S16_maximum_m": held_out_metric["maximum"],
                           "independent_segment_equal_rmse_m": float(np.mean([
                               row["rmse"] for row in per_stop if row["fit_label"] == fit["fit_label"]
                               and row["model"] == fit["model"] and row["method"] == fit["method"]
                               and int(row["segment_id"]) in range(13,17)])),
                           "independent_location_equal_rmse_m": location_equal,
                           "independent_first_60_percent_rmse_m": early_metric["rmse"],
                           "independent_last_40_percent_rmse_m": late_metric["rmse"]})

    position_stats = []
    for count in sorted(attempts_by_count):
        position_stats.append({"scope": "by_anchor_count", "anchor_count": count,
                               "attempt_count": attempts_by_count[count],
                               "huber_success_count": successes_by_count[count],
                               "huber_success_fraction": successes_by_count[count]/attempts_by_count[count]})
    for responder_id, count in sorted(responder_use.items()):
        position_stats.append({"scope": "successful_position_responder_use",
                               "responder_id": responder_id, "use_count": count})
    manifest = [{"name": name, "path": str(path), "size_bytes": path.stat().st_size,
                 "sha256": sha256(path)} for name,path in paths.items()]

    write_csv(output/"input_manifest.csv", manifest, overwrite=args.overwrite)
    write_csv(output/"uwb_position_per_update.csv", uwb_rows, overwrite=args.overwrite)
    write_csv(output/"uwb_position_distinct_sources.csv", distinct, overwrite=args.overwrite)
    write_csv(output/"uwb_position_statistics.csv", position_stats, overwrite=args.overwrite)
    write_csv(output/"trajectory_alignment_prefix_results.csv", fits, overwrite=args.overwrite)
    write_csv(output/"trajectory_alignment_sliding_window_results.csv", sliding, overwrite=args.overwrite)
    write_csv(output/"trajectory_alignment_optimizer_trials.csv", trials, overwrite=args.overwrite)
    write_csv(output/"trajectory_alignment_parameters.csv", [current_fit]+fits, overwrite=args.overwrite)
    write_csv(output/"trajectory_alignment_stop_evaluation.csv", stop_evaluation, overwrite=args.overwrite)
    write_csv(output/"trajectory_alignment_per_stop.csv", per_stop, overwrite=args.overwrite)
    write_csv(output/"trajectory_alignment_per_location.csv", per_location, overwrite=args.overwrite)
    write_csv(output/"trajectory_alignment_repeat_visit_errors.csv", repeat_rows, overwrite=args.overwrite)
    write_csv(output/"trajectory_alignment_vins_drift_statistics.csv", drift_rows, overwrite=args.overwrite)
    write_csv(output/"trajectory_alignment_comparison_to_current_d.csv", comparison, overwrite=args.overwrite)

    summary = {"method_scope": "offline UWB-independent-position/VIO trajectory alignment",
               "inputs": manifest, "actual_fields": {"trajectory": list(TRAJECTORY_FIELDS),
                   "uwb": list(UWB_FIELDS), "stops": list(STOP_FIELDS),
                   "anchor_yaml_keys": list(anchor_yaml), "control_yaml_keys": list(control_yaml)},
               "input_integrity": {"trajectory_rows": len(trajectory.stamps),
                   "trajectory_column_count_distribution": trajectory_columns,
                   "trajectory_time_range_ns": [int(trajectory.stamps[0]),int(trajectory.stamps[-1])],
                   "uwb_valid_rows": len(measurements),
                   "uwb_time_range_ns": [measurements[0]["stamp_ns"],measurements[-1]["stamp_ns"]],
                   "time_overlap_ns": [overlap_start,overlap_end]},
               "association": {"history_size": HISTORY_SIZE, "latest_past_only": True,
                   "max_age_s": args.max_age_s, "future_measurements_used": False,
                   "same_source_reuse_audited": True},
               "uwb_position": {"tag_height_m": args.tag_height_m,
                   "first_initialization": "mean XY of associated anchors; no VINS or stop truth",
                   "later_initializations": "previous successful solution and anchor centroid, selected by current range objective",
                   "huber_f_scale_m": HUBER_F_SCALE_M, "attempt_count": len(uwb_rows),
                   "success_count": sum(row["huber_converged"] for row in uwb_rows),
                   "distinct_source_combination_count": len(distinct),
                   "duplicate_source_combination_uses": sum(row["huber_converged"] for row in uwb_rows)-len(distinct),
                   "responder_use_counts": dict(responder_use)},
               "alignment": {"paper_style": "time paired, independently centered, SVD rotation/scale initialization, centroid translation",
                   "nonlinear_refinement": "tag_map=s*R*body_vins+R*(R_vins_body*P_UWB_IMU)+t",
                   "lever_is_rotated_not_scaled": True, "methods": list(ALIGNMENT_METHODS),
                   "primary_method": PRIMARY_METHOD, "scale_bounds_source":
                   "evaluate/estimate_map_from_vins_sim2_from_uwb.py SCALE_BOUNDS",
                   "scale_bounds": list(SCALE_BOUNDS), "prefix_seconds": list(PREFIX_SECONDS),
                   "sliding_seconds": list(SLIDING_SECONDS),
                   "sliding_stride_seconds_source": "evaluate/estimate_map_from_vins_sim2_from_uwb.py: stride_ns=int(60e9)",
                   "sliding_stride_seconds": SLIDING_STRIDE_SECONDS,
                   "full_range_label": "full_range_noncausal_upper_bound"},
               "controls_loaded_after_all_alignment_parameters_frozen": True,
               "S13_through_S16_used_for_fit_or_selection": False,
               "current_D": current_fit, "comparison": comparison,
               "repeat_visit_diagnostics": repeat_rows, "vins_drift_diagnostics": drift_rows,
               "limitations": ["stop controls provide discrete XY truth only",
                               "no continuous walking ground truth", "small fit residual does not establish positioning accuracy"]}
    summary_path = output/"trajectory_alignment_summary.yaml"
    if summary_path.exists() and not args.overwrite: raise FileExistsError(summary_path)
    summary_path.write_text(yaml.safe_dump(yaml_plain(summary), sort_keys=False, allow_unicode=True))

    save_plot(output/"uwb_position_trajectory.png", lambda ax: (
        ax.plot([x["huber_x"] for x in distinct],[x["huber_y"] for x in distinct],linewidth=.7),
        ax.scatter([x[0] for x in anchors.values()],[x[1] for x in anchors.values()],marker="^"),
        ax.set_aspect("equal",adjustable="box"),ax.grid(True),ax.set_title("Independent UWB tag positions")), args.overwrite)
    save_plot(output/"uwb_position_residual_vs_time.png", lambda ax: (
        ax.scatter([(x["target_timestamp_ns"]-first_success)*1e-9 for x in uwb_rows],
                   [x["huber_rmse_m"] for x in uwb_rows],s=3),ax.grid(True),
        ax.set_xlabel("time from first UWB position [s]"),ax.set_ylabel("range RMSE [m]")), args.overwrite)
    save_plot(output/"alignment_parameters_vs_window.png", lambda ax: (
        ax.plot([x["end_stamp_ns"] for x in sliding if x.get("converged")],
                [x.get("scale_map_per_vins",math.nan) for x in sliding if x.get("converged")],"o-"),
        ax.grid(True),ax.set_ylabel("scale")), args.overwrite)
    save_plot(output/"alignment_residual_vs_window.png", lambda ax: (
        ax.scatter([x.get("centered_condition",math.nan) for x in sliding],
                   [x.get("rmse_m",math.nan) for x in sliding],s=12),ax.grid(True),
        ax.set_xlabel("centered condition"),ax.set_ylabel("alignment RMSE [m]")), args.overwrite)
    save_plot(output/"current_d_vs_short_window_stop_error.png", lambda ax: (
        ax.bar(range(len(comparison)),[x["independent_S13_S16_rmse_m"] for x in comparison]),
        ax.set_xticks(range(len(comparison))),ax.set_xticklabels([x["fit_label"]+" "+x["model"] for x in comparison],rotation=75,ha="right"),
        ax.set_ylabel("S13-S16 RMSE [m]"),ax.grid(True,axis="y")), args.overwrite)
    save_plot(output/"repeated_locations_s7_s13_s12_s16.png", lambda ax: (
        ax.bar(range(len(drift_rows[:2])),[x["tag_closure_vins_m"] for x in drift_rows[:2]]),
        ax.set_xticks(range(2)),ax.set_xticklabels(["S7/S13","S12/S16"]),ax.set_ylabel("raw VINS tag closure [m]"),ax.grid(True,axis="y")), args.overwrite)
    primary_full = next((x for x in fits if x.get("converged") and x["fit_label"]=="full_range_noncausal_upper_bound"
                         and x["model"]=="Sim2" and x["method"]==PRIMARY_METHOD),None)
    def trajectories(ax):
        ax.plot([x["huber_x"] for x in distinct],[x["huber_y"] for x in distinct],label="UWB",linewidth=.8)
        if primary_full:
            indices=np.arange(0,len(trajectory.stamps),max(1,len(trajectory.stamps)//4000))
            points=np.asarray([transform_tag(trajectory.positions[i],trajectory.quaternions[i],lever,primary_full) for i in indices])
            ax.plot(points[:,0],points[:,1],label="VINS aligned",linewidth=.8)
        ax.set_aspect("equal",adjustable="box");ax.grid(True);ax.legend()
    save_plot(output/"vins_and_uwb_trajectory_alignment.png", trajectories, args.overwrite)
    primary_prefix=[x for x in fits if x.get("converged") and x["model"]=="Sim2" and x["method"]==PRIMARY_METHOD and x["fit_label"].startswith("prefix")]
    save_plot(output/"frozen_transform_error_vs_time.png", lambda ax: (
        [ax.scatter([(r["target_timestamp_ns"]-first_success)*1e-9 for r in stop_evaluation if r["fit_label"]==fit["fit_label"] and int(r["segment_id"])>=13],
                    [r["error_m"] for r in stop_evaluation if r["fit_label"]==fit["fit_label"] and int(r["segment_id"])>=13],s=3,label=fit["fit_label"]) for fit in primary_prefix],
        ax.grid(True),ax.legend(),ax.set_ylabel("held-out stop error [m]")), args.overwrite)

    print("output_dir", output)
    print("first_success_stamp_ns", first_success)
    print("UWB attempts/success/distinct/reuse", len(uwb_rows),
          sum(x["huber_converged"] for x in uwb_rows), len(distinct),
          sum(x["huber_converged"] for x in uwb_rows)-len(distinct))
    for row in comparison: print("COMPARISON", row)


if __name__ == "__main__":
    main()
