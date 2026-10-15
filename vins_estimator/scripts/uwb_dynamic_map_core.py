#!/usr/bin/env python3
"""Pure causal computation for the UWB dynamic-map diagnostic node."""

import bisect
import csv
import math
import queue
import threading
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares


STATES = (
    "WAITING_FOR_CONTROL_START",
    "COLLECTING_D_CONTROLS",
    "D_INITIALIZATION_FAILED",
    "D_INITIALIZED",
    "R02_ACTIVE",
    "DISABLED",
)
P04_DEFAULTS = {
    "validation_residual_threshold_m": 2.0,
    "max_dp_norm_m": 5.0,
    "max_adjacent_dp_change_m": 2.0,
    "minimum_support": 3,
}
R02_DEFAULTS = {
    "window_s": 30.0,
    "minimum_distinct_combinations": 40,
    "minimum_span_m": 5.0,
    "max_yaw_step_deg": 0.05,
    "max_translation_step_m": 0.03,
    "minimum_update_interval_s": 1.0,
}


def finite_vector(value, size, label):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{label} must be a finite vector of length {size}")
    return result


def rotation_2d(yaw):
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return np.asarray([[cosine, -sine], [sine, cosine]], dtype=float)


def quaternion_normalize(quaternion):
    quaternion = np.asarray(quaternion, dtype=float)
    norm = float(np.linalg.norm(quaternion))
    if quaternion.shape != (4,) or not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("quaternion must be finite and nonzero")
    return quaternion / norm


def quaternion_rotation(quaternion):
    w, x, y, z = quaternion_normalize(quaternion)
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quaternion_multiply(left, right):
    lw, lx, ly, lz = quaternion_normalize(left)
    rw, rx, ry, rz = quaternion_normalize(right)
    return quaternion_normalize(np.asarray([
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    ]))


def slerp(first, second, fraction):
    first, second = quaternion_normalize(first), quaternion_normalize(second)
    dot = float(np.dot(first, second))
    if dot < 0:
        second, dot = -second, -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return quaternion_normalize(first + fraction * (second - first))
    angle = math.acos(dot)
    sine = math.sin(angle)
    return quaternion_normalize(
        math.sin((1 - fraction) * angle) / sine * first
        + math.sin(fraction * angle) / sine * second)


def clip_vector(vector, maximum):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm <= maximum or norm <= 1e-15:
        return vector
    return maximum * vector / norm


def predicted_ranges(tag_xy, tag_height, responder_ids, anchors, delta=None):
    delta = np.zeros(2) if delta is None else np.asarray(delta, dtype=float)
    values = []
    for responder_id in responder_ids:
        anchor = anchors[responder_id]
        horizontal = tag_xy + delta - anchor[:2]
        values.append(math.sqrt(float(horizontal @ horizontal)
                                + (tag_height - anchor[2]) ** 2))
    return np.asarray(values)


def geometry_metrics(tag_xy, tag_height, responder_ids, anchors, delta):
    jacobian = []
    for responder_id in responder_ids:
        anchor = anchors[responder_id]
        difference = tag_xy + delta - anchor[:2]
        distance = math.sqrt(float(difference @ difference)
                             + (tag_height - anchor[2]) ** 2)
        if distance <= 1e-12:
            return math.inf, math.inf, 0
        jacobian.append(difference / distance)
    information = np.asarray(jacobian).T @ np.asarray(jacobian)
    rank = int(np.linalg.matrix_rank(information, tol=1e-10))
    if rank < 2:
        return math.inf, math.inf, rank
    return float(np.linalg.cond(information)), float(
        math.sqrt(np.trace(np.linalg.inv(information)))), rank


def solve_three_nearest(tag_xy, tag_height, associated, anchors):
    selected = sorted(associated,
                      key=lambda item: (item["measured_range_m"], item["responder_id"]))[:3]
    if len(selected) < 3:
        return None, selected
    responder_ids = tuple(item["responder_id"] for item in selected)
    ranges = np.asarray([item["adjusted_range_m"] for item in selected])

    def residual(delta):
        return predicted_ranges(tag_xy, tag_height, responder_ids, anchors, delta) - ranges

    result = least_squares(residual, np.zeros(2), method="trf", loss="linear",
                           f_scale=1.0, max_nfev=100,
                           xtol=1e-10, ftol=1e-10, gtol=1e-10)
    delta = np.asarray(result.x, dtype=float)
    condition, gdop, rank = geometry_metrics(
        tag_xy, tag_height, responder_ids, anchors, delta)
    if not result.success or not np.all(np.isfinite(delta)) or rank < 2:
        return None, selected
    all_ids = tuple(item["responder_id"] for item in associated)
    all_ranges = np.asarray([item["adjusted_range_m"] for item in associated])
    residuals = predicted_ranges(tag_xy, tag_height, all_ids, anchors, delta) - all_ranges
    return {
        "delta": delta,
        "solver_ids": responder_ids,
        "residuals": residuals,
        "condition": condition,
        "gdop": gdop,
        "cost": float(result.cost),
    }, selected


def fit_huber_rigid_increment(points, targets):
    points, targets = np.asarray(points), np.asarray(targets)
    weights = np.ones(len(points))
    rotation, center, translation = np.eye(2), np.mean(points, axis=0), np.zeros(2)
    for _ in range(12):
        weight_sum = float(np.sum(weights))
        if weight_sum <= 1e-12:
            return None
        source_mean = np.sum(points * weights[:, None], axis=0) / weight_sum
        target_mean = np.sum(targets * weights[:, None], axis=0) / weight_sum
        source_centered, target_centered = points - source_mean, targets - target_mean
        covariance = (target_centered * weights[:, None]).T @ source_centered
        u_matrix, _, vt_matrix = np.linalg.svd(covariance)
        correction = np.eye(2)
        if np.linalg.det(u_matrix @ vt_matrix) < 0:
            correction[-1, -1] = -1
        new_rotation = u_matrix @ correction @ vt_matrix
        residual_norms = np.linalg.norm(
            source_centered @ new_rotation.T + target_mean - targets, axis=1)
        new_weights = np.ones(len(points))
        large = residual_norms > 1.0
        new_weights[large] = 1.0 / residual_norms[large]
        rotation, center, translation = new_rotation, source_mean, target_mean - source_mean
        if np.max(np.abs(new_weights - weights)) < 1e-8:
            break
        weights = new_weights
    if not np.all(np.isfinite(rotation)) or np.linalg.det(rotation) <= 0:
        return None
    return math.atan2(rotation[1, 0], rotation[0, 0]), translation, center


def fit_sim2(vins_points, map_points):
    vins, map_points = np.asarray(vins_points), np.asarray(map_points)
    vins_mean, map_mean = np.mean(vins, axis=0), np.mean(map_points, axis=0)
    vins_centered, map_centered = vins - vins_mean, map_points - map_mean
    rank = int(np.linalg.matrix_rank(vins_centered))
    singular_values = np.linalg.svd(vins_centered, compute_uv=False)
    if rank < 2:
        raise ValueError(f"D control geometry rank is {rank}, expected 2")
    covariance = map_centered.T @ vins_centered / len(vins)
    u_matrix, covariance_singular, vt_matrix = np.linalg.svd(covariance)
    correction = np.eye(2)
    if np.linalg.det(u_matrix @ vt_matrix) < 0:
        correction[-1, -1] = -1
    rotation = u_matrix @ correction @ vt_matrix
    denominator = float(np.mean(np.sum(vins_centered * vins_centered, axis=1)))
    scale = float(np.sum(covariance_singular * np.diag(correction)) / denominator)
    translation = map_mean - scale * rotation @ vins_mean
    predicted = scale * (vins @ rotation.T) + translation
    errors = np.linalg.norm(predicted - map_points, axis=1)
    determinant = float(np.linalg.det(rotation))
    if (not math.isfinite(scale) or scale <= 0 or not np.all(np.isfinite(translation))
            or not np.isclose(determinant, 1.0, atol=1e-8)):
        raise ValueError("D Sim(2) is non-finite, non-positive, or improper")
    return {
        "scale": scale,
        "rotation": rotation,
        "translation": translation,
        "rank": rank,
        "singular_values": singular_values,
        "det_rotation": determinant,
        "mean_error_m": float(np.mean(errors)),
        "median_error_m": float(np.median(errors)),
        "rmse_m": float(math.sqrt(np.mean(errors * errors))),
        "maximum_error_m": float(np.max(errors)),
    }


@dataclass
class StopWindow:
    segment_id: int
    start_ns: int
    end_ns: int


def load_configuration(path):
    with Path(path).open() as stream:
        config = yaml.safe_load(stream)
    required = (
        "vins_odometry_topic", "uwb_topic", "baseline_odometry_topic",
        "corrected_odometry_topic", "frame_id", "child_frame_id", "anchors_path",
        "control_points_path", "stops_path", "output_dir", "tag_height_m",
        "max_age_s", "alpha", "p04", "r02", "internal_reboot_topic",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("missing diagnostic configuration keys: " + ", ".join(missing))
    for key, expected in P04_DEFAULTS.items():
        if config["p04"].get(key) != expected:
            raise ValueError(f"p04.{key} must equal offline value {expected}")
    for key, expected in R02_DEFAULTS.items():
        if config["r02"].get(key) != expected:
            raise ValueError(f"r02.{key} must equal offline value {expected}")
    if config["alpha"] != 0.75 or config["max_age_s"] != 0.24:
        raise ValueError("alpha and max_age_s must equal offline values 0.75 and 0.24")
    default_initialization_groups = tuple(f"G{index:02d}" for index in range(1, 8))
    initialization_groups = config.get(
        "initialization_group_ids", list(default_initialization_groups))
    evaluation_groups = config.get("evaluation_group_ids", [])
    for key, values in (("initialization_group_ids", initialization_groups),
                        ("evaluation_group_ids", evaluation_groups)):
        if not isinstance(values, list) or any(not isinstance(value, str) or not value
                                               for value in values):
            raise ValueError(f"{key} must be a list of non-empty group IDs")
        if len(values) != len(set(values)):
            raise ValueError(f"{key} contains duplicate group IDs")
    if not initialization_groups:
        raise ValueError("initialization_group_ids must not be empty")
    overlap = sorted(set(initialization_groups) & set(evaluation_groups))
    if overlap:
        raise ValueError("evaluation groups must not participate in D initialization: "
                         + ", ".join(overlap))
    config["initialization_group_ids"] = list(initialization_groups)
    config["evaluation_group_ids"] = list(evaluation_groups)
    return config


def load_inputs(config):
    with Path(config["anchors_path"]).open() as stream:
        anchor_data = yaml.safe_load(stream)
    with Path(config["control_points_path"]).open() as stream:
        control_data = yaml.safe_load(stream)
    anchors = {int(key): finite_vector(value, 3, f"anchor {key}")
               for key, value in anchor_data["anchors"].items()}
    lever = finite_vector(control_data["P_UWB_IMU"], 3, "P_UWB_IMU")
    if not np.array_equal(lever, finite_vector(anchor_data["P_UWB_IMU"], 3,
                                                "anchor P_UWB_IMU")):
        raise ValueError("anchor and control lever definitions differ")
    groups = {}
    for raw in control_data["control_groups"]:
        group_id = raw["group_id"]
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("control group ID must be a non-empty string")
        if group_id in groups:
            raise ValueError(f"duplicate control group ID: {group_id}")
        segment_ids = tuple(int(value) for value in raw["segment_ids"])
        if not segment_ids:
            raise ValueError(f"control group {group_id} has no segments")
        if len(segment_ids) != len(set(segment_ids)):
            raise ValueError(f"control group {group_id} contains duplicate segments")
        groups[group_id] = {
            "segment_ids": segment_ids,
            "map_xy": finite_vector(raw["map_xy_m"], 2, group_id),
        }
    with Path(config["stops_path"]).open(newline="") as stream:
        reader = csv.DictReader(stream)
        expected_header = (
            "segment_id", "start_idx", "end_idx", "sample_count", "duration_s",
            "center_idx", "start_timestamp", "center_timestamp", "end_timestamp",
            "start_time_from_trajectory_s", "center_time_from_trajectory_s",
            "end_time_from_trajectory_s", "mean_x", "mean_y", "mean_z",
            "std_x", "std_y", "std_z",
        )
        if tuple(reader.fieldnames or ()) != expected_header:
            raise ValueError("stop CSV header mismatch")
        rows = list(reader)
    if not rows:
        raise ValueError("stop CSV must contain at least one segment")
    stops = {}
    for index, row in enumerate(rows, 1):
        if int(row["segment_id"]) != index:
            raise ValueError(f"stop segment IDs must be exactly 1..{len(rows)}")
        stops[index] = StopWindow(index, int(row["start_timestamp"]),
                                  int(row["end_timestamp"]))
    selected_group_ids = (tuple(config["initialization_group_ids"])
                          + tuple(config["evaluation_group_ids"]))
    missing_groups = [value for value in selected_group_ids if value not in groups]
    if missing_groups:
        raise ValueError("configured control groups do not exist: "
                         + ", ".join(missing_groups))
    initialization_segments = []
    for group_id in config["initialization_group_ids"]:
        initialization_segments.extend(groups[group_id]["segment_ids"])
    if len(initialization_segments) != len(set(initialization_segments)):
        raise ValueError("D initialization segments are repeated across control groups")
    evaluation_segments = {segment for group_id in config["evaluation_group_ids"]
                           for segment in groups[group_id]["segment_ids"]}
    leaked_segments = sorted(set(initialization_segments) & evaluation_segments)
    if leaked_segments:
        raise ValueError("evaluation segments must not participate in D initialization: "
                         + ", ".join(map(str, leaked_segments)))
    unknown_segments = sorted({segment for group_id in selected_group_ids
                               for segment in groups[group_id]["segment_ids"]
                               if segment not in stops})
    if unknown_segments:
        raise ValueError("configured control groups reference unknown stop segments: "
                         + ", ".join(map(str, unknown_segments)))
    return anchors, lever, groups, stops


class AsyncCsvWriter:
    """Single bounded writer thread; close() drains, flushes and joins it."""

    def __init__(self, output_dir, schemas, queue_capacity=0):
        self.output_dir = Path(output_dir)
        if self.output_dir.exists():
            raise ValueError(f"output directory exists; refusing overwrite: {self.output_dir}")
        self.output_dir.mkdir(parents=True)
        self.queue = queue.Queue(maxsize=queue_capacity)
        self.files, self.writers = {}, {}
        for name, fields in schemas.items():
            stream = (self.output_dir / name).open("w", newline="")
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            self.files[name], self.writers[name] = stream, writer
        self.error = None
        self.thread = threading.Thread(target=self._run, name="uwb_dynamic_csv_writer")
        self.thread.start()

    def write(self, name, row):
        if self.error is not None:
            raise RuntimeError(f"CSV writer failed: {self.error}")
        self.queue.put((name, dict(row)))

    def _run(self):
        try:
            while True:
                item = self.queue.get()
                if item is None:
                    self.queue.task_done()
                    break
                name, row = item
                self.writers[name].writerow(row)
                self.queue.task_done()
        except Exception as error:  # pragma: no cover - exercised via runtime errors
            self.error = error

    def close(self):
        self.queue.put(None)
        self.queue.join()
        self.thread.join()
        for stream in self.files.values():
            stream.flush()
            stream.close()
        if self.error is not None:
            raise RuntimeError(f"CSV writer failed: {self.error}")


class DynamicMapCore:
    """State machine shared by the live node and deterministic replay checker."""

    def __init__(self, config, anchors, lever, groups, stops, generation=0):
        self.config, self.anchors, self.lever = config, anchors, lever
        self.groups, self.stops = groups, stops
        self.state = "WAITING_FOR_CONTROL_START" if config.get("enabled", True) else "DISABLED"
        self.histories = {responder_id: deque(maxlen=4) for responder_id in anchors}
        self.pose_stamps, self.poses = [], []
        self.control_samples = defaultdict(list)
        self.segment_records, self.initialization = [], None
        self.scale, self.rotation, self.translation = math.nan, None, None
        self.previous_dp = np.zeros(2)
        self.last_state_update_ns, self.last_update_combo = None, ()
        self.window = deque()
        self.source_state_update_counts = Counter()
        self.counters = Counter()
        self.translation_path_m = 0.0
        self.yaw_path_deg = 0.0
        self.failure_reason = ""
        self.last_uwb_stamp_by_responder = {}
        self.last_associated_identity = {}
        self.source_output_use_counts = Counter()
        self.minimum_uwb_stamp_exclusive_ns = None
        self.minimum_pose_stamp_exclusive_ns = None
        self.initialization_group_ids = tuple(config.get(
            "initialization_group_ids", (f"G{index:02d}" for index in range(1, 8))))
        self.evaluation_group_ids = tuple(config.get("evaluation_group_ids", ()))
        self.generation = int(generation)
        self.initialization_segments = tuple(
            segment for group_id in self.initialization_group_ids
            for segment in self.groups[group_id]["segment_ids"])
        self.first_control_ns = min(self.stops[value].start_ns
                                    for value in self.initialization_segments)
        self.freeze_ns = max(self.stops[value].end_ns
                             for value in self.initialization_segments)

    def reset(self, reason="external_restart", reject_uwb_through_ns=None):
        reset_count = self.counters["reset_count"] + 1
        generation = self.generation + 1
        self.__init__(self.config, self.anchors, self.lever, self.groups, self.stops,
                      generation=generation)
        self.counters["reset_count"] = reset_count
        self.counters[f"reset_reason_{reason}"] += 1
        self.minimum_uwb_stamp_exclusive_ns = reject_uwb_through_ns
        self.minimum_pose_stamp_exclusive_ns = reject_uwb_through_ns

    def add_uwb(self, measurement):
        responder_id, stamp_ns = measurement["responder_id"], measurement["stamp_ns"]
        self.counters["uwb_callback_count"] += 1
        if (self.minimum_uwb_stamp_exclusive_ns is not None
                and stamp_ns <= self.minimum_uwb_stamp_exclusive_ns):
            self.counters["uwb_before_or_at_reset_stamp_count"] += 1
            return False, "before_or_at_reset_stamp"
        if responder_id not in self.histories:
            self.counters["uwb_unknown_responder_count"] += 1
            return False, "unknown_responder"
        if measurement.get("range_status", 0) != 0:
            self.counters["uwb_invalid_status_count"] += 1
            return False, "range_status_nonzero"
        measured = measurement["measured_range_m"]
        if not math.isfinite(measured) or measured <= 0:
            self.counters["uwb_invalid_range_count"] += 1
            return False, "invalid_range"
        previous = self.last_uwb_stamp_by_responder.get(responder_id)
        if previous is not None and stamp_ns < previous:
            self.counters["uwb_out_of_order_count"] += 1
        self.last_uwb_stamp_by_responder[responder_id] = max(stamp_ns, previous or stamp_ns)
        history = list(self.histories[responder_id])
        history.append(dict(measurement))
        history.sort(key=lambda item: (item["stamp_ns"], item.get("arrival_index", 0)))
        self.histories[responder_id] = deque(history[-4:], maxlen=4)
        self.counters["uwb_stored_count"] += 1
        return True, "stored"

    def _add_pose(self, sample):
        stamp_ns = sample["stamp_ns"]
        if (self.minimum_pose_stamp_exclusive_ns is not None
                and stamp_ns <= self.minimum_pose_stamp_exclusive_ns):
            self.counters["vins_before_or_at_reset_stamp_count"] += 1
            return False
        if self.pose_stamps and stamp_ns <= self.pose_stamps[-1]:
            self.counters["vins_nonmonotonic_count"] += 1
            return False
        self.pose_stamps.append(stamp_ns)
        self.poses.append(sample)
        return True

    def interpolate_pose(self, stamp_ns):
        index = bisect.bisect_left(self.pose_stamps, stamp_ns)
        if index < len(self.pose_stamps) and self.pose_stamps[index] == stamp_ns:
            item = self.poses[index]
            return item["position"].copy(), item["quaternion"].copy()
        if index == 0 or index == len(self.pose_stamps):
            return None
        left, right = self.poses[index - 1], self.poses[index]
        denominator = right["stamp_ns"] - left["stamp_ns"]
        fraction = (stamp_ns - left["stamp_ns"]) / float(denominator)
        position = (1 - fraction) * left["position"] + fraction * right["position"]
        return position, slerp(left["quaternion"], right["quaternion"], fraction)

    def _tag_xy(self, position, quaternion, rotation=None, translation=None):
        rotation = self.rotation if rotation is None else rotation
        translation = self.translation if translation is None else translation
        body_xy = self.scale * (rotation @ position[:2]) + translation
        rotation3 = np.eye(3)
        rotation3[:2, :2] = rotation
        lever_map = rotation3 @ quaternion_rotation(quaternion) @ self.lever
        return body_xy + lever_map[:2]

    def _collect_control_sample(self, sample):
        stamp_ns = sample["stamp_ns"]
        for segment_id in self.initialization_segments:
            stop = self.stops[segment_id]
            if stop.start_ns <= stamp_ns <= stop.end_ns:
                tag_vins = sample["position"] + quaternion_rotation(sample["quaternion"]) @ self.lever
                self.control_samples[segment_id].append((stamp_ns, tag_vins[:2]))
                return

    def _initialize_d(self, stamp_ns):
        try:
            missing = [segment for segment in self.initialization_segments
                       if not self.control_samples[segment]]
            if missing:
                raise ValueError("segments without samples: " + ",".join(map(str, missing)))
            segment_means = {}
            for segment in self.initialization_segments:
                samples = self.control_samples[segment]
                values = np.asarray([item[1] for item in samples])
                segment_means[segment] = values
                self.segment_records.append({
                    "segment_id": segment,
                    "sample_count": len(values),
                    "requested_start_timestamp_ns": self.stops[segment].start_ns,
                    "requested_end_timestamp_ns": self.stops[segment].end_ns,
                    "actual_first_timestamp_ns": samples[0][0],
                    "actual_last_timestamp_ns": samples[-1][0],
                    "tag_vins_mean_x": float(np.mean(values[:, 0])),
                    "tag_vins_mean_y": float(np.mean(values[:, 1])),
                    "tag_vins_std_x": float(np.std(values[:, 0])),
                    "tag_vins_std_y": float(np.std(values[:, 1])),
                })
            vins_points, map_points = [], []
            for group_id in self.initialization_group_ids:
                group = self.groups[group_id]
                samples = np.concatenate([segment_means[value]
                                          for value in group["segment_ids"]], axis=0)
                vins_points.append(np.mean(samples, axis=0))
                map_points.append(group["map_xy"])
            fit = fit_sim2(vins_points, map_points)
            fit["yaw_deg"] = math.degrees(math.atan2(
                fit["rotation"][1, 0], fit["rotation"][0, 0]))
            fit["initialization_stamp_ns"] = stamp_ns
            fit["freeze_stamp_ns"] = self.freeze_ns
            fit["groups"] = list(self.initialization_group_ids)
            fit["segments"] = list(self.initialization_segments)
            self.initialization = fit
            self.scale = fit["scale"]
            self.rotation = fit["rotation"].copy()
            self.translation = fit["translation"].copy()
            self.previous_dp = np.zeros(2)
            self.window.clear()
            self.last_state_update_ns, self.last_update_combo = None, ()
            self.state = "D_INITIALIZED"
            self.counters["d_initialization_success_count"] += 1
        except Exception as error:
            self.failure_reason = str(error)
            self.state = "D_INITIALIZATION_FAILED"
            self.counters["d_initialization_failure_count"] += 1

    def _associate(self, target_ns, target_tag):
        associated = []
        for responder_id in sorted(self.histories):
            candidates = [item for item in self.histories[responder_id]
                          if item["stamp_ns"] <= target_ns]
            if not candidates:
                continue
            source = max(candidates,
                         key=lambda item: (item["stamp_ns"], item.get("arrival_index", 0)))
            age = (target_ns - source["stamp_ns"]) * 1e-9
            if age < 0 or age > self.config["max_age_s"]:
                continue
            source_pose = self.interpolate_pose(source["stamp_ns"])
            if source_pose is None:
                self.counters["source_pose_no_bracket_count"] += 1
                continue
            source_tag = self._tag_xy(*source_pose)
            target_prediction = predicted_ranges(
                target_tag, self.config["tag_height_m"], (responder_id,), self.anchors)[0]
            source_prediction = predicted_ranges(
                source_tag, self.config["tag_height_m"], (responder_id,), self.anchors)[0]
            item = dict(source)
            item.update({
                "age_s": age,
                "source_predicted_range_m": float(source_prediction),
                "target_predicted_range_m": float(target_prediction),
                "adjusted_range_m": float(source["measured_range_m"]
                                           + target_prediction - source_prediction),
                "identity": (responder_id, source["stamp_ns"]),
            })
            identity = item["identity"]
            if self.last_associated_identity.get(responder_id) == identity:
                self.counters["source_reuse_occurrence_count"] += 1
            self.last_associated_identity[responder_id] = identity
            self.source_output_use_counts[identity] += 1
            associated.append(item)
        return associated

    def _p04(self, target_tag, associated):
        result = {
            "attempted": len(associated) >= 3, "success": False,
            "reason": "fewer_than_three", "delta": np.zeros(2), "support": 0,
            "condition": math.nan, "gdop": math.nan, "solver_ids": (),
            "selected": [], "before_rmse": math.nan, "after_rmse": math.nan,
        }
        if associated:
            ids = tuple(item["responder_id"] for item in associated)
            ranges = np.asarray([item["adjusted_range_m"] for item in associated])
            before = predicted_ranges(target_tag, self.config["tag_height_m"],
                                      ids, self.anchors) - ranges
            result["before_rmse"] = float(math.sqrt(np.mean(before * before)))
        if len(associated) < 3:
            return result
        solution, selected = solve_three_nearest(
            target_tag, self.config["tag_height_m"], associated, self.anchors)
        result["selected"] = selected
        if solution is None:
            result["reason"] = "solver_failure"
            return result
        residuals = solution["residuals"]
        support = int(np.sum(np.abs(residuals)
                             <= self.config["p04"]["validation_residual_threshold_m"]))
        delta = solution["delta"]
        change = float(np.linalg.norm(delta - self.previous_dp))
        result.update({
            "delta": delta, "support": support,
            "condition": solution["condition"], "gdop": solution["gdop"],
            "solver_ids": solution["solver_ids"],
            "after_rmse": float(math.sqrt(np.mean(residuals * residuals))),
        })
        if support < self.config["p04"]["minimum_support"]:
            result["reason"] = "insufficient_support"
        elif np.linalg.norm(delta) > self.config["p04"]["max_dp_norm_m"]:
            result["reason"] = "dp_norm_limit"
        elif change > self.config["p04"]["max_adjacent_dp_change_m"]:
            result["reason"] = "dp_change_limit"
        else:
            result["success"], result["reason"] = True, "accepted"
            self.previous_dp = delta.copy()
        return result

    def _consider_r02_update(self, target_ns, dynamic_tag, instant, decision):
        r02 = self.config["r02"]
        combo = tuple((item["responder_id"], item["stamp_ns"])
                      for item in decision["selected"])
        self.window.append({"stamp_ns": target_ns, "combo": combo,
                            "point": dynamic_tag.copy(),
                            "target": dynamic_tag + instant})
        while (self.window and (target_ns - self.window[0]["stamp_ns"]) * 1e-9
               > r02["window_s"]):
            self.window.popleft()
        new_source_count = len(set(combo) - set(self.last_update_combo))
        if combo == self.last_update_combo:
            return False, "repeated_source_combination", np.zeros(2), 0.0, new_source_count
        if new_source_count < 2:
            return False, "fewer_than_two_new_sources", np.zeros(2), 0.0, new_source_count
        if (self.last_state_update_ns is not None
                and (target_ns - self.last_state_update_ns) * 1e-9
                < r02["minimum_update_interval_s"]):
            return False, "minimum_update_interval", np.zeros(2), 0.0, new_source_count
        unique = {}
        for item in self.window:
            unique[item["combo"]] = item
        entries = list(unique.values())
        if len(entries) < r02["minimum_distinct_combinations"]:
            return False, "window_sample_insufficient", np.zeros(2), 0.0, new_source_count
        points = np.asarray([item["point"] for item in entries])
        span = float(np.linalg.norm(np.max(points, axis=0) - np.min(points, axis=0)))
        if span < r02["minimum_span_m"]:
            return False, "window_span_insufficient", np.zeros(2), 0.0, new_source_count
        if np.linalg.matrix_rank(points - np.mean(points, axis=0)) < 2:
            return False, "window_rank_insufficient", np.zeros(2), 0.0, new_source_count
        fitted = fit_huber_rigid_increment(
            points, np.asarray([item["target"] for item in entries]))
        if fitted is None:
            return False, "huber_fit_failure", np.zeros(2), 0.0, new_source_count
        raw_yaw, raw_translation, center = fitted
        yaw_limit = math.radians(r02["max_yaw_step_deg"])
        yaw_step = float(np.clip(raw_yaw, -yaw_limit, yaw_limit))
        translation_step = clip_vector(raw_translation, r02["max_translation_step_m"])
        delta_rotation = rotation_2d(yaw_step)
        global_delta = center - delta_rotation @ center + translation_step
        self.rotation = delta_rotation @ self.rotation
        self.translation = delta_rotation @ self.translation + global_delta
        self.last_state_update_ns, self.last_update_combo = target_ns, combo
        for identity in combo:
            self.source_state_update_counts[identity] += 1
        self.translation_path_m += float(np.linalg.norm(translation_step))
        self.yaw_path_deg += abs(math.degrees(yaw_step))
        return True, "", translation_step, math.degrees(yaw_step), new_source_count

    def process_odometry(self, sample):
        self.counters["vins_odometry_count"] += 1
        if not self._add_pose(sample):
            return None, None
        stamp_ns = sample["stamp_ns"]
        if self.state == "DISABLED" or self.state == "D_INITIALIZATION_FAILED":
            return None, None
        if self.state == "WAITING_FOR_CONTROL_START":
            if stamp_ns < self.first_control_ns:
                return None, None
            if (self.minimum_pose_stamp_exclusive_ns is not None
                    and self.minimum_pose_stamp_exclusive_ns > self.freeze_ns):
                self.counters["d_waiting_for_future_control_sequence_count"] += 1
                return None, None
            self.state = "COLLECTING_D_CONTROLS"
        if self.state == "COLLECTING_D_CONTROLS":
            self._collect_control_sample(sample)
            if stamp_ns >= self.freeze_ns:
                self._initialize_d(stamp_ns)
            return None, None
        if self.state == "D_INITIALIZED":
            self.state = "R02_ACTIVE"
        if self.state != "R02_ACTIVE":
            return None, None

        pre_rotation, pre_translation = self.rotation.copy(), self.translation.copy()
        pre_yaw = math.degrees(math.atan2(pre_rotation[1, 0], pre_rotation[0, 0]))
        body_xy = self.scale * (pre_rotation @ sample["position"][:2]) + pre_translation
        target_tag = self._tag_xy(sample["position"], sample["quaternion"],
                                  pre_rotation, pre_translation)
        associated = self._associate(stamp_ns, target_tag)
        self.counters[f"associated_anchor_count_{len(associated)}"] += 1
        decision = self._p04(target_tag, associated)
        self.counters["p04_attempt_count"] += int(decision["attempted"])
        self.counters["p04_success_count"] += int(decision["success"])
        instant = (self.config["alpha"] * decision["delta"]
                   if decision["success"] else np.zeros(2))
        dynamic_corrected_body = body_xy + instant

        applied, failure_reason, translation_step, yaw_step, new_count = (
            False, "p04_not_successful", np.zeros(2), 0.0, 0)
        if decision["success"]:
            applied, failure_reason, translation_step, yaw_step, new_count = (
                self._consider_r02_update(stamp_ns, target_tag, instant, decision))
            if applied:
                self.counters["r02_update_count"] += 1
            else:
                self.counters[f"r02_skip_{failure_reason}"] += 1
        post_yaw = math.degrees(math.atan2(self.rotation[1, 0], self.rotation[0, 0]))
        selected_by_id = {item["responder_id"]: item for item in decision["selected"]}
        record = {
            "target_timestamp_ns": stamp_ns, "state": self.state,
            "pre_update_scale": self.scale, "pre_update_yaw_deg": pre_yaw,
            "pre_update_translation_x": pre_translation[0],
            "pre_update_translation_y": pre_translation[1],
            "associated_anchor_count": len(associated),
            "selected_responder_ids": ";".join(map(str, decision["solver_ids"])),
            "selected_source_timestamps_ns": ";".join(
                str(selected_by_id[value]["stamp_ns"]) for value in decision["solver_ids"]),
            "selected_ages_s": ";".join(
                repr(selected_by_id[value]["age_s"]) for value in decision["solver_ids"]),
            "selected_measured_ranges_m": ";".join(
                repr(selected_by_id[value]["measured_range_m"])
                for value in decision["solver_ids"]),
            "selected_adjusted_ranges_m": ";".join(
                repr(selected_by_id[value]["adjusted_range_m"])
                for value in decision["solver_ids"]),
            "new_source_count": new_count,
            "p04_attempted": int(decision["attempted"]),
            "p04_success": int(decision["success"]), "p04_reason": decision["reason"],
            "support_count": decision["support"],
            "estimated_dp_x": decision["delta"][0], "estimated_dp_y": decision["delta"][1],
            "instant_applied_dp_x": instant[0], "instant_applied_dp_y": instant[1],
            "dynamic_baseline_body_x": body_xy[0], "dynamic_baseline_body_y": body_xy[1],
            "dynamic_corrected_body_x": dynamic_corrected_body[0],
            "dynamic_corrected_body_y": dynamic_corrected_body[1],
            "r02_update_applied": int(applied), "r02_update_reason": failure_reason,
            "translation_update_x": translation_step[0],
            "translation_update_y": translation_step[1], "yaw_update_deg": yaw_step,
            "post_update_scale": self.scale, "post_update_yaw_deg": post_yaw,
            "post_update_translation_x": self.translation[0],
            "post_update_translation_y": self.translation[1],
            "uwb_residual_before_rmse_m": decision["before_rmse"],
            "uwb_residual_after_rmse_m": decision["after_rmse"],
            "condition": decision["condition"], "gdop": decision["gdop"],
        }
        state_record = dict(record) if applied else None
        output = {
            "stamp_ns": stamp_ns, "baseline_xy": body_xy,
            "corrected_xy": dynamic_corrected_body,
            "yaw_rotation": pre_rotation, "scale": self.scale,
            "source_sample": sample,
        }
        return record, {"output": output, "state_record": state_record}

    def summary(self):
        initialization = None
        if self.initialization is not None:
            initialization = {
                key: (value.tolist() if isinstance(value, np.ndarray) else value)
                for key, value in self.initialization.items()
            }
        initial_translation = (np.asarray(self.initialization["translation"])
                               if self.initialization else np.zeros(2))
        initial_yaw = (self.initialization["yaw_deg"] if self.initialization else math.nan)
        final_yaw = (math.degrees(math.atan2(self.rotation[1, 0], self.rotation[0, 0]))
                     if self.rotation is not None else math.nan)
        return {
            "state": self.state,
            "failure_reason": self.failure_reason,
            "initialization": initialization,
            "counters": dict(self.counters),
            "maximum_state_update_count_per_source": max(
                self.source_state_update_counts.values(), default=0),
            "distinct_source_measurement_count": len(self.source_output_use_counts),
            "distinct_sources_reused_for_output": sum(
                count > 1 for count in self.source_output_use_counts.values()),
            "maximum_output_use_count_per_source": max(
                self.source_output_use_counts.values(), default=0),
            "translation_path_m": self.translation_path_m,
            "net_translation_change_m": (float(np.linalg.norm(self.translation - initial_translation))
                                           if self.translation is not None else math.nan),
            "yaw_path_deg": self.yaw_path_deg,
            "net_yaw_change_deg": (final_yaw - initial_yaw
                                   if math.isfinite(final_yaw) else math.nan),
            "final_scale": self.scale,
            "final_yaw_deg": final_yaw,
            "final_translation": (self.translation.tolist()
                                  if self.translation is not None else None),
            "internal_vins_reboot_detection_available": False,
            "initialization_group_ids": list(self.initialization_group_ids),
            "initialization_segment_ids": list(self.initialization_segments),
            "generation": self.generation,
            "evaluation_group_ids": list(self.evaluation_group_ids),
            "first_control_stamp_ns": self.first_control_ns,
            "freeze_stamp_ns": self.freeze_ns,
        }
