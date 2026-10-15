#!/usr/bin/env python3
"""Independent ROS diagnostic-only dynamic map_from_vins publisher."""

import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml

import rospy
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Header
from vins_estimator.msg import UWBMapTransform, UWBRange

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from uwb_dynamic_map_core import (
    AsyncCsvWriter,
    DynamicMapCore,
    load_configuration,
    load_inputs,
    quaternion_multiply,
)


PER_UPDATE_FIELDS = (
    "target_timestamp_ns", "state", "pre_update_scale", "pre_update_yaw_deg",
    "pre_update_translation_x", "pre_update_translation_y", "associated_anchor_count",
    "selected_responder_ids", "selected_source_timestamps_ns", "selected_ages_s",
    "selected_measured_ranges_m", "selected_adjusted_ranges_m", "new_source_count",
    "p04_attempted", "p04_success", "p04_reason", "support_count",
    "estimated_dp_x", "estimated_dp_y", "instant_applied_dp_x", "instant_applied_dp_y",
    "dynamic_baseline_body_x", "dynamic_baseline_body_y",
    "dynamic_corrected_body_x", "dynamic_corrected_body_y",
    "r02_update_applied", "r02_update_reason", "translation_update_x",
    "translation_update_y", "yaw_update_deg", "post_update_scale",
    "post_update_yaw_deg", "post_update_translation_x", "post_update_translation_y",
    "uwb_residual_before_rmse_m", "uwb_residual_after_rmse_m", "condition", "gdop",
)
VINS_INPUT_FIELDS = (
    "arrival_index", "header_stamp_ns", "header_frame_id", "child_frame_id",
    "position_x", "position_y", "position_z", "orientation_w", "orientation_x",
    "orientation_y", "orientation_z", "linear_velocity_x", "linear_velocity_y",
    "linear_velocity_z", "angular_velocity_x", "angular_velocity_y", "angular_velocity_z",
    "pose_covariance", "twist_covariance",
)
UWB_INPUT_FIELDS = (
    "arrival_index", "header_stamp_ns", "requester_id", "responder_id", "range_status",
    "precision_range_m", "precision_range_error_estimate_m", "noise", "vpeak", "snr_db",
    "embedded_timestamp_raw_ms", "embedded_timestamp_unwrapped_ms", "host_timestamp_s",
    "stored_in_history", "storage_reason",
)
SEGMENT_FIELDS = (
    "segment_id", "sample_count", "requested_start_timestamp_ns",
    "requested_end_timestamp_ns", "actual_first_timestamp_ns", "actual_last_timestamp_ns",
    "tag_vins_mean_x", "tag_vins_mean_y", "tag_vins_std_x", "tag_vins_std_y",
)
REBOOT_EVENT_FIELDS = (
    "receive_index", "event_type", "reboot_sequence", "reboot_stamp_ns",
    "callback_receive_wall_time", "last_processed_vins_stamp_ns", "late_event",
    "pre_reset_state", "post_reset_state", "d_sample_count", "uwb_cache_count",
    "r02_window_count", "reset_reason",
)


def stamp_to_ns(stamp):
    return int(stamp.secs) * 1000000000 + int(stamp.nsecs)


def covariance_text(values):
    return ";".join(repr(float(value)) for value in values)


class UwbDynamicMapDiagnosticNode:
    def __init__(self):
        config_path = rospy.get_param("~config_file")
        self.config_path = str(Path(config_path).expanduser().resolve())
        self.config = load_configuration(self.config_path)
        anchors, lever, groups, stops = load_inputs(self.config)
        self.core = DynamicMapCore(self.config, anchors, lever, groups, stops)
        schemas = {
            "online_dynamic_map_per_update.csv": PER_UPDATE_FIELDS,
            "online_dynamic_map_state_updates.csv": PER_UPDATE_FIELDS,
            "online_dynamic_map_initialization_segments.csv": SEGMENT_FIELDS,
            "online_input_vins_odometry.csv": VINS_INPUT_FIELDS,
            "online_input_uwb_callbacks.csv": UWB_INPUT_FIELDS,
            "online_internal_reboot_events.csv": REBOOT_EVENT_FIELDS,
        }
        self.writer = AsyncCsvWriter(self.config["output_dir"], schemas)
        self.lock = threading.RLock()
        self.arrival_index = 0
        self.closed = False
        self.initialization_rows_written = False
        self.last_processed_vins_stamp_ns = None
        self.internal_reboot_event_count = 0
        self.external_restart_event_count = 0
        self.late_internal_reboot_event_count = 0
        self.last_internal_reboot_stamp_ns = None
        self.dynamic_publication_before_last_reboot = 0
        self.dynamic_publication_after_last_reboot_before_reinitialization = 0
        self.d_initialization_after_last_reset = False
        self.pending_reset_stamp_ns = None
        self.first_vins_stamp_after_last_reset_ns = None
        self.baseline_publisher = rospy.Publisher(
            self.config["baseline_odometry_topic"], Odometry, queue_size=1000)
        self.corrected_publisher = rospy.Publisher(
            self.config["corrected_odometry_topic"], Odometry, queue_size=1000)
        self.transform_publisher = rospy.Publisher(
            "/vins_estimator/uwb_map_transform", UWBMapTransform,
            queue_size=10, latch=True)
        self.uwb_subscriber = rospy.Subscriber(
            self.config["uwb_topic"], UWBRange, self.uwb_callback,
            queue_size=int(self.config.get("subscriber_queue_size", 2000)))
        self.vins_subscriber = rospy.Subscriber(
            self.config["vins_odometry_topic"], Odometry, self.odometry_callback,
            queue_size=int(self.config.get("subscriber_queue_size", 2000)))
        self.reset_subscriber = None
        reset_topic = self.config.get("external_reset_topic", "")
        if reset_topic:
            self.reset_subscriber = rospy.Subscriber(
                reset_topic, Bool, self.external_reset_callback, queue_size=10)
        self.controlled_invalidation_subscriber = None
        controlled_topic = self.config.get("controlled_invalidation_topic", "")
        if controlled_topic:
            self.controlled_invalidation_subscriber = rospy.Subscriber(
                controlled_topic, Bool, self.controlled_invalidation_callback,
                queue_size=1)
        self.internal_reboot_subscriber = rospy.Subscriber(
            self.config["internal_reboot_topic"], Header,
            self.internal_reboot_callback, queue_size=10)
        rospy.on_shutdown(self.shutdown)
        self._publish_transform_invalid(rospy.Time(0))
        rospy.loginfo("UWB dynamic map diagnostic node ready: state=%s output=%s",
                      self.core.state, self.config["output_dir"])
        rospy.loginfo("Internal VINS reboot notifications: topic='%s' type=std_msgs/Header",
                      self.config["internal_reboot_topic"])

    def _next_arrival(self):
        self.arrival_index += 1
        return self.arrival_index

    def uwb_callback(self, message):
        with self.lock:
            arrival = self._next_arrival()
            stamp_ns = stamp_to_ns(message.header.stamp)
            measurement = {
                "arrival_index": arrival,
                "stamp_ns": stamp_ns,
                "requester_id": int(message.requester_id),
                "responder_id": int(message.responder_id),
                "range_status": int(message.range_status),
                "measured_range_m": float(message.precision_range_m),
            }
            stored, reason = self.core.add_uwb(measurement)
            self.writer.write("online_input_uwb_callbacks.csv", {
                "arrival_index": arrival, "header_stamp_ns": stamp_ns,
                "requester_id": message.requester_id,
                "responder_id": message.responder_id, "range_status": message.range_status,
                "precision_range_m": message.precision_range_m,
                "precision_range_error_estimate_m": message.precision_range_error_estimate_m,
                "noise": message.noise, "vpeak": message.vpeak, "snr_db": message.snr_db,
                "embedded_timestamp_raw_ms": message.embedded_timestamp_raw_ms,
                "embedded_timestamp_unwrapped_ms": message.embedded_timestamp_unwrapped_ms,
                "host_timestamp_s": message.host_timestamp_s,
                "stored_in_history": int(stored), "storage_reason": reason,
            })

    def odometry_callback(self, message):
        with self.lock:
            arrival = self._next_arrival()
            stamp_ns = stamp_to_ns(message.header.stamp)
            self.last_processed_vins_stamp_ns = stamp_ns
            if (self.pending_reset_stamp_ns is not None
                    and stamp_ns > self.pending_reset_stamp_ns
                    and self.first_vins_stamp_after_last_reset_ns is None):
                self.first_vins_stamp_after_last_reset_ns = stamp_ns
            sample = {
                "arrival_index": arrival,
                "stamp_ns": stamp_ns,
                "position": np.asarray([
                    message.pose.pose.position.x, message.pose.pose.position.y,
                    message.pose.pose.position.z], dtype=float),
                "quaternion": np.asarray([
                    message.pose.pose.orientation.w, message.pose.pose.orientation.x,
                    message.pose.pose.orientation.y, message.pose.pose.orientation.z], dtype=float),
                "linear_velocity": np.asarray([
                    message.twist.twist.linear.x, message.twist.twist.linear.y,
                    message.twist.twist.linear.z], dtype=float),
                "angular_velocity": np.asarray([
                    message.twist.twist.angular.x, message.twist.twist.angular.y,
                    message.twist.twist.angular.z], dtype=float),
            }
            self.writer.write("online_input_vins_odometry.csv", {
                "arrival_index": arrival, "header_stamp_ns": stamp_ns,
                "header_frame_id": message.header.frame_id,
                "child_frame_id": message.child_frame_id,
                "position_x": sample["position"][0], "position_y": sample["position"][1],
                "position_z": sample["position"][2],
                "orientation_w": sample["quaternion"][0],
                "orientation_x": sample["quaternion"][1],
                "orientation_y": sample["quaternion"][2],
                "orientation_z": sample["quaternion"][3],
                "linear_velocity_x": sample["linear_velocity"][0],
                "linear_velocity_y": sample["linear_velocity"][1],
                "linear_velocity_z": sample["linear_velocity"][2],
                "angular_velocity_x": sample["angular_velocity"][0],
                "angular_velocity_y": sample["angular_velocity"][1],
                "angular_velocity_z": sample["angular_velocity"][2],
                "pose_covariance": covariance_text(message.pose.covariance),
                "twist_covariance": covariance_text(message.twist.covariance),
            })
            record, event = self.core.process_odometry(sample)
            if self.core.initialization is not None and not self.initialization_rows_written:
                for row in self.core.segment_records:
                    self.writer.write("online_dynamic_map_initialization_segments.csv", row)
                self.initialization_rows_written = True
                self.d_initialization_after_last_reset = True
                self._publish_frozen_initialization()
                rospy.loginfo("D Sim(2) initialized: scale=%.12f yaw=%.9f deg t=[%.9f, %.9f] rank=%d rmse=%.6f",
                              self.core.scale, self.core.initialization["yaw_deg"],
                              self.core.translation[0], self.core.translation[1],
                              self.core.initialization["rank"],
                              self.core.initialization["rmse_m"])
            if self.core.state == "D_INITIALIZATION_FAILED":
                rospy.logerr_throttle(5.0, "D initialization failed: %s", self.core.failure_reason)
            if record is None:
                return
            self.writer.write("online_dynamic_map_per_update.csv", record)
            if event["state_record"] is not None:
                self.writer.write("online_dynamic_map_state_updates.csv", event["state_record"])
            self._publish_pair(message, event["output"])
            rospy.loginfo_throttle(
                5.0, "UWB dynamic map: state=%s p04=%s updates=%d scale=%.9f yaw=%.6f",
                self.core.state, bool(record["p04_success"]),
                self.core.counters["r02_update_count"], self.core.scale,
                record["post_update_yaw_deg"])

    def _output_odometry(self, source, output, corrected):
        message = Odometry()
        message.header.stamp = source.header.stamp
        message.header.frame_id = self.config["frame_id"]
        message.child_frame_id = self.config["child_frame_id"]
        xy = output["corrected_xy"] if corrected else output["baseline_xy"]
        message.pose.pose.position.x = float(xy[0])
        message.pose.pose.position.y = float(xy[1])
        message.pose.pose.position.z = source.pose.pose.position.z
        yaw = math.atan2(output["yaw_rotation"][1, 0], output["yaw_rotation"][0, 0])
        map_quaternion = quaternion_multiply(
            np.asarray([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]),
            output["source_sample"]["quaternion"])
        message.pose.pose.orientation.w = float(map_quaternion[0])
        message.pose.pose.orientation.x = float(map_quaternion[1])
        message.pose.pose.orientation.y = float(map_quaternion[2])
        message.pose.pose.orientation.z = float(map_quaternion[3])
        linear_xy = output["scale"] * (
            output["yaw_rotation"] @ output["source_sample"]["linear_velocity"][:2])
        message.twist.twist.linear.x = float(linear_xy[0])
        message.twist.twist.linear.y = float(linear_xy[1])
        message.twist.twist.linear.z = source.twist.twist.linear.z
        rotation3 = np.eye(3)
        rotation3[:2, :2] = output["yaw_rotation"]
        angular = rotation3 @ output["source_sample"]["angular_velocity"]
        message.twist.twist.angular.x = float(angular[0])
        message.twist.twist.angular.y = float(angular[1])
        message.twist.twist.angular.z = float(angular[2])
        # The source publishes zero/unspecified covariance.  Diagnostic output
        # does not invent transformed uncertainty, so both covariance arrays
        # intentionally remain their ROS default zeros.
        return message

    def _publish_pair(self, source, output):
        if self.last_internal_reboot_stamp_ns is not None and not self.d_initialization_after_last_reset:
            self.dynamic_publication_after_last_reboot_before_reinitialization += 1
        self.baseline_publisher.publish(self._output_odometry(source, output, False))
        self.corrected_publisher.publish(self._output_odometry(source, output, True))
        self.core.counters["baseline_publish_count"] += 1
        self.core.counters["corrected_publish_count"] += 1

    def external_reset_callback(self, message):
        if not message.data:
            return
        with self.lock:
            self._handle_reset(
                "external_feature_tracker_restart", "", self.last_processed_vins_stamp_ns,
                "feature_tracker_restart")
            rospy.logwarn("External feature_tracker restart reset dynamic UWB map state")

    def controlled_invalidation_callback(self, message):
        if not message.data:
            return
        with self.lock:
            self._handle_reset(
                "controlled_d_invalid", "", self.last_processed_vins_stamp_ns,
                "controlled_d_invalid")
            rospy.logwarn("Controlled diagnostic D invalidation published")

    def internal_reboot_callback(self, message):
        with self.lock:
            self._handle_reset(
                "internal_estimator_reboot", int(message.seq), stamp_to_ns(message.stamp),
                "internal_estimator_reboot")
            rospy.logwarn("Internal estimator reboot reset dynamic UWB map state: seq=%u stamp=%.9f",
                          message.seq, message.stamp.to_sec())

    def _handle_reset(self, event_type, sequence, stamp_ns, reason):
        receive_index = self._next_arrival()
        pre_state = self.core.state
        d_sample_count = sum(len(values) for values in self.core.control_samples.values())
        uwb_cache_count = sum(len(values) for values in self.core.histories.values())
        r02_window_count = len(self.core.window)
        late = bool(stamp_ns is not None and self.last_processed_vins_stamp_ns is not None
                    and self.last_processed_vins_stamp_ns > stamp_ns)
        if event_type == "internal_estimator_reboot":
            self.internal_reboot_event_count += 1
            self.late_internal_reboot_event_count += int(late)
            self.last_internal_reboot_stamp_ns = stamp_ns
            self.dynamic_publication_before_last_reboot = self.core.counters[
                "baseline_publish_count"]
        else:
            self.external_restart_event_count += 1
        self.core.reset(reason, reject_uwb_through_ns=stamp_ns)
        reset_stamp = rospy.Time(0)
        if stamp_ns is not None:
            reset_stamp = rospy.Time(int(stamp_ns // 1000000000),
                                     int(stamp_ns % 1000000000))
        self._publish_transform_invalid(reset_stamp)
        self.initialization_rows_written = False
        self.d_initialization_after_last_reset = False
        self.pending_reset_stamp_ns = stamp_ns
        self.first_vins_stamp_after_last_reset_ns = None
        self.writer.write("online_internal_reboot_events.csv", {
            "receive_index": receive_index, "event_type": event_type,
            "reboot_sequence": sequence, "reboot_stamp_ns": stamp_ns,
            "callback_receive_wall_time": time.time(),
            "last_processed_vins_stamp_ns": self.last_processed_vins_stamp_ns,
            "late_event": int(late), "pre_reset_state": pre_state,
            "post_reset_state": self.core.state, "d_sample_count": d_sample_count,
            "uwb_cache_count": uwb_cache_count, "r02_window_count": r02_window_count,
            "reset_reason": reason,
        })

    def _publish_transform_invalid(self, stamp):
        if not hasattr(self, "transform_publisher"):
            return
        message = UWBMapTransform()
        message.header.stamp = stamp
        message.generation = self.core.generation
        message.valid = False
        message.frozen = False
        message.freeze_timestamp_ns = 0
        self.transform_publisher.publish(message)

    def _publish_frozen_initialization(self):
        if not hasattr(self, "transform_publisher"):
            return
        initialization = self.core.initialization
        if initialization is None:
            return
        freeze_ns = int(initialization["initialization_stamp_ns"])
        rotation = np.asarray(initialization["rotation"], dtype=float)
        translation = np.asarray(initialization["translation"], dtype=float)
        message = UWBMapTransform()
        message.header.stamp = rospy.Time(int(freeze_ns // 1000000000),
                                          int(freeze_ns % 1000000000))
        message.generation = self.core.generation
        message.valid = True
        message.frozen = True
        message.scale = float(initialization["scale"])
        message.yaw_rad = float(math.atan2(rotation[1, 0], rotation[0, 0]))
        message.translation_x_m = float(translation[0])
        message.translation_y_m = float(translation[1])
        message.freeze_timestamp_ns = freeze_ns
        self.transform_publisher.publish(message)

    def shutdown(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            summary = self.core.summary()
            summary.update({
                "config_file": self.config_path,
                "output_semantics": {
                    "frame_id": self.config["frame_id"],
                    "child_frame_id": self.config["child_frame_id"],
                    "position_xy": "Sim(2)-mapped VINS body; corrected topic adds alpha*dP",
                    "position_z": "input VINS body z, unmodified and not map-calibrated",
                    "orientation": "input body orientation left-multiplied by map_from_vins yaw",
                    "linear_twist_xy": "scale*R_map_vins*input VINS linear velocity xy",
                    "linear_twist_z": "input VINS z velocity, unmodified",
                    "angular_twist": "input angular vector rotated by map_from_vins yaw",
                    "covariance": "all zeros; diagnostic node does not infer transformed covariance",
                },
                "p04": self.config["p04"], "r02": self.config["r02"],
                "alpha": self.config["alpha"], "max_age_s": self.config["max_age_s"],
                "internal_reboot_event_count": self.internal_reboot_event_count,
                "external_restart_event_count": self.external_restart_event_count,
                "late_internal_reboot_event_count": self.late_internal_reboot_event_count,
                "reset_count": self.core.counters["reset_count"],
                "D_initialization_after_last_reset": self.d_initialization_after_last_reset,
                "last_internal_reboot_stamp_ns": self.last_internal_reboot_stamp_ns,
                "dynamic_publication_before_last_reboot": self.dynamic_publication_before_last_reboot,
                "dynamic_publication_after_last_reboot_before_reinitialization": (
                    self.dynamic_publication_after_last_reboot_before_reinitialization),
                "first_vins_stamp_after_last_reset_ns": self.first_vins_stamp_after_last_reset_ns,
                "internal_vins_reboot_detection_available": True,
            })
            self.writer.close()
            with (Path(self.config["output_dir"]) / "online_dynamic_map_summary.yaml").open("w") as stream:
                yaml.safe_dump(summary, stream, sort_keys=False)
            rospy.loginfo("UWB dynamic map diagnostic shutdown complete; CSV queues flushed")


def main():
    rospy.init_node("uwb_dynamic_map_diagnostic", anonymous=False)
    UwbDynamicMapDiagnosticNode()
    rospy.spin()


if __name__ == "__main__":
    main()
