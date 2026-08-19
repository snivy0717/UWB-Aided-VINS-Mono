#!/usr/bin/env python3

import argparse
import collections
import csv
import math
import os
import sys

import rosbag
import rospy
from vins_estimator.msg import UWBRange


EXPECTED_FIELDS = [
    "phone_timestamp_ns",
    "phone_timestamp_s",
    "host_timestamp_s",
    "embedded_timestamp_ms",
    "embedded_unwrapped_ms",
    "responder_id",
    "range_status",
    "precision_range_m",
    "precision_range_error_m",
    "noise",
    "vpeak",
    "snr_db",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a phone-time-aligned RangeNet CSV to a UWB-only ROS bag."
    )
    parser.add_argument("--input-csv", required=True, help="Aligned UWB CSV input path.")
    parser.add_argument("--output-bag", required=True, help="New UWB-only bag path.")
    parser.add_argument("--topic", default="/uwb/range", help="Output UWB topic.")
    parser.add_argument(
        "--requester-id", type=int, default=102, help="Requester node ID."
    )
    return parser.parse_args()


def parse_int(row, field, csv_line, minimum, maximum):
    raw_value = row[field]
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "CSV line {}: field '{}' cannot be parsed as an integer: {!r}".format(
                csv_line, field, raw_value
            )
        ) from error
    if not minimum <= value <= maximum:
        raise ValueError(
            "CSV line {}: field '{}'={} is outside [{}, {}]".format(
                csv_line, field, value, minimum, maximum
            )
        )
    return value


def parse_float(row, field, csv_line, allow_empty_nan=False):
    raw_value = row[field]
    if allow_empty_nan and (raw_value is None or raw_value.strip() == ""):
        return float("nan")
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "CSV line {}: field '{}' cannot be parsed as a float: {!r}".format(
                csv_line, field, raw_value
            )
        ) from error
    if not math.isfinite(value) and not (allow_empty_nan and math.isnan(value)):
        raise ValueError(
            "CSV line {}: field '{}' must be finite: {!r}".format(
                csv_line, field, raw_value
            )
        )
    return value


def load_rows(input_csv):
    records = []
    previous_timestamp = None

    with open(input_csv, "r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames != EXPECTED_FIELDS:
            raise ValueError(
                "CSV header mismatch: expected {!r}, got {!r}".format(
                    EXPECTED_FIELDS, reader.fieldnames
                )
            )

        for csv_line, row in enumerate(reader, start=2):
            phone_timestamp_s = parse_float(row, "phone_timestamp_s", csv_line)
            if previous_timestamp is not None and phone_timestamp_s < previous_timestamp:
                raise ValueError(
                    "CSV line {}: phone_timestamp_s {} is earlier than previous {}".format(
                        csv_line, phone_timestamp_s, previous_timestamp
                    )
                )
            previous_timestamp = phone_timestamp_s

            records.append(
                {
                    "phone_timestamp_s": phone_timestamp_s,
                    "host_timestamp_s": parse_float(
                        row, "host_timestamp_s", csv_line
                    ),
                    "embedded_timestamp_raw_ms": parse_int(
                        row, "embedded_timestamp_ms", csv_line, 0, 2**32 - 1
                    ),
                    "embedded_timestamp_unwrapped_ms": parse_int(
                        row, "embedded_unwrapped_ms", csv_line, 0, 2**64 - 1
                    ),
                    "responder_id": parse_int(
                        row, "responder_id", csv_line, 0, 2**32 - 1
                    ),
                    "range_status": parse_int(
                        row, "range_status", csv_line, 0, 2**8 - 1
                    ),
                    "precision_range_m": parse_float(
                        row, "precision_range_m", csv_line
                    ),
                    "precision_range_error_estimate_m": parse_float(
                        row, "precision_range_error_m", csv_line
                    ),
                    "noise": parse_int(row, "noise", csv_line, 0, 2**16 - 1),
                    "vpeak": parse_int(row, "vpeak", csv_line, 0, 2**16 - 1),
                    "snr_db": parse_float(
                        row, "snr_db", csv_line, allow_empty_nan=True
                    ),
                }
            )

    return records


def format_stamp(stamp):
    return "{}.{:09d}".format(stamp.secs, stamp.nsecs)


def write_bag(records, output_bag, topic, requester_id):
    responder_counts = collections.Counter()
    status_counts = collections.Counter()
    first_stamp = None
    last_stamp = None

    with rosbag.Bag(output_bag, "w") as bag:
        for sequence, record in enumerate(records):
            message = UWBRange()
            message.header.seq = sequence
            message.header.stamp = rospy.Time.from_sec(record["phone_timestamp_s"])
            message.header.frame_id = ""
            message.requester_id = requester_id
            message.responder_id = record["responder_id"]
            message.range_status = record["range_status"]
            message.precision_range_m = record["precision_range_m"]
            message.precision_range_error_estimate_m = record[
                "precision_range_error_estimate_m"
            ]
            message.noise = record["noise"]
            message.vpeak = record["vpeak"]
            message.snr_db = record["snr_db"]
            message.embedded_timestamp_raw_ms = record[
                "embedded_timestamp_raw_ms"
            ]
            message.embedded_timestamp_unwrapped_ms = record[
                "embedded_timestamp_unwrapped_ms"
            ]
            message.host_timestamp_s = record["host_timestamp_s"]

            bag.write(topic, message, message.header.stamp)

            responder_counts[message.responder_id] += 1
            status_counts[message.range_status] += 1
            if first_stamp is None:
                first_stamp = message.header.stamp
            last_stamp = message.header.stamp

    return responder_counts, status_counts, first_stamp, last_stamp


def main():
    args = parse_args()

    if not 0 <= args.requester_id <= 2**32 - 1:
        raise ValueError("--requester-id must be in [0, 4294967295]")
    if os.path.lexists(args.output_bag):
        raise FileExistsError(
            "Output bag already exists; refusing to overwrite: {}".format(
                args.output_bag
            )
        )

    records = load_rows(args.input_csv)
    responder_counts, status_counts, first_stamp, last_stamp = write_bag(
        records, args.output_bag, args.topic, args.requester_id
    )

    print("Input rows: {}".format(len(records)))
    print("Written messages: {}".format(len(records)))
    print("Topic: {}".format(args.topic))
    print("Requester ID: {}".format(args.requester_id))
    print("Responder counts: {}".format(dict(sorted(responder_counts.items()))))
    print("Range status counts: {}".format(dict(sorted(status_counts.items()))))
    print("First header.stamp: {}".format(format_stamp(first_stamp)))
    print("Last header.stamp: {}".format(format_stamp(last_stamp)))
    print("Output bag: {}".format(os.path.abspath(args.output_bag)))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        sys.exit(1)
