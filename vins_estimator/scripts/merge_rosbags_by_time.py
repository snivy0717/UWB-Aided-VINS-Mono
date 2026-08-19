#!/usr/bin/env python3

import argparse
import collections
import heapq
import os
import sys

import rosbag


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge two or more ROS bags by bag record time."
    )
    parser.add_argument(
        "--input-bag",
        action="append",
        required=True,
        help="Input bag path. Repeat this option for every input bag.",
    )
    parser.add_argument("--output-bag", required=True, help="New output bag path.")
    args = parser.parse_args()
    if len(args.input_bag) < 2:
        parser.error("at least two --input-bag arguments are required")
    return args


def canonical_path(path):
    return os.path.realpath(os.path.abspath(path))


def validate_paths(input_paths, output_path):
    canonical_output = canonical_path(output_path)
    for input_path in input_paths:
        if not os.path.isfile(input_path):
            raise FileNotFoundError("Input bag does not exist: {}".format(input_path))
        if canonical_path(input_path) == canonical_output:
            raise ValueError(
                "Input bag and output bag refer to the same file: {}".format(
                    input_path
                )
            )

    if os.path.lexists(output_path):
        raise FileExistsError(
            "Output bag already exists; refusing to overwrite: {}".format(
                output_path
            )
        )

    partial_path = output_path + ".partial"
    if os.path.lexists(partial_path):
        raise FileExistsError(
            "Temporary output already exists; refusing to remove or overwrite it: {}".format(
                partial_path
            )
        )
    return partial_path


def format_time(timestamp):
    if timestamp is None:
        return "none"
    return "{}.{:09d}".format(timestamp.secs, timestamp.nsecs)


def close_bags(bags):
    first_error = None
    for bag in bags:
        try:
            bag.close()
        except Exception as error:
            if first_error is None:
                first_error = error
    if first_error is not None:
        raise first_error


def merge_bags(input_paths, output_path):
    partial_path = validate_paths(input_paths, output_path)
    input_bags = []
    output_bag = None
    partial_owned = False

    topic_counts = collections.Counter()
    total_count = 0
    first_time = None
    last_time = None

    try:
        for input_path in input_paths:
            input_bags.append(rosbag.Bag(input_path, "r"))

        partial_fd = os.open(
            partial_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
        )
        os.close(partial_fd)
        partial_owned = True

        output_bag = rosbag.Bag(
            partial_path, "w", compression=rosbag.Compression.NONE
        )
        iterators = [
            bag.read_messages(return_connection_header=True) for bag in input_bags
        ]

        heap = []
        stream_sequences = [0] * len(iterators)
        for input_index, iterator in enumerate(iterators):
            try:
                item = next(iterator)
            except StopIteration:
                continue
            heapq.heappush(
                heap,
                (
                    item.timestamp.to_nsec(),
                    input_index,
                    stream_sequences[input_index],
                    item,
                ),
            )

        while heap:
            _, input_index, _, item = heapq.heappop(heap)
            topic, message, record_time, connection_header = item

            if last_time is not None and record_time < last_time:
                raise RuntimeError(
                    "Merged record time moved backwards: {} after {}".format(
                        format_time(record_time), format_time(last_time)
                    )
                )

            output_bag.write(
                topic,
                message,
                record_time,
                connection_header=connection_header,
            )

            if first_time is None:
                first_time = record_time
            last_time = record_time
            total_count += 1
            topic_counts[topic] += 1

            if total_count % 10000 == 0:
                print(
                    "Merged {} messages; current record time {}".format(
                        total_count, format_time(record_time)
                    ),
                    flush=True,
                )

            stream_sequences[input_index] += 1
            try:
                next_item = next(iterators[input_index])
            except StopIteration:
                continue
            heapq.heappush(
                heap,
                (
                    next_item.timestamp.to_nsec(),
                    input_index,
                    stream_sequences[input_index],
                    next_item,
                ),
            )

        output_bag.close()
        output_bag = None
        close_bags(input_bags)
        input_bags = []

        if os.path.lexists(output_path):
            raise FileExistsError(
                "Output bag appeared during merge; refusing to overwrite: {}".format(
                    output_path
                )
            )
        os.rename(partial_path, output_path)
        partial_owned = False

    except BaseException:
        if output_bag is not None:
            try:
                output_bag.close()
            except Exception:
                pass
        for bag in input_bags:
            try:
                bag.close()
            except Exception:
                pass
        if partial_owned and os.path.lexists(partial_path):
            try:
                os.remove(partial_path)
            except Exception as cleanup_error:
                print(
                    "ERROR: failed to remove current partial file '{}': {}".format(
                        partial_path, cleanup_error
                    ),
                    file=sys.stderr,
                )
        raise

    print("Input bags:")
    for input_path in input_paths:
        print("  {}".format(os.path.abspath(input_path)))
    print("Output bag: {}".format(os.path.abspath(output_path)))
    print("Topic counts:")
    for topic, count in sorted(topic_counts.items()):
        print("  {}: {}".format(topic, count))
    print("Total messages: {}".format(total_count))
    print("First record time: {}".format(format_time(first_time)))
    print("Last record time: {}".format(format_time(last_time)))


def main():
    args = parse_args()
    merge_bags(args.input_bag, args.output_bag)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("ERROR: merge interrupted", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print("ERROR: {}".format(error), file=sys.stderr)
        sys.exit(1)
