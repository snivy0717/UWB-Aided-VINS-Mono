#!/usr/bin/env python3
"""Apply the frozen text3 per-anchor UWB gates to the 16_22_28 saved runs.

This is an offline, causal replay.  Gate parameters are loaded verbatim from the
text3 result directory; stop/map truth is loaded only after gate, association,
and localization results have been frozen in memory.
"""
import argparse
import csv
import hashlib
import importlib.util
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
RUN_NAMES = ("run1_20260908_100000", "run2_20260908_103000")
MAIN_SCHEMES = ("status_only", "temporal_physical_only", "causal_combined")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GATE = load_module("cross_bag_gate", HERE / "validate_causal_uwb_range_outlier_gate_text3.py")
DOWN = load_module("cross_bag_downstream", HERE / "compare_frozen_uwb_range_gates_downstream_text3.py")
BASE = DOWN.BASE


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen-results", required=True, type=Path)
    p.add_argument("--downstream-results", required=True, type=Path)
    p.add_argument("--clean-repeat-root", required=True, type=Path)
    p.add_argument("--bag", required=True, type=Path)
    p.add_argument("--stops", required=True, type=Path)
    p.add_argument("--controls", required=True, type=Path)
    p.add_argument("--anchors", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--max-age-s", type=float, default=0.24)
    p.add_argument("--tag-height-m", type=float, default=0.3)
    p.add_argument("--overwrite", action="store_true")
    return p


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = list(fields or [])
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    if not fields:
        fields = ["status", "reason"]
        rows = [{"status": "not_applicable", "reason": "no records"}]
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare_output(path, overwrite=False):
    path = Path(path)
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(f"refusing to overwrite non-empty output: {path}")
    path.mkdir(parents=True, exist_ok=True)


def finite_stats(values):
    a = np.asarray([float(x) for x in values if math.isfinite(float(x))], dtype=float)
    if not len(a):
        return {"count": 0, "mean": math.nan, "median": math.nan, "rmse": math.nan,
                "p50": math.nan, "p90": math.nan, "p95": math.nan,
                "p99": math.nan, "maximum": math.nan}
    return {"count": int(len(a)), "mean": float(np.mean(a)), "median": float(np.median(a)),
            "rmse": float(np.sqrt(np.mean(a * a))), "p50": float(np.quantile(a, .5)),
            "p90": float(np.quantile(a, .9)), "p95": float(np.quantile(a, .95)),
            "p99": float(np.quantile(a, .99)), "maximum": float(np.max(a))}


def semicolon(values):
    return ";".join(str(x) for x in values)


def input_record(name, path):
    p = Path(path).resolve()
    return {"name": name, "path": str(p), "size_bytes": p.stat().st_size,
            "mtime_ns": p.stat().st_mtime_ns, "sha256": sha256(p)}


def bag_metadata(path):
    command = ["rosbag", "info", "--yaml", str(path)]
    proc = subprocess.run(command, check=True, text=True, capture_output=True)
    raw = yaml.safe_load(proc.stdout)
    topics = {x["topic"]: {"type": x["type"], "messages": int(x["messages"])}
              for x in raw.get("topics", [])}
    return {"path": str(Path(path).resolve()), "start_s": float(raw["start"]),
            "end_s": float(raw["end"]), "duration_s": float(raw["duration"]),
            "message_count": int(raw["messages"]), "topics": topics}


def load_frozen_parameters(path):
    frozen = yaml.safe_load(Path(path).read_text())
    parameters = []
    for raw in frozen["parameters"]:
        row = dict(raw)
        row["responder_id"] = int(row["responder_id"])
        row["quality_enabled"] = {
            "snr_db": bool(int(row["quality_enabled_snr_db"])),
            "vpeak": bool(int(row["quality_enabled_vpeak"])),
            "noise": bool(int(row["quality_enabled_noise"])),
        }
        parameters.append(row)
    if tuple(sorted(x["responder_id"] for x in parameters)) != GATE.ANCHORS:
        raise ValueError("frozen parameter anchor IDs differ from production gate")
    constants = {
        "rule_version": frozen["rule_version"], "vmax_mps": float(frozen["vmax_mps"]),
        "history_length": int(frozen["history_length"]),
        "mad_multiplier": float(frozen["mad_multiplier"]),
        "quality_votes": int(frozen["quality_votes"]),
        "recovery_count": int(frozen["recovery_count"]),
        "raw_gap_s": float(frozen["raw_gap_s"]),
        "range_resolution_floor_m": float(frozen["range_resolution_floor_m"]),
    }
    expected = {"vmax_mps": GATE.V_MAX_MPS, "history_length": GATE.MAIN_HISTORY,
                "mad_multiplier": GATE.MAIN_MAD_MULTIPLIER,
                "quality_votes": GATE.MAIN_QUALITY_VOTES,
                "recovery_count": GATE.MAIN_RECOVERY_COUNT,
                "raw_gap_s": GATE.RAW_GAP_S,
                "range_resolution_floor_m": GATE.RANGE_RESOLUTION_M}
    for key, value in expected.items():
        if constants[key] != value:
            raise RuntimeError(f"frozen {key}={constants[key]} != production {value}")
    return frozen, parameters, constants


def callback_measurements(path):
    header, rows = read_csv(path)
    required = {"arrival_index", "header_stamp_ns", "requester_id", "responder_id",
                "range_status", "precision_range_m", "precision_range_error_estimate_m",
                "noise", "vpeak", "snr_db", "embedded_timestamp_unwrapped_ms",
                "host_timestamp_s", "stored_in_history", "storage_reason"}
    if not required.issubset(header):
        raise ValueError(f"callback fields missing: {sorted(required-set(header))}")
    out = []
    for row in rows:
        out.append({"source_csv_row": int(row["arrival_index"]),
                    "timestamp_ns": int(row["header_stamp_ns"]),
                    "range_m": float(row["precision_range_m"]),
                    "responder_id": int(row["responder_id"]),
                    "requester_id": int(row["requester_id"]),
                    "range_status": int(row["range_status"]),
                    "snr_db": float(row["snr_db"]), "vpeak": float(row["vpeak"]),
                    "noise": float(row["noise"]),
                    "precision_range_error_m": float(row["precision_range_error_estimate_m"]),
                    "embedded_timestamp_ms": int(row["embedded_timestamp_unwrapped_ms"]),
                    "host_timestamp_s": float(row["host_timestamp_s"]),
                    "stored_in_history": int(row["stored_in_history"]),
                    "storage_reason": row["storage_reason"]})
    return header, out


def callback_trajectory(path):
    header, rows = read_csv(path)
    required = {"arrival_index", "header_stamp_ns", "position_x", "position_y", "position_z",
                "orientation_w", "orientation_x", "orientation_y", "orientation_z"}
    if not required.issubset(header):
        raise ValueError(f"odometry fields missing: {sorted(required-set(header))}")
    stamps = np.asarray([int(x["header_stamp_ns"]) for x in rows], dtype=np.int64)
    positions = np.asarray([[float(x[f"position_{axis}"]) for axis in "xyz"] for x in rows])
    quats = np.asarray([[float(x[f"orientation_{axis}"]) for axis in "wxyz"] for x in rows])
    if np.any(np.diff(stamps) <= 0):
        raise ValueError(f"VINS callback timestamps are not strictly increasing: {path}")
    return header, BASE.Trajectory(stamps, positions, quats), rows


def decision_signature(rows):
    keys = ("source_csv_row", "timestamp_ns", "responder_id", "scheme", "accepted",
            "previous_state", "temporal_state", "reject_reasons", "provisional_count",
            "recovery_confirmed", "recovery_failed")
    h = hashlib.sha256()
    for row in rows:
        h.update(("|".join(str(row.get(k, "")) for k in keys) + "\n").encode())
    return h.hexdigest()


def reproduce_text3(frozen_dir, parameters, schemes):
    summary = yaml.safe_load((frozen_dir / "validation_summary.yaml").read_text())
    uwb_path = Path(next(x["path"] for x in summary["inputs"] if x["name"] == "uwb"))
    _, raw = read_csv(uwb_path)
    measurements = [GATE.aligned_measurement(row, i + 2) for i, row in enumerate(raw)]
    _, saved = read_csv(frozen_dir / "range_gate_decisions_per_measurement.csv")
    saved_by = defaultdict(list)
    for row in saved:
        saved_by[row["scheme"]].append(row)
    records = []
    for scheme in schemes:
        recovery = 3 if scheme.endswith("recovery3") else 2
        actual, _ = GATE.run_scheme(measurements, parameters, scheme, recovery_count=recovery)
        expected = saved_by[scheme]
        mismatch = 0
        compare_keys = ("source_csv_row", "timestamp_ns", "responder_id", "accepted",
                        "previous_state", "temporal_state", "reject_reasons",
                        "provisional_count", "recovery_confirmed", "recovery_failed")
        if len(actual) == len(expected):
            for a, e in zip(actual, expected):
                if any(str(a.get(k, "")) != str(e.get(k, "")) for k in compare_keys):
                    mismatch += 1
        else:
            mismatch = abs(len(actual) - len(expected)) + min(len(actual), len(expected))
        records.append({"scheme": scheme, "saved_rows": len(expected), "replayed_rows": len(actual),
                        "saved_accepted": sum(int(x["accepted"]) for x in expected),
                        "replayed_accepted": sum(int(x["accepted"]) for x in actual),
                        "decision_mismatch_count": mismatch,
                        "reproduced_exactly": int(mismatch == 0 and len(actual) == len(expected))})
    if not all(x["reproduced_exactly"] for x in records):
        raise RuntimeError(f"text3 frozen decisions not reproduced: {records}")
    return records


def run_gate(measurements, parameters, schemes, run_name):
    rows, transitions = [], []
    for scheme in schemes:
        recovery = 3 if scheme.endswith("recovery3") else 2
        decisions, state_rows = GATE.run_scheme(measurements, parameters, scheme, recovery_count=recovery)
        rows.extend({"run": run_name, **x} for x in decisions)
        transitions.extend({"run": run_name, **x} for x in state_rows)
    return rows, transitions


def downstream_decision(row):
    """Adapt production gate field names to the verified downstream interface."""
    return {**row, "stamp_ns": int(row["timestamp_ns"]),
            "measured_range_m": float(row["range_m"]),
            "range_error_m": float(row["precision_range_error_m"])}


def load_truth(stops_path, controls_path, anchors_path, tag_height):
    stop_header, stop_rows = read_csv(stops_path)
    required = {"segment_id", "start_timestamp", "end_timestamp"}
    if not required.issubset(stop_header):
        raise ValueError(f"stop fields missing: {sorted(required-set(stop_header))}")
    stops = {int(x["segment_id"]): x for x in stop_rows}
    controls = yaml.safe_load(Path(controls_path).read_text())
    if controls.get("point_definition") != "uwb_tag_antenna_ground_projection":
        raise ValueError("control point definition is not tag antenna ground projection")
    segment_xy, segment_group = {}, {}
    for group in controls["control_groups"]:
        for segment in group["segment_ids"]:
            segment_xy[int(segment)] = np.asarray(group["map_xy_m"], dtype=float)
            segment_group[int(segment)] = group["group_id"]
    anchor_yaml = yaml.safe_load(Path(anchors_path).read_text())
    anchors = {int(k): np.asarray(v, dtype=float) for k, v in anchor_yaml["anchors"].items()}
    if tuple(sorted(anchors)) != GATE.ANCHORS:
        raise ValueError("anchor IDs do not match frozen gate")
    def segment_at(stamp):
        found = [s for s, row in stops.items()
                 if int(row["start_timestamp"]) <= stamp <= int(row["end_timestamp"])]
        if len(found) > 1:
            raise ValueError(f"overlapping stops at {stamp}: {found}")
        return found[0] if found else None
    return stop_header, stops, controls, anchor_yaml, anchors, segment_xy, segment_group, segment_at


def label_gate_truth(decisions, anchors, segment_xy, segment_group, segment_at, tag_height):
    out = []
    for row in decisions:
        segment = segment_at(int(row["timestamp_ns"]))
        if segment is None or segment not in segment_xy or row["responder_id"] not in anchors:
            continue
        anchor = anchors[row["responder_id"]]
        xy = segment_xy[segment]
        expected = math.sqrt(float(np.sum((xy - anchor[:2]) ** 2)) + (tag_height-anchor[2]) ** 2)
        error = float(row["range_m"]) - expected
        out.append({**row, "segment_id": segment, "control_group_id": segment_group[segment],
                    "physical_location": f"{xy[0]:.6f},{xy[1]:.6f}",
                    "expected_range_m": expected, "signed_error_m": error,
                    "absolute_error_m": abs(error), "truth_class": GATE.classify_error(error)})
    return out


def gate_statistics(labelled, schemes):
    overall, per_anchor, per_stop = [], [], []
    def one(rows):
        normal = [x for x in rows if x["absolute_error_m"] <= 2]
        result = {"total": len(rows), "normal_count": len(normal),
                  "normal_accepted": sum(x["accepted"] for x in normal),
                  "normal_retention": sum(x["accepted"] for x in normal)/len(normal) if normal else math.nan,
                  "normal_false_rejected": sum(not x["accepted"] for x in normal)}
        for threshold in (2, 5, 10, 20):
            bad = [x for x in rows if x["absolute_error_m"] > threshold]
            result[f"error_gt{threshold}_count"] = len(bad)
            result[f"error_gt{threshold}_rejected"] = sum(not x["accepted"] for x in bad)
            result[f"error_gt{threshold}_recall"] = (sum(not x["accepted"] for x in bad)/len(bad)
                                                       if bad else math.nan)
            result[f"error_gt{threshold}_maximum_rejected"] = int(bool(bad) and
                not max(bad, key=lambda x: x["absolute_error_m"])["accepted"])
        return result
    for run in sorted(set(x["run"] for x in labelled)):
        for scheme in schemes:
            rows = [x for x in labelled if x["run"] == run and x["scheme"] == scheme]
            overall.append({"run": run, "scheme": scheme, **one(rows)})
            for anchor in GATE.ANCHORS:
                per_anchor.append({"run": run, "scheme": scheme, "responder_id": anchor,
                                   **one([x for x in rows if x["responder_id"] == anchor])})
            for segment in sorted(set(x["segment_id"] for x in rows)):
                per_stop.append({"run": run, "scheme": scheme, "segment_id": segment,
                                 **one([x for x in rows if x["segment_id"] == segment])})
    return overall, per_anchor, per_stop


def outlier_events(labelled_status, all_decisions, schemes, gap_s=.5):
    events = []
    for run in sorted(set(x["run"] for x in labelled_status)):
        base = [x for x in labelled_status if x["run"] == run]
        by_decision = {(x["run"], x["scheme"], x["source_csv_row"]): x for x in all_decisions}
        for threshold in (5.0, 10.0, 20.0):
            groups = defaultdict(list)
            for row in base:
                if row["absolute_error_m"] > threshold:
                    groups[(row["segment_id"], row["responder_id"])].append(row)
            for (segment, anchor), rows in groups.items():
                rows.sort(key=lambda x: x["timestamp_ns"])
                chunks = [[rows[0]]]
                for row in rows[1:]:
                    if (row["timestamp_ns"] - chunks[-1][-1]["timestamp_ns"]) * 1e-9 <= gap_s:
                        chunks[-1].append(row)
                    else:
                        chunks.append([row])
                for index, chunk in enumerate(chunks, 1):
                    event_id = f"{run}_T{threshold:g}_S{segment}_A{anchor}_E{index:03d}"
                    for scheme in schemes:
                        ds = [by_decision[(run, scheme, x["source_csv_row"])] for x in chunk]
                        events.append({"event_id": event_id, "run": run, "scheme": scheme,
                            "threshold_m": threshold, "segment_id": segment, "responder_id": anchor,
                            "start_timestamp_ns": chunk[0]["timestamp_ns"],
                            "end_timestamp_ns": chunk[-1]["timestamp_ns"],
                            "duration_s": (chunk[-1]["timestamp_ns"]-chunk[0]["timestamp_ns"])*1e-9,
                            "measurement_count": len(chunk), "rejected_count": sum(not x["accepted"] for x in ds),
                            "detected": int(any(not x["accepted"] for x in ds)),
                            "fully_detected": int(all(not x["accepted"] for x in ds)),
                            "maximum_absolute_error_m": max(x["absolute_error_m"] for x in chunk)})
    stats = []
    for key in sorted(set((x["run"], x["scheme"], x["threshold_m"]) for x in events)):
        q = [x for x in events if (x["run"], x["scheme"], x["threshold_m"]) == key]
        stats.append({"run": key[0], "scheme": key[1], "threshold_m": key[2],
                      "event_count": len(q), "detected_count": sum(x["detected"] for x in q),
                      "detection_rate": sum(x["detected"] for x in q)/len(q) if q else math.nan,
                      "fully_detected_count": sum(x["fully_detected"] for x in q)})
    return events, stats


def association_statistics(run, schemes, associations, status_associations, trajectory):
    status_count = {x["target_timestamp_ns"]: x["anchor_count"] for x in status_associations}
    per_update, coverage = [], []
    for scheme in schemes:
        rows = associations[scheme]
        for row in rows:
            per_update.append({"run": run, "scheme": scheme,
                **{k: v for k, v in row.items() if k != "selected"},
                "status_only_anchor_count": status_count[row["target_timestamp_ns"]],
                "gating_reduced_anchor_count": status_count[row["target_timestamp_ns"]]-row["anchor_count"]})
        dist = Counter(x["anchor_count"] for x in rows)
        localizable = [x for x in rows if x["anchor_count"] >= 3]
        stamps = np.asarray([x["target_timestamp_ns"] for x in localizable], dtype=np.int64)
        gaps = np.diff(stamps) * 1e-9
        ages = [float(v) for x in rows for v in str(x["source_ages_s"]).split(";") if v]
        spreads = [x["source_time_spread_s"] for x in rows]
        coverage.append({"run": run, "scheme": scheme, "total_vins_updates": len(trajectory.stamps),
                         **{f"anchor_count_{i}": dist[i] for i in range(7)},
                         "localizable_updates": len(localizable),
                         "localizable_fraction": len(localizable)/len(rows) if rows else math.nan,
                         "exactly_three_updates": dist[3], "four_or_more_updates": sum(dist[i] for i in (4,5,6)),
                         "max_no_localization_gap_s": max(gaps, default=math.nan),
                         "source_age_p50_s": finite_stats(ages)["p50"],
                         "source_age_p95_s": finite_stats(ages)["p95"],
                         "source_age_max_s": finite_stats(ages)["maximum"],
                         "source_spread_p50_s": finite_stats(spreads)["p50"],
                         "source_spread_p95_s": finite_stats(spreads)["p95"],
                         "source_spread_max_s": finite_stats(spreads)["maximum"]})
    return per_update, coverage


def localize_run(run, schemes, associations, anchors, tag_height):
    rows, subsets, failures, cache = [], [], [], {}
    for scheme in schemes:
        local, sub, fail = DOWN.localize(scheme, associations[scheme], anchors, tag_height, cache)
        rows.extend({"run": run, **x} for x in local)
        subsets.extend({"run": run, **x} for x in sub)
        failures.extend({"run": run, **x} for x in fail)
    DOWN.add_jump(rows)
    return rows, subsets, failures


def localization_stats(run, schemes, localizations, associations):
    coverage, jumps = [], []
    for scheme in schemes:
        assoc = associations[scheme]
        for mode in ("all_available_huber", "validated_subset_median"):
            attempted = [x for x in localizations if x["run"] == run and
                         x["scheme"] == scheme and x["mode"] == mode and
                         x["anchor_count"] >= (3 if mode == "all_available_huber" else 4)]
            accepted = [x for x in attempted if x.get("position_accepted")]
            stamps = np.asarray([x["target_timestamp_ns"] for x in accepted], dtype=np.int64)
            gaps = np.diff(stamps) * 1e-9
            source_combos = set(x.get("source_combination", "") for x in accepted)
            coverage.append({"run": run, "scheme": scheme, "mode": mode,
                             "attempt_count": len(attempted), "success_count": len(accepted),
                             "different_source_combination_count": len(source_combos),
                             "three_anchor_success_count": sum(x["anchor_count"] == 3 for x in accepted),
                             "four_or_more_success_count": sum(x["anchor_count"] >= 4 for x in accepted),
                             "maximum_position_gap_s": max(gaps, default=math.nan),
                             "reacquisition_count": sum(x.get("reacquisition_confirmed", 0) for x in accepted)})
            jump_all = [x["position_jump_m"] for x in accepted]
            jump_cont = [x["position_jump_m"] for x in accepted
                         if math.isfinite(float(x.get("position_dt_s", math.nan))) and x["position_dt_s"] <= 1.0]
            for scope, values in (("all_consecutive_successes", jump_all),
                                  ("continuous_dt_le_1s", jump_cont)):
                s = finite_stats(values)
                jumps.append({"run": run, "scheme": scheme, "mode": mode, "scope": scope,
                              **s, "jump_gt5": sum(float(x)>5 for x in values if math.isfinite(float(x))),
                              "jump_gt10": sum(float(x)>10 for x in values if math.isfinite(float(x))),
                              "jump_gt20": sum(float(x)>20 for x in values if math.isfinite(float(x)))})
    return coverage, jumps


def localize_truth(localizations, stops, segment_xy, segment_group):
    rows = []
    for row in localizations:
        if not row.get("position_accepted"):
            continue
        stamp = int(row["target_timestamp_ns"])
        segment = next((s for s, stop in stops.items()
                        if s in segment_xy and int(stop["start_timestamp"]) <= stamp <= int(stop["end_timestamp"])), None)
        if segment is None:
            continue
        xy = segment_xy[segment]
        error = float(np.linalg.norm(np.asarray([row["position_x"], row["position_y"]]) - xy))
        rows.append({"run": row["run"], "scheme": row["scheme"], "mode": row["mode"],
                     "segment_id": segment, "control_group_id": segment_group[segment],
                     "physical_location": f"{xy[0]:.6f},{xy[1]:.6f}",
                     "target_timestamp_ns": stamp, "anchor_count": row["anchor_count"],
                     "responder_ids": row.get("responder_ids", ""),
                     "source_rows": row.get("source_rows", ""), "position_error_m": error})
    return rows


def grouped_position_stats(stop_eval):
    per_stop, per_location = [], []
    keys = sorted(set((x["run"], x["scheme"], x["mode"], x["segment_id"]) for x in stop_eval))
    for key in keys:
        q = [x for x in stop_eval if (x["run"],x["scheme"],x["mode"],x["segment_id"]) == key]
        per_stop.append({"run": key[0], "scheme": key[1], "mode": key[2], "segment_id": key[3],
                         **finite_stats(x["position_error_m"] for x in q)})
    keys = sorted(set((x["run"], x["scheme"], x["mode"], x["physical_location"]) for x in stop_eval))
    for key in keys:
        q = [x for x in stop_eval if (x["run"],x["scheme"],x["mode"],x["physical_location"]) == key]
        per_location.append({"run": key[0], "scheme": key[1], "mode": key[2], "physical_location": key[3],
                             "segment_ids": semicolon(sorted(set(x["segment_id"] for x in q))),
                             **finite_stats(x["position_error_m"] for x in q)})
    return per_stop, per_location


def plot_outputs(out, gate_overall, loc_coverage, jump_stats, per_stop, localizations):
    major = set(MAIN_SCHEMES)
    fig, ax = plt.subplots(figsize=(9, 5))
    q = [x for x in gate_overall if x["scheme"] in major]
    labels = [f'{x["run"]}\n{x["scheme"]}' for x in q]
    ax.bar(np.arange(len(q))-.18, [x["normal_retention"] for x in q], .36, label="normal retention")
    ax.bar(np.arange(len(q))+.18, [x["error_gt5_recall"] for x in q], .36, label=">5 m recall")
    ax.set_xticks(range(len(q)), labels, rotation=30, ha="right"); ax.set_ylim(0,1.05); ax.legend(); ax.grid(axis="y")
    fig.tight_layout(); fig.savefig(out/"range_gate_retention_recall.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5)); q=[x for x in loc_coverage if x["scheme"] in major]
    ax.bar(range(len(q)), [x["success_count"] for x in q]); ax.set_xticks(range(len(q)),[f'{x["run"]}\n{x["scheme"]}\n{x["mode"]}' for x in q],rotation=70,ha="right"); ax.set_ylabel("successful positions"); fig.tight_layout(); fig.savefig(out/"positioning_coverage.png",dpi=150);plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5));q=[x for x in jump_stats if x["scheme"] in major and x["scope"]=="continuous_dt_le_1s"]
    ax.bar(range(len(q)),[x["p95"] for x in q]);ax.set_xticks(range(len(q)),[f'{x["run"]}\n{x["scheme"]}\n{x["mode"]}' for x in q],rotation=70,ha="right");ax.set_ylabel("continuous jump P95 m");fig.tight_layout();fig.savefig(out/"positioning_jump_distribution.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5));q=[x for x in per_stop if x["scheme"] in major]
    for key in sorted(set((x["run"],x["scheme"],x["mode"]) for x in q)):
        z=[x for x in q if (x["run"],x["scheme"],x["mode"])==key];ax.plot([x["segment_id"] for x in z],[x["rmse"] for x in z],marker="o",label="/".join(key))
    ax.set_xlabel("segment");ax.set_ylabel("UWB position RMSE m");ax.legend(fontsize=6,ncol=2);ax.grid();fig.tight_layout();fig.savefig(out/"positioning_stop_error.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,7))
    for run,marker in ((RUN_NAMES[0],"."),(RUN_NAMES[1],"x")):
        q=[x for x in localizations if x["run"]==run and x["scheme"]=="causal_combined" and x["mode"]=="all_available_huber" and x.get("position_accepted")]
        ax.scatter([x["position_x"] for x in q],[x["position_y"] for x in q],s=4,marker=marker,label=run,alpha=.35)
    ax.set_aspect("equal",adjustable="box");ax.legend();ax.set_xlabel("map x m");ax.set_ylabel("map y m");fig.tight_layout();fig.savefig(out/"run1_run2_position_comparison.png",dpi=150);plt.close(fig)


def main(argv=None):
    args = parser().parse_args(argv)
    prepare_output(args.output_dir, args.overwrite)
    required_dirs = (args.frozen_results, args.downstream_results, args.clean_repeat_root)
    required_files = (args.bag, args.stops, args.controls, args.anchors)
    if any(not x.is_dir() for x in required_dirs) or any(not x.is_file() for x in required_files):
        raise FileNotFoundError("one or more explicitly supplied inputs do not exist")
    frozen_summary_path = args.frozen_results/"validation_summary.yaml"
    frozen_params_path = args.frozen_results/"frozen_gate_signature.yaml"
    frozen_decisions_path = args.frozen_results/"range_gate_decisions_per_measurement.csv"
    old_downstream_summary = args.downstream_results/"validation_summary.yaml"
    clean_manifest_path = args.clean_repeat_root/"summary"/"clean_repeat_input_manifest.csv"
    for path in (frozen_summary_path, frozen_params_path, frozen_decisions_path,
                 old_downstream_summary, clean_manifest_path):
        if not path.is_file(): raise FileNotFoundError(path)
    frozen_summary = yaml.safe_load(frozen_summary_path.read_text())
    schemes = tuple(frozen_summary["schemes"])
    if not set(MAIN_SCHEMES).issubset(schemes): raise ValueError("required frozen schemes absent")
    frozen, parameters, constants = load_frozen_parameters(frozen_params_path)
    reproduction = reproduce_text3(args.frozen_results, parameters, schemes)

    run_paths = {}
    manifest_paths = {"bag": args.bag, "stops": args.stops, "controls": args.controls,
                      "anchors": args.anchors, "frozen_summary": frozen_summary_path,
                      "frozen_parameters": frozen_params_path, "frozen_decisions": frozen_decisions_path,
                      "text3_downstream_summary": old_downstream_summary,
                      "clean_repeat_manifest": clean_manifest_path,
                      "gate_tool": Path(GATE.__file__), "downstream_tool": Path(DOWN.__file__)}
    for run in RUN_NAMES:
        root = args.clean_repeat_root/run/"online_output"
        run_paths[run] = {"vins": root/"online_input_vins_odometry.csv",
                          "uwb": root/"online_input_uwb_callbacks.csv",
                          "summary": root/"online_dynamic_map_summary.yaml"}
        for kind, path in run_paths[run].items():
            if not path.is_file(): raise FileNotFoundError(path)
            manifest_paths[f"{run}_{kind}"] = path
    before = {name: sha256(path) for name, path in manifest_paths.items()}
    bag = bag_metadata(args.bag)
    if before["bag"] != "73c2df618fefb4c71e29bc00603cc5d407fb821e192389c09511ad59b9fdd840":
        raise RuntimeError("Bag SHA-256 mismatch")

    all_gate, all_transitions, associations_by_run, all_assoc = [], [], {}, []
    all_localizations, all_subsets, all_failures = [], [], []
    trajectory_audits, uwb_audits, headers = [], [], {}
    trajectories = {}
    for run in RUN_NAMES:
        vh, trajectory, vrows = callback_trajectory(run_paths[run]["vins"])
        uh, measurements = callback_measurements(run_paths[run]["uwb"])
        headers[run] = {"vins": vh, "uwb": uh}; trajectories[run] = trajectory
        vstamps = np.asarray([int(x["header_stamp_ns"]) for x in vrows], dtype=np.int64)
        trajectory_audits.append({"run": run, "count": len(vrows), "first_timestamp_ns": int(vstamps[0]),
            "last_timestamp_ns": int(vstamps[-1]), "duplicate_timestamp_count": int(np.sum(np.diff(vstamps)==0)),
            "reverse_timestamp_count": int(np.sum(np.diff(vstamps)<0))})
        ustamps = np.asarray([x["timestamp_ns"] for x in measurements], dtype=np.int64)
        uwb_audits.append({"run": run, "count": len(measurements), "first_timestamp_ns": int(ustamps[0]),
            "last_timestamp_ns": int(ustamps[-1]), "duplicate_adjacent_timestamp_count": int(np.sum(np.diff(ustamps)==0)),
            "reverse_adjacent_timestamp_count": int(np.sum(np.diff(ustamps)<0)),
            **{f"responder_{a}_count": sum(x["responder_id"]==a for x in measurements) for a in GATE.ANCHORS}})
        decisions, transitions = run_gate(measurements, parameters, schemes, run)
        all_gate += decisions; all_transitions += transitions
        grouped = {s: [downstream_decision(x) for x in decisions if x["scheme"] == s]
                   for s in schemes}
        assoc = {s: DOWN.associate_scheme(trajectory, grouped[s], args.max_age_s) for s in schemes}
        associations_by_run[run] = assoc
        for scheme in schemes:
            all_assoc.extend({"run": run, "scheme": scheme, **{k:v for k,v in x.items() if k != "selected"}}
                             for x in assoc[scheme])
        loc, subsets, failures = localize_run(run, schemes, assoc, yaml.safe_load(args.anchors.read_text())["anchors"] and BASE.load_anchors(args.anchors)[1], args.tag_height_m)
        all_localizations += loc; all_subsets += subsets; all_failures += failures

    # Everything above is causal and truth-free. Freeze it before loading stop/map truth.
    frozen_runtime_signature = decision_signature(all_gate) + ":" + hashlib.sha256(str([
        (x["run"],x["scheme"],x["mode"],x["target_timestamp_ns"],x.get("position_accepted"),x.get("position_x"),x.get("position_y"))
        for x in all_localizations]).encode()).hexdigest()
    stop_header, stops, controls, anchor_yaml, anchors, segment_xy, segment_group, segment_at = load_truth(
        args.stops, args.controls, args.anchors, args.tag_height_m)
    status_labelled = label_gate_truth([x for x in all_gate if x["scheme"]=="status_only"], anchors, segment_xy, segment_group, segment_at, args.tag_height_m)
    # Copy truth labels to every scheme by immutable source identity.
    truth_by = {(x["run"],x["source_csv_row"]): x for x in status_labelled}
    labelled = []
    for row in all_gate:
        truth = truth_by.get((row["run"],row["source_csv_row"]))
        if truth:
            labelled.append({**row, **{k:truth[k] for k in ("segment_id","control_group_id","physical_location","expected_range_m","signed_error_m","absolute_error_m","truth_class")}})
    gate_overall, gate_anchor, gate_stop = gate_statistics(labelled, schemes)
    events, event_stats = outlier_events(status_labelled, all_gate, schemes)
    assoc_rows, assoc_coverage, loc_coverage, jump_stats = [], [], [], []
    for run in RUN_NAMES:
        status_assoc = associations_by_run[run]["status_only"]
        rows, stats = association_statistics(run, schemes, associations_by_run[run], status_assoc, trajectories[run])
        assoc_rows += rows; assoc_coverage += stats
        cov, jumps = localization_stats(run, schemes, all_localizations, associations_by_run[run])
        loc_coverage += cov; jump_stats += jumps
    stop_eval = localize_truth(all_localizations, stops, segment_xy, segment_group)
    per_stop, per_location = grouped_position_stats(stop_eval)
    if frozen_runtime_signature != decision_signature(all_gate) + ":" + hashlib.sha256(str([
        (x["run"],x["scheme"],x["mode"],x["target_timestamp_ns"],x.get("position_accepted"),x.get("position_x"),x.get("position_y"))
        for x in all_localizations]).encode()).hexdigest():
        raise AssertionError("map truth affected frozen decisions or localization")

    maximum_trace = []
    loc_by = {(x["run"],x["scheme"],x["mode"],x["target_timestamp_ns"]):x for x in all_localizations}
    for record in sorted(stop_eval, key=lambda x:x["position_error_m"], reverse=True)[:200]:
        loc = loc_by[(record["run"],record["scheme"],record["mode"],record["target_timestamp_ns"])]
        maximum_trace.append({**record, "responder_ids":loc.get("responder_ids",""),
                              "source_timestamps_ns":loc.get("source_timestamps_ns",""),
                              "source_rows":loc.get("source_rows",""),
                              "range_residual_max_m":loc.get("range_residual_max_m",math.nan),
                              "failure_reason":loc.get("failure_reason","")})
    run_compare=[]
    for scheme in schemes:
        for mode in ("all_available_huber","validated_subset_median"):
            a=next(x for x in loc_coverage if x["run"]==RUN_NAMES[0] and x["scheme"]==scheme and x["mode"]==mode)
            b=next(x for x in loc_coverage if x["run"]==RUN_NAMES[1] and x["scheme"]==scheme and x["mode"]==mode)
            run_compare.append({"scheme":scheme,"mode":mode,"run1_success":a["success_count"],"run2_success":b["success_count"],"difference_run2_minus_run1":b["success_count"]-a["success_count"]})
    old_down = yaml.safe_load(old_downstream_summary.read_text())
    text3_metrics = frozen_summary["measurement_metrics"]
    cross=[]
    for scheme in schemes:
        old_eval=next(x for x in text3_metrics if x["scheme"]==scheme and x["role"]=="evaluation")
        for run in RUN_NAMES:
            new=next(x for x in gate_overall if x["scheme"]==scheme and x["run"]==run)
            cross.append({"scheme":scheme,"run":run,"text3_evaluation_normal_retention":old_eval["normal_retention"],
                          "text3_evaluation_severe_recall":old_eval["severe_recall"],
                          "text3_evaluation_extreme_recall":old_eval["extreme_recall"],
                          "cross_bag_normal_retention":new["normal_retention"],
                          "cross_bag_gt5_recall":new["error_gt5_recall"],
                          "cross_bag_gt10_recall":new["error_gt10_recall"],
                          "cross_bag_gt20_recall":new["error_gt20_recall"]})

    out=args.output_dir
    manifests=[input_record(name,path) for name,path in manifest_paths.items()]
    parameter_manifest=[{"record_type":"global",**constants}]+[{"record_type":"anchor",**{k:v for k,v in p.items() if k!="quality_enabled"}} for p in parameters]
    write_csv(out/"input_manifest.csv",manifests)
    write_csv(out/"frozen_parameter_manifest.csv",parameter_manifest)
    write_csv(out/"frozen_decision_reproduction.csv",reproduction)
    write_csv(out/"range_gate_per_measurement.csv",all_gate)
    write_csv(out/"range_gate_overall_statistics.csv",gate_overall)
    write_csv(out/"range_gate_per_anchor_statistics.csv",gate_anchor)
    write_csv(out/"range_gate_per_stop_statistics.csv",gate_stop)
    write_csv(out/"severe_outlier_events.csv",events)
    write_csv(out/"severe_outlier_event_statistics.csv",event_stats)
    for run in RUN_NAMES:
        write_csv(out/("association_anchor_count_run1.csv" if run==RUN_NAMES[0] else "association_anchor_count_run2.csv"),[x for x in assoc_rows if x["run"]==run])
        write_csv(out/("positioning_per_update_run1.csv" if run==RUN_NAMES[0] else "positioning_per_update_run2.csv"),[x for x in all_localizations if x["run"]==run])
    write_csv(out/"positioning_coverage_statistics.csv",assoc_coverage+loc_coverage)
    write_csv(out/"positioning_jump_statistics.csv",jump_stats)
    write_csv(out/"positioning_per_stop_statistics.csv",per_stop)
    write_csv(out/"positioning_per_physical_location_statistics.csv",per_location)
    write_csv(out/"run1_run2_comparison.csv",run_compare)
    write_csv(out/"maximum_error_trace.csv",maximum_trace)
    write_csv(out/"cross_bag_comparison_with_text3.csv",cross)
    plot_outputs(out,gate_overall,loc_coverage,jump_stats,per_stop,all_localizations)
    after={name:sha256(path) for name,path in manifest_paths.items()}
    if before != after: raise RuntimeError("an input file changed during analysis")
    summary={"scope":"frozen text3 UWB gate cross-Bag offline diagnostic; not deployment approval",
             "git_commit_expected_by_run":None,"inputs":manifests,"input_headers":headers,
             "bag_metadata":bag,"trajectory_audit":trajectory_audits,"uwb_audit":uwb_audits,
             "stop_header":stop_header,"stop_count":len(stops),"stop_segment_range":[min(stops),max(stops)],
             "control_points":controls,"anchors":anchor_yaml,"tag_height_m":args.tag_height_m,
             "frozen_parameters":frozen,"frozen_schemes":list(schemes),
             "text3_reproduction":reproduction,"causality":{"future_sources_used":0,"max_age_s":args.max_age_s,
             "history_per_anchor":4,"same_source_reuse_allowed":True,"run1_run2_states_separate":True,
             "truth_loaded_after_decisions_and_positions_frozen":True},
             "gate_overall_statistics":gate_overall,"association_coverage":assoc_coverage,
             "localization_coverage":loc_coverage,"jump_statistics":jump_stats,
             "event_statistics":event_stats,"text3_cross_bag_comparison":cross,
             "jump_scope_note":"continuous_dt_le_1s uses the existing 1.0 s safe-reacquisition gap; all-consecutive statistics are also retained",
             "confirmed":["text3 frozen parameters were not refit", "run1 and run2 states were independent",
                          "gate and localization were frozen before S3-S31 truth evaluation"],
             "unconfirmed":["generalization beyond these two bags", "continuous trajectory accuracy improvement",
                            "real-time deployment readiness", "EKF/ESKF integration readiness"]}
    (out/"validation_summary.yaml").write_text(yaml.safe_dump(BASE.yaml_plain(summary),sort_keys=False,allow_unicode=True))
    print("output_dir",out)
    print("text3_reproduction",reproduction)
    print("gate_overall",[x for x in gate_overall if x["scheme"] in MAIN_SCHEMES])
    print("association_coverage",[x for x in assoc_coverage if x["scheme"] in MAIN_SCHEMES])
    print("localization_coverage",[x for x in loc_coverage if x["scheme"] in MAIN_SCHEMES])


if __name__ == "__main__":
    main()
