#!/usr/bin/env python3
"""Describe the full long-tailed distributions in offline UWB geometry output."""

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
import yaml


RESPONDER_IDS = (101, 103, 104, 105, 106, 107)
DESCRIPTIVE_FIELDS = (
    "measured_range_m", "predicted_range_m", "horizontal_range_m",
    "residual_m", "abs_residual_m", "horizontal_only_difference_m",
    "height_squared_observation_m2", "range_error_estimate_m", "noise",
    "vpeak", "snr_db", "measured_range_first_difference_m",
    "residual_first_difference_m", "header_time_first_difference_s",
)
CORRELATION_PAIRS = (
    ("residual_m", "range_error_estimate_m"),
    ("abs_residual_m", "range_error_estimate_m"),
    ("residual_m", "snr_db"),
    ("abs_residual_m", "snr_db"),
    ("residual_m", "noise"),
    ("abs_residual_m", "noise"),
    ("residual_m", "vpeak"),
    ("abs_residual_m", "vpeak"),
    ("abs_residual_m", "measured_range_m"),
    ("abs_residual_m", "horizontal_range_m"),
    ("abs_residual_m", "header_time_first_difference_s"),
    ("abs_residual_m", "measured_range_first_difference_m"),
)
QUANTILE_MEDIAN_FIELDS = (
    "measured_range_m", "predicted_range_m", "horizontal_range_m",
    "height_squared_observation_m2", "range_error_estimate_m", "snr_db",
    "noise", "vpeak", "measured_range_first_difference_m",
    "header_time_first_difference_s",
)
DERIVED_FIELDS = (
    "elapsed_time_s", "horizontal_only_difference_m",
    "measured_range_first_difference_m", "residual_first_difference_m",
    "header_time_first_difference_s",
)
REQUIRED_INPUT_FIELDS = (
    "header_stamp_s", "responder_id", "measured_range_m", "predicted_range_m",
    "horizontal_range_m", "residual_m", "abs_residual_m",
    "height_squared_observation_m2", "range_error_estimate_m", "noise",
    "vpeak", "snr_db",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Describe long-tailed UWB geometry residuals without filtering, "
            "classification, interpolation, or modification of source data."
        )
    )
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--per-anchor", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def require_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"{label} does not exist or is not a file: {resolved}")
    return resolved


def finite_series(frame: pd.DataFrame, field: str) -> pd.Series:
    values = frame[field]
    return values[np.isfinite(values.to_numpy(dtype=float))]


def python_scalar(value: object) -> object:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, np.ndarray):
        return [python_scalar(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {python_scalar(key): python_scalar(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [python_scalar(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def load_inputs(measurements_path: Path, summary_path: Path,
                per_anchor_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    raw = pd.read_csv(measurements_path, dtype=str, keep_default_na=False)
    actual_fields = list(raw.columns)
    missing = [field for field in REQUIRED_INPUT_FIELDS if field not in actual_fields]
    if missing:
        raise ValueError(f"measurement CSV is missing exact required fields: {missing}")
    if raw.columns.duplicated().any():
        raise ValueError("measurement CSV contains duplicate field names")

    numeric = raw.apply(pd.to_numeric, errors="coerce")
    numeric["_input_row_index"] = np.arange(len(numeric), dtype=np.int64)
    responder_values = numeric["responder_id"].to_numpy(dtype=float)
    valid_responder_numbers = np.isfinite(responder_values) & (responder_values == np.floor(responder_values))
    if not np.all(valid_responder_numbers):
        raise ValueError("responder_id contains non-finite or non-integer values")
    observed_ids = tuple(sorted(set(responder_values.astype(int).tolist())))
    if any(responder_id not in RESPONDER_IDS for responder_id in observed_ids):
        raise ValueError(
            f"responder_id values must strictly belong to {RESPONDER_IDS}; got {observed_ids}"
        )
    numeric["responder_id"] = responder_values.astype(int)

    with summary_path.open("r") as stream:
        source_summary = yaml.safe_load(stream)
    if not isinstance(source_summary, dict):
        raise ValueError("first-stage summary YAML root must be a mapping")
    per_anchor = pd.read_csv(per_anchor_path)
    required_per_anchor = {"responder_id", "associated"}
    if not required_per_anchor.issubset(per_anchor.columns):
        raise ValueError(
            f"per-anchor CSV is missing exact fields: {sorted(required_per_anchor - set(per_anchor.columns))}"
        )
    if int(source_summary.get("associated_count", -1)) != len(numeric):
        raise ValueError("first-stage summary associated_count does not match measurement row count")
    associated_by_anchor = {
        int(row.responder_id): int(row.associated) for row in per_anchor.itertuples()
    }
    actual_counts = numeric.groupby("responder_id").size().to_dict()
    if associated_by_anchor != actual_counts:
        raise ValueError(
            f"per-anchor associated counts do not match measurements: "
            f"per_anchor={associated_by_anchor}, measurements={actual_counts}"
        )
    return raw, numeric, source_summary, per_anchor


def add_derived_fields(frame: pd.DataFrame) -> None:
    finite_headers = finite_series(frame, "header_stamp_s")
    if finite_headers.empty:
        raise ValueError("header_stamp_s has no finite values")
    frame["elapsed_time_s"] = frame["header_stamp_s"] - float(finite_headers.min())
    frame["horizontal_only_difference_m"] = (
        frame["horizontal_range_m"] - frame["measured_range_m"])
    frame["measured_range_first_difference_m"] = np.nan
    frame["residual_first_difference_m"] = np.nan
    frame["header_time_first_difference_s"] = np.nan
    frame["previous_header_stamp_s"] = np.nan
    frame["previous_measured_range_m"] = np.nan
    frame["previous_residual_m"] = np.nan

    for responder_id in RESPONDER_IDS:
        indices = frame.index[frame["responder_id"] == responder_id]
        ordered = frame.loc[indices].sort_values(
            ["header_stamp_s", "_input_row_index"], kind="mergesort")
        frame.loc[ordered.index, "measured_range_first_difference_m"] = (
            ordered["measured_range_m"].diff().to_numpy())
        frame.loc[ordered.index, "residual_first_difference_m"] = (
            ordered["residual_m"].diff().to_numpy())
        frame.loc[ordered.index, "header_time_first_difference_s"] = (
            ordered["header_stamp_s"].diff().to_numpy())
        frame.loc[ordered.index, "previous_header_stamp_s"] = (
            ordered["header_stamp_s"].shift(1).to_numpy())
        frame.loc[ordered.index, "previous_measured_range_m"] = (
            ordered["measured_range_m"].shift(1).to_numpy())
        frame.loc[ordered.index, "previous_residual_m"] = (
            ordered["residual_m"].shift(1).to_numpy())


def formula_check(frame: pd.DataFrame, actual: str, expected: pd.Series) -> Dict[str, object]:
    pair_mask = np.isfinite(frame[actual].to_numpy(dtype=float)) & np.isfinite(expected.to_numpy(dtype=float))
    differences = np.abs(frame.loc[pair_mask, actual].to_numpy() - expected.loc[pair_mask].to_numpy())
    return {
        "finite_pair_count": int(np.count_nonzero(pair_mask)),
        "skipped_nonfinite_pair_count": int(len(frame) - np.count_nonzero(pair_mask)),
        "maximum_absolute_difference": float(np.max(differences)) if differences.size else None,
    }


def describe_field(frame: pd.DataFrame, field: str) -> Dict[str, object]:
    values = finite_series(frame, field).to_numpy(dtype=float)
    skipped = len(frame) - len(values)
    if values.size == 0:
        return {"valid_count": 0, "skipped_nonfinite_count": int(skipped)}
    percentiles = np.percentile(values, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    return {
        "valid_count": int(values.size),
        "skipped_nonfinite_count": int(skipped),
        "minimum": float(np.min(values)),
        "mean": float(np.mean(values)),
        "standard_deviation": float(np.std(values, ddof=0)),
        "p1": float(percentiles[0]), "p5": float(percentiles[1]),
        "p10": float(percentiles[2]), "p25": float(percentiles[3]),
        "median": float(percentiles[4]), "p75": float(percentiles[5]),
        "p90": float(percentiles[6]), "p95": float(percentiles[7]),
        "p99": float(percentiles[8]), "maximum": float(np.max(values)),
    }


def scope_frames(frame: pd.DataFrame) -> List[Tuple[str, Optional[int], pd.DataFrame]]:
    scopes: List[Tuple[str, Optional[int], pd.DataFrame]] = [("overall", None, frame)]
    scopes.extend(("anchor", responder_id,
                   frame[frame["responder_id"] == responder_id])
                  for responder_id in RESPONDER_IDS)
    return scopes


def descriptive_statistics(frame: pd.DataFrame) -> Tuple[List[dict], dict]:
    rows: List[dict] = []
    nested: Dict[str, dict] = {}
    for scope, responder_id, selected in scope_frames(frame):
        scope_name = "overall" if responder_id is None else str(responder_id)
        nested[scope_name] = {}
        for field in DESCRIPTIVE_FIELDS:
            result = describe_field(selected, field)
            nested[scope_name][field] = result
            rows.append({"scope": scope, "responder_id": responder_id,
                         "field": field, **result})
    return rows, nested


def correlation(frame: pd.DataFrame, x_field: str, y_field: str) -> Dict[str, object]:
    mask = (np.isfinite(frame[x_field].to_numpy(dtype=float)) &
            np.isfinite(frame[y_field].to_numpy(dtype=float)))
    x_values = frame.loc[mask, x_field].to_numpy(dtype=float)
    y_values = frame.loc[mask, y_field].to_numpy(dtype=float)
    result: Dict[str, object] = {
        "finite_pair_count": int(x_values.size),
        "skipped_nonfinite_pair_count": int(len(frame) - x_values.size),
        "pearson": None, "spearman": None,
        "pearson_undefined_reason": "", "spearman_undefined_reason": "",
    }
    if x_values.size < 2:
        reason = "fewer than two finite data pairs"
        result["pearson_undefined_reason"] = reason
        result["spearman_undefined_reason"] = reason
        return result
    if np.all(x_values == x_values[0]) or np.all(y_values == y_values[0]):
        reason = "at least one variable is constant"
        result["pearson_undefined_reason"] = reason
        result["spearman_undefined_reason"] = reason
        return result
    pearson = float(scipy_stats.pearsonr(x_values, y_values).statistic)
    spearman = float(scipy_stats.spearmanr(x_values, y_values).statistic)
    if math.isfinite(pearson):
        result["pearson"] = pearson
    else:
        result["pearson_undefined_reason"] = "computed coefficient is non-finite"
    if math.isfinite(spearman):
        result["spearman"] = spearman
    else:
        result["spearman_undefined_reason"] = "computed coefficient is non-finite"
    return result


def correlations(frame: pd.DataFrame) -> Tuple[List[dict], dict]:
    rows: List[dict] = []
    nested: Dict[str, dict] = {}
    for scope, responder_id, selected in scope_frames(frame):
        scope_name = "overall" if responder_id is None else str(responder_id)
        nested[scope_name] = {}
        for x_field, y_field in CORRELATION_PAIRS:
            result = correlation(selected, x_field, y_field)
            pair_name = f"{x_field}__vs__{y_field}"
            nested[scope_name][pair_name] = {"x_field": x_field, "y_field": y_field, **result}
            rows.append({"scope": scope, "responder_id": responder_id,
                         "x_field": x_field, "y_field": y_field, **result})
    return rows, nested


def finite_median(frame: pd.DataFrame, field: str) -> Optional[float]:
    values = finite_series(frame, field).to_numpy(dtype=float)
    return float(np.median(values)) if values.size else None


def quantile_groups(frame: pd.DataFrame) -> Tuple[List[dict], dict, Dict[str, float]]:
    rows: List[dict] = []
    nested: Dict[str, dict] = {}
    p95_by_scope: Dict[str, float] = {}
    for scope, responder_id, selected in scope_frames(frame):
        scope_name = "overall" if responder_id is None else str(responder_id)
        finite_abs = finite_series(selected, "abs_residual_m")
        boundaries = np.percentile(finite_abs.to_numpy(), [0, 50, 90, 95, 99, 100])
        p95_by_scope[scope_name] = float(boundaries[3])
        definitions = (
            ("[minimum,P50]", boundaries[0], boundaries[1], True),
            ("(P50,P90]", boundaries[1], boundaries[2], False),
            ("(P90,P95]", boundaries[2], boundaries[3], False),
            ("(P95,P99]", boundaries[3], boundaries[4], False),
            ("(P99,maximum]", boundaries[4], boundaries[5], False),
        )
        nested[scope_name] = {"boundaries": {
            "minimum": float(boundaries[0]), "p50": float(boundaries[1]),
            "p90": float(boundaries[2]), "p95": float(boundaries[3]),
            "p99": float(boundaries[4]), "maximum": float(boundaries[5]),
        }, "groups": {}}
        for interval, lower, upper, include_lower in definitions:
            values = selected["abs_residual_m"]
            mask = np.isfinite(values.to_numpy(dtype=float))
            if include_lower:
                mask &= (values >= lower) & (values <= upper)
            else:
                mask &= (values > lower) & (values <= upper)
            group = selected.loc[mask]
            result = {
                "sample_count": int(len(group)),
                "lower_boundary_abs_residual_m": float(lower),
                "upper_boundary_abs_residual_m": float(upper),
                "interval": interval,
            }
            for field in QUANTILE_MEDIAN_FIELDS:
                result[f"median_{field}"] = finite_median(group, field)
            nested[scope_name]["groups"][interval] = result
            rows.append({"scope": scope, "responder_id": responder_id, **result})
    return rows, nested, p95_by_scope


def original_and_derived(frame: pd.DataFrame, raw: pd.DataFrame,
                         indices: Sequence[int], extra_fields: Sequence[str]) -> pd.DataFrame:
    output = raw.loc[indices].copy()
    for field in DERIVED_FIELDS + tuple(extra_fields):
        output[field] = frame.loc[indices, field].to_numpy()
    return output


def extreme_outputs(frame: pd.DataFrame, raw: pd.DataFrame,
                    output_dir: Path, p95_by_scope: Dict[str, float]) -> Tuple[dict, dict]:
    largest_indices: List[int] = []
    jump_indices: List[int] = []
    upper_indices: List[int] = []
    maximum_residual_records: Dict[str, dict] = {}
    maximum_jump_records: Dict[str, dict] = {}

    rank_abs = pd.Series(index=frame.index, dtype="Int64")
    rank_jump = pd.Series(index=frame.index, dtype="Int64")
    for responder_id in RESPONDER_IDS:
        selected = frame[frame["responder_id"] == responder_id]
        finite_abs = selected[np.isfinite(selected["abs_residual_m"].to_numpy(dtype=float))]
        ordered_abs = finite_abs.sort_values(
            ["abs_residual_m", "header_stamp_s"], ascending=[False, True], kind="mergesort")
        top_abs = ordered_abs.head(50)
        largest_indices.extend(top_abs.index.tolist())
        rank_abs.loc[top_abs.index] = np.arange(1, len(top_abs) + 1)
        maximum_residual_records[str(responder_id)] = {
            field: python_scalar(ordered_abs.iloc[0][field])
            for field in (
                "header_stamp_s", "measured_range_m", "predicted_range_m",
                "horizontal_range_m", "residual_m", "abs_residual_m",
                "measured_range_first_difference_m", "header_time_first_difference_s",
            )
        }

        finite_jump = selected[np.isfinite(
            selected["measured_range_first_difference_m"].to_numpy(dtype=float))].copy()
        finite_jump["_abs_jump"] = np.abs(finite_jump["measured_range_first_difference_m"])
        ordered_jump = finite_jump.sort_values(
            ["_abs_jump", "header_stamp_s"], ascending=[False, True], kind="mergesort")
        top_jump = ordered_jump.head(50)
        jump_indices.extend(top_jump.index.tolist())
        rank_jump.loc[top_jump.index] = np.arange(1, len(top_jump) + 1)
        maximum_jump_records[str(responder_id)] = {
            field: python_scalar(ordered_jump.iloc[0][field])
            for field in (
                "header_stamp_s", "measured_range_m", "previous_header_stamp_s",
                "previous_measured_range_m", "previous_residual_m",
                "measured_range_first_difference_m", "header_time_first_difference_s",
                "residual_m", "abs_residual_m",
            )
        }

        upper = selected[
            np.isfinite(selected["abs_residual_m"].to_numpy(dtype=float)) &
            (selected["abs_residual_m"] > p95_by_scope[str(responder_id)])
        ].sort_values(["header_stamp_s", "_input_row_index"], kind="mergesort")
        upper_indices.extend(upper.index.tolist())

    frame["rank_within_anchor"] = rank_abs
    largest = original_and_derived(frame, raw, largest_indices, ("rank_within_anchor",))
    largest.to_csv(output_dir / "largest_abs_residual_records.csv", index=False)

    frame["rank_within_anchor"] = rank_jump
    jumps = original_and_derived(
        frame, raw, jump_indices,
        ("rank_within_anchor", "previous_header_stamp_s", "previous_measured_range_m",
         "previous_residual_m"))
    jumps.to_csv(output_dir / "largest_measured_range_jumps.csv", index=False)

    upper = original_and_derived(frame, raw, upper_indices, ())
    upper.to_csv(output_dir / "upper_five_percent_abs_residual_records.csv", index=False)
    return maximum_residual_records, maximum_jump_records


def six_axes(title: str) -> Tuple[plt.Figure, np.ndarray]:
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=False)
    figure.suptitle(title)
    return figure, axes


def finish_plot(path: Path, figure: plt.Figure) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite plot: {path}")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_by_anchor_lines(frame: pd.DataFrame, path: Path, title: str,
                         fields: Sequence[Tuple[str, str]], ylabel: str,
                         zero_line: bool = False) -> None:
    figure, axes = six_axes(title)
    for axis, responder_id in zip(axes.flat, RESPONDER_IDS):
        selected = frame[frame["responder_id"] == responder_id].sort_values("elapsed_time_s")
        for field, label in fields:
            mask = (np.isfinite(selected["elapsed_time_s"].to_numpy(dtype=float)) &
                    np.isfinite(selected[field].to_numpy(dtype=float)))
            axis.plot(selected.loc[mask, "elapsed_time_s"], selected.loc[mask, field],
                      linewidth=0.8, alpha=0.8, label=label)
        if zero_line:
            axis.axhline(0.0, color="black", linewidth=1.0)
        axis.set_title(str(responder_id))
        axis.set_xlabel("elapsed time [s]")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
        if len(fields) > 1:
            axis.legend(fontsize=8)
    finish_plot(path, figure)


def quality_scatter(frame: pd.DataFrame, path: Path, y_field: str, title: str) -> None:
    x_fields = (
        ("range_error_estimate_m", "range error estimate [m]"),
        ("snr_db", "SNR [dB]"), ("noise", "noise"), ("vpeak", "vpeak"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, len(RESPONDER_IDS)))
    for axis, (x_field, x_label) in zip(axes.flat, x_fields):
        for color, responder_id in zip(colors, RESPONDER_IDS):
            selected = frame[frame["responder_id"] == responder_id]
            mask = (np.isfinite(selected[x_field].to_numpy(dtype=float)) &
                    np.isfinite(selected[y_field].to_numpy(dtype=float)))
            axis.scatter(selected.loc[mask, x_field], selected.loc[mask, y_field],
                         s=5, alpha=0.3, color=color, label=str(responder_id))
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_field)
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8, title="responder_id")
    figure.suptitle(title)
    finish_plot(path, figure)


def plot_horizontal_distribution(frame: pd.DataFrame, path: Path) -> None:
    figure, axes = six_axes("Horizontal-only difference distributions by anchor")
    for axis, responder_id in zip(axes.flat, RESPONDER_IDS):
        selected = frame[frame["responder_id"] == responder_id]
        values = finite_series(selected, "horizontal_only_difference_m")
        axis.hist(values, bins=60, alpha=0.8)
        axis.axvline(0.0, color="red", linestyle="--", linewidth=1.5)
        axis.set_title(str(responder_id))
        axis.set_xlabel("horizontal range - measured range [m]")
        axis.set_ylabel("count")
        axis.grid(True, alpha=0.25)
    finish_plot(path, figure)


def plot_ecdf(frame: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(11, 7))
    for responder_id in RESPONDER_IDS:
        selected = frame[frame["responder_id"] == responder_id]
        values = np.sort(finite_series(selected, "abs_residual_m").to_numpy(dtype=float))
        probabilities = np.arange(1, len(values) + 1) / len(values)
        axis.plot(values, probabilities, linewidth=1.2, label=str(responder_id))
    axis.set_xlabel("absolute residual [m]")
    axis.set_ylabel("empirical cumulative probability")
    axis.set_title("Absolute residual empirical CDF by anchor")
    axis.grid(True, alpha=0.3)
    axis.legend(title="responder_id")
    finish_plot(path, figure)


def main() -> int:
    args = parse_args()
    try:
        measurements_path = require_file(args.measurements, "measurements CSV")
        summary_path = require_file(args.summary, "summary YAML")
        per_anchor_path = require_file(args.per_anchor, "per-anchor CSV")
        output_dir = args.output_dir.expanduser().resolve()
        if output_dir.exists():
            raise ValueError(f"output directory already exists; refusing to overwrite: {output_dir}")

        raw, frame, source_summary, _ = load_inputs(
            measurements_path, summary_path, per_anchor_path)
        actual_fields = list(raw.columns)
        add_derived_fields(frame)
        nonfinite_counts = {
            field: int(np.count_nonzero(~np.isfinite(frame[field].to_numpy(dtype=float))))
            for field in actual_fields
        }
        formula_checks = {
            "residual_m_equals_predicted_minus_measured": formula_check(
                frame, "residual_m", frame["predicted_range_m"] - frame["measured_range_m"]),
            "abs_residual_m_equals_abs_residual": formula_check(
                frame, "abs_residual_m", frame["residual_m"].abs()),
            "height_squared_equals_measured_squared_minus_horizontal_squared": formula_check(
                frame, "height_squared_observation_m2",
                frame["measured_range_m"] ** 2 - frame["horizontal_range_m"] ** 2),
        }
        descriptive_rows, descriptive_nested = descriptive_statistics(frame)
        correlation_rows, correlation_nested = correlations(frame)
        quantile_rows, quantile_nested, p95_by_scope = quantile_groups(frame)

        output_dir.mkdir(parents=True, exist_ok=False)
        pd.DataFrame(descriptive_rows).to_csv(
            output_dir / "uwb_long_tail_descriptive_statistics.csv", index=False)
        pd.DataFrame(correlation_rows).to_csv(
            output_dir / "uwb_long_tail_correlations.csv", index=False)
        pd.DataFrame(quantile_rows).to_csv(
            output_dir / "uwb_long_tail_quantile_groups.csv", index=False)
        maximum_residual_records, maximum_jump_records = extreme_outputs(
            frame, raw, output_dir, p95_by_scope)

        plot_by_anchor_lines(
            frame, output_dir / "range_components_vs_time_by_anchor.png",
            "Range components versus time by anchor",
            (("measured_range_m", "measured"), ("predicted_range_m", "predicted"),
             ("horizontal_range_m", "horizontal")), "range [m]")
        plot_by_anchor_lines(
            frame, output_dir / "residual_vs_time_by_anchor.png",
            "Residual versus time by anchor", (("residual_m", "residual"),),
            "predicted - measured [m]", True)
        plot_by_anchor_lines(
            frame, output_dir / "height_squared_vs_time_by_anchor.png",
            "Height-squared observation versus time by anchor",
            (("height_squared_observation_m2", "height squared"),),
            "measured² - horizontal² [m²]", True)
        plot_by_anchor_lines(
            frame, output_dir / "measured_range_first_difference_vs_time_by_anchor.png",
            "Measured-range first difference versus time by anchor",
            (("measured_range_first_difference_m", "first difference"),),
            "current - previous measured range [m]", True)
        quality_scatter(frame, output_dir / "residual_vs_quality_fields.png",
                        "residual_m", "Residual versus quality fields")
        quality_scatter(frame, output_dir / "abs_residual_vs_quality_fields.png",
                        "abs_residual_m", "Absolute residual versus quality fields")
        plot_horizontal_distribution(
            frame, output_dir / "horizontal_only_difference_by_anchor.png")
        plot_ecdf(frame, output_dir / "residual_empirical_cdf_by_anchor.png")

        generated_files = sorted(path.name for path in output_dir.iterdir())
        summary = {
            "inputs": {
                "measurements": str(measurements_path),
                "summary": str(summary_path),
                "per_anchor": str(per_anchor_path),
            },
            "output_directory": str(output_dir),
            "actual_measurement_csv_fields": actual_fields,
            "csv_total_rows": int(len(frame)),
            "rows_by_responder_id": {
                int(key): int(value) for key, value in
                frame.groupby("responder_id").size().to_dict().items()
            },
            "allowed_responder_ids": list(RESPONDER_IDS),
            "source_summary_associated_count": int(source_summary["associated_count"]),
            "nonfinite_counts_by_input_field": nonfinite_counts,
            "derived_field_nonfinite_counts": {
                field: int(np.count_nonzero(~np.isfinite(frame[field].to_numpy(dtype=float))))
                for field in DERIVED_FIELDS
            },
            "formula_consistency_checks": formula_checks,
            "descriptive_statistics": descriptive_nested,
            "correlations": correlation_nested,
            "abs_residual_quantile_groups": quantile_nested,
            "maximum_abs_residual_record_by_anchor": maximum_residual_records,
            "maximum_measured_range_jump_record_by_anchor": maximum_jump_records,
            "generated_files": generated_files + ["uwb_long_tail_analysis_summary.yaml"],
            "interpretation_limit": (
                "Descriptive statistics only; no LOS/NLOS, hardware, synchronization, "
                "coordinate, height, or filtering-threshold conclusion is encoded."
            ),
        }
        with (output_dir / "uwb_long_tail_analysis_summary.yaml").open("x") as stream:
            yaml.safe_dump(python_scalar(summary), stream, sort_keys=False,
                           default_flow_style=False, allow_unicode=True)

        print(f"measurements: {measurements_path}")
        print(f"summary: {summary_path}")
        print(f"per-anchor: {per_anchor_path}")
        print(f"output directory: {output_dir}")
        print(f"actual CSV fields: {actual_fields}")
        print(f"CSV rows: {len(frame)}")
        print(f"rows by responder: {frame.groupby('responder_id').size().to_dict()}")
        print(f"nonfinite input fields: {nonfinite_counts}")
        print(f"formula checks: {formula_checks}")
        for responder_id in RESPONDER_IDS:
            anchor = descriptive_nested[str(responder_id)]
            print(f"anchor {responder_id} abs residual: {anchor['abs_residual_m']}")
            print(f"anchor {responder_id} measured first difference: "
                  f"{anchor['measured_range_first_difference_m']}")
            print(f"anchor {responder_id} max abs record: "
                  f"{maximum_residual_records[str(responder_id)]}")
            print(f"anchor {responder_id} max range jump: "
                  f"{maximum_jump_records[str(responder_id)]}")
        print(f"generated files: {summary['generated_files']}")
        return 0
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
