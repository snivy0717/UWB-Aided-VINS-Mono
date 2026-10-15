#!/usr/bin/env python3
"""Causal UWB-position quality diagnostics and short-window VIO alignment.

Stop-control truth is deliberately loaded only after every quality decision and
alignment transform has been frozen.  The gates in this file are engineering
sensitivity settings, not paper-derived chi-square tests.
"""

import argparse
import csv
import importlib.util
import itertools
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


HERE = Path(__file__).resolve().parent
BASE_TOOL = HERE / "validate_uwb_vio_short_window_trajectory_alignment.py"
SPEC = importlib.util.spec_from_file_location("uwb_short_window_baseline", BASE_TOOL)
BASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BASE)

SCHEMES = (
    "ungated_ols", "ungated_huber", "residual_only", "geometry_only",
    "subset_consensus_only", "residual_geometry",
    "residual_geometry_subset", "strict_causal_quality_gate",
    "exactly_three_temporal_sensitivity",
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectory", required=True, type=Path)
    p.add_argument("--uwb", required=True, type=Path)
    p.add_argument("--stops", required=True, type=Path)
    p.add_argument("--controls", required=True, type=Path)
    p.add_argument("--anchors", required=True, type=Path)
    p.add_argument("--current-d-summary", required=True, type=Path)
    p.add_argument("--tag-height-m", required=True, type=float)
    p.add_argument("--max-age-s", default=0.24, type=float)
    p.add_argument("--validation-residual-m", default=2.0, type=float,
                   help="Main independent held-out range threshold; existing P04 value.")
    p.add_argument("--max-range-residual-m", default=2.0, type=float)
    p.add_argument("--max-condition", default=100.0, type=float)
    p.add_argument("--max-subset-dispersion-m", default=2.0, type=float)
    p.add_argument("--max-speed-mps", default=3.0, type=float)
    p.add_argument("--max-innovation-m", default=3.0, type=float)
    p.add_argument("--reacquisition-gap-s", default=1.0, type=float)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--overwrite", action="store_true")
    return p


def split_values(value, cast=float):
    return [cast(x) for x in str(value).split(";") if x != ""]


def selected_from_row(row):
    ids = split_values(row["responder_ids"], int)
    stamps = split_values(row["source_timestamps_ns"], int)
    ages = split_values(row["source_ages_s"])
    ranges = split_values(row["selected_ranges_m"])
    errors = split_values(row["selected_range_errors_m"])
    noises = split_values(row["selected_noise"], int)
    vpeaks = split_values(row["selected_vpeak"], int)
    snrs = split_values(row["selected_snr_db"])
    arrays = (ids, stamps, ages, ranges, errors, noises, vpeaks, snrs)
    if len({len(x) for x in arrays}) != 1:
        raise ValueError("inconsistent selected-measurement arrays")
    return [{"responder_id": values[0], "stamp_ns": values[1], "age_s": values[2],
             "measured_range_m": values[3], "range_error_m": values[4],
             "noise": values[5], "vpeak": values[6], "snr_db": values[7]}
            for values in zip(*arrays)]


def predicted_range(point, anchor, tag_height):
    return math.sqrt(float(np.sum((np.asarray(point)-anchor[:2])**2))
                     + (tag_height-anchor[2])**2)


def geometry(point, selected, anchors, tag_height):
    rows = []
    for item in selected:
        anchor = anchors[item["responder_id"]]
        distance = predicted_range(point, anchor, tag_height)
        rows.append((np.asarray(point)-anchor[:2])/max(distance, 1e-12))
    j = np.asarray(rows)
    singular = np.linalg.svd(j, compute_uv=False)
    rank = int(np.linalg.matrix_rank(j))
    normal_eigenvalues = np.linalg.eigvalsh(j.T @ j)
    condition = math.inf if rank < 2 or singular[-1] <= 1e-12 else float(singular[0]/singular[-1])
    horizontal = math.inf if normal_eigenvalues[0] <= 1e-12 else float(math.sqrt(1/normal_eigenvalues[0]))
    return j, singular, rank, normal_eigenvalues, condition, horizontal


def subset_diagnostics(selected, anchors, tag_height, validation_threshold):
    rows, candidates = [], []
    if len(selected) < 4:
        return rows, candidates, None, math.nan, math.nan, math.nan
    all_ids = tuple(item["responder_id"] for item in selected)
    for indices in itertools.combinations(range(len(selected)), 3):
        subset = [selected[i] for i in indices]
        fit = BASE.solve_uwb_position(subset, anchors, tag_height, "huber")
        held = [item for i, item in enumerate(selected) if i not in indices]
        held_residuals = [predicted_range(fit["point"], anchors[x["responder_id"]], tag_height)
                          - x["measured_range_m"] for x in held]
        support = sum(abs(x) <= validation_threshold for x in held_residuals)
        validated = bool(fit["converged"] and held and support == len(held))
        record = {"subset_ids": ";".join(str(subset[i]["responder_id"]) for i in range(3)),
                  "all_ids": ";".join(map(str, all_ids)), "x": float(fit["point"][0]),
                  "y": float(fit["point"][1]), "solver_success": int(fit["converged"]),
                  "subset_condition": fit["condition"], "held_out_ids": ";".join(str(x["responder_id"]) for x in held),
                  "held_out_signed_residuals_m": ";".join(repr(x) for x in held_residuals),
                  "held_out_max_abs_residual_m": max(map(abs, held_residuals)),
                  "support_count": support, "validated": int(validated)}
        rows.append(record)
        if validated:
            candidates.append((record, np.asarray(fit["point"])))
    if not candidates:
        return rows, candidates, None, math.nan, math.nan, math.nan
    center = np.median(np.asarray([x[1] for x in candidates]), axis=0)
    dispersions = np.asarray([np.linalg.norm(x[1]-center) for x in candidates])
    for record, point in candidates:
        record["distance_to_consensus_m"] = float(np.linalg.norm(point-center))
    candidates.sort(key=lambda x: (-x[0]["support_count"], x[0]["held_out_max_abs_residual_m"],
                                   x[0]["subset_condition"], x[0]["distance_to_consensus_m"], x[0]["subset_ids"]))
    return (rows, candidates, candidates[0][1], float(np.median(dispersions)),
            float(np.quantile(dispersions, .9)), float(np.max(dispersions)))


def loo_diagnostics(point, selected, anchors, tag_height):
    rows = []
    if len(selected) < 4:
        return rows
    for held_index, held in enumerate(selected):
        subset = [x for i, x in enumerate(selected) if i != held_index]
        fit = BASE.solve_uwb_position(subset, anchors, tag_height, "huber")
        change = float(np.linalg.norm(fit["point"]-point)) if fit["converged"] else math.nan
        residual = (predicted_range(fit["point"], anchors[held["responder_id"]], tag_height)
                    - held["measured_range_m"]) if fit["converged"] else math.nan
        rows.append({"held_out_responder_id": held["responder_id"],
                     "solver_success": int(fit["converged"]),
                     "held_out_signed_residual_m": residual,
                     "position_change_m": change})
    return rows


def temporal_check(candidate, stamp_ns, history, max_speed, max_innovation, reacquisition_gap):
    result = {"temporal_displacement_m": math.nan, "temporal_dt_s": math.nan,
              "temporal_speed_mps": math.nan, "temporal_prediction_innovation_m": math.nan,
              "reacquisition": 0, "temporal_ok": 1}
    if not history:
        return result
    last_stamp, last_point = history[-1]
    dt = (stamp_ns-last_stamp)*1e-9
    result["temporal_dt_s"] = dt
    result["temporal_displacement_m"] = float(np.linalg.norm(candidate-last_point))
    if dt <= 0:
        result["temporal_ok"] = 0
        return result
    if dt > reacquisition_gap:
        result["reacquisition"] = 1
        return result
    result["temporal_speed_mps"] = result["temporal_displacement_m"]/dt
    if len(history) >= 2:
        prior_stamp, prior_point = history[-2]
        prior_dt = (last_stamp-prior_stamp)*1e-9
        if 0 < prior_dt <= reacquisition_gap:
            prediction = last_point+(last_point-prior_point)*(dt/prior_dt)
            result["temporal_prediction_innovation_m"] = float(np.linalg.norm(candidate-prediction))
    speed_ok = result["temporal_speed_mps"] <= max_speed
    innovation_ok = (not math.isfinite(result["temporal_prediction_innovation_m"]) or
                     result["temporal_prediction_innovation_m"] <= max_innovation)
    result["temporal_ok"] = int(speed_ok and innovation_ok)
    return result


def quality_decisions(baseline_rows, anchors, tag_height, args):
    decisions, subset_rows, heldout_rows = [], [], []
    histories = {name: [] for name in SCHEMES}
    for base in baseline_rows:
        selected = selected_from_row(base)
        if any(x["stamp_ns"] > int(base["target_timestamp_ns"]) for x in selected):
            raise AssertionError("future source measurement entered localization")
        if any(x["age_s"] < 0 or x["age_s"] > args.max_age_s+1e-12 for x in selected):
            raise AssertionError("out-of-age source measurement entered localization")
        point = np.asarray([base["huber_x"], base["huber_y"]])
        residuals = np.asarray([predicted_range(point, anchors[x["responder_id"]], tag_height)
                                - x["measured_range_m"] for x in selected])
        j, singular, rank, eigs, condition, horizontal = geometry(point, selected, anchors, tag_height)
        sub, candidates, consensus, disp_med, disp_p90, disp_max = subset_diagnostics(
            selected, anchors, tag_height, args.validation_residual_m)
        loo = loo_diagnostics(point, selected, anchors, tag_height)
        for value in sub:
            subset_rows.append({"target_timestamp_ns": base["target_timestamp_ns"], **value})
        for value in loo:
            heldout_rows.append({"target_timestamp_ns": base["target_timestamp_ns"], **value})
        max_index = int(np.argmax(np.abs(residuals)))
        common = {**base, "signed_residuals_m": ";".join(repr(float(x)) for x in residuals),
                  "residual_abs_median": float(np.median(np.abs(residuals))),
                  "residual_abs_maximum": float(np.max(np.abs(residuals))),
                  "largest_residual_responder_id": selected[max_index]["responder_id"],
                  "jacobian_rank": rank, "jacobian_singular_values": ";".join(repr(float(x)) for x in singular),
                  "normal_eigenvalues": ";".join(repr(float(x)) for x in eigs),
                  "condition_number": condition, "horizontal_geometry": horizontal,
                  "subset_count": len(sub), "validated_subset_count": len(candidates),
                  "subset_consensus_x": consensus[0] if consensus is not None else math.nan,
                  "subset_consensus_y": consensus[1] if consensus is not None else math.nan,
                  "subset_dispersion_median_m": disp_med, "subset_dispersion_p90_m": disp_p90,
                  "subset_dispersion_max_m": disp_max,
                  "selected_subset": candidates[0][0]["subset_ids"] if candidates else "",
                  "selected_held_out_max_abs_residual_m": candidates[0][0]["held_out_max_abs_residual_m"] if candidates else math.nan,
                  "max_leave_one_out_position_change_m": max([x["position_change_m"] for x in loo], default=math.nan),
                  "exactly_three_unverified": int(len(selected) == 3)}
        for scheme in SCHEMES:
            candidate = np.asarray([base["ols_x"], base["ols_y"]]) if scheme == "ungated_ols" else point.copy()
            if scheme in ("subset_consensus_only", "residual_geometry_subset", "strict_causal_quality_gate") and consensus is not None:
                candidate = consensus.copy()
            valid = bool(base["ols_converged"] if scheme == "ungated_ols" else base["huber_converged"])
            reasons = []
            residual_ok = common["residual_abs_maximum"] <= args.max_range_residual_m
            geometry_ok = rank == 2 and condition <= args.max_condition
            subset_ok = len(selected) >= 4 and consensus is not None and disp_max <= args.max_subset_dispersion_m
            temporal = temporal_check(candidate, int(base["target_timestamp_ns"]), histories[scheme],
                                      args.max_speed_mps, args.max_innovation_m, args.reacquisition_gap_s)
            if not valid: reasons.append("solver_failure_or_nonfinite")
            if scheme in ("residual_only", "residual_geometry", "residual_geometry_subset", "strict_causal_quality_gate") and not residual_ok:
                reasons.append("range_residual")
            if scheme in ("geometry_only", "residual_geometry", "residual_geometry_subset", "strict_causal_quality_gate", "exactly_three_temporal_sensitivity") and not geometry_ok:
                reasons.append("geometry")
            if scheme in ("subset_consensus_only", "residual_geometry_subset", "strict_causal_quality_gate") and not subset_ok:
                reasons.append("independent_subset_validation")
            if scheme == "strict_causal_quality_gate" and len(selected) < 4:
                reasons.append("strict_requires_four_anchors")
            if scheme == "exactly_three_temporal_sensitivity" and len(selected) != 3:
                reasons.append("not_exactly_three")
            if scheme in ("strict_causal_quality_gate", "exactly_three_temporal_sensitivity") and not temporal["temporal_ok"]:
                reasons.append("causal_temporal")
            accepted = valid and not reasons
            if accepted:
                histories[scheme].append((int(base["target_timestamp_ns"]), candidate.copy()))
                histories[scheme] = histories[scheme][-2:]
            decisions.append({**common, "scheme": scheme, "candidate_x": candidate[0], "candidate_y": candidate[1],
                              **temporal, "accepted": int(accepted), "reject_reasons": ";".join(reasons),
                              "independently_validated": int(subset_ok)})
    return decisions, subset_rows, heldout_rows


def accepted_records(decisions, scheme):
    seen, result = set(), []
    for row in decisions:
        if row["scheme"] != scheme or not row["accepted"] or row["source_combination"] in seen:
            continue
        seen.add(row["source_combination"])
        copy = dict(row); copy["huber_x"] = row["candidate_x"]; copy["huber_y"] = row["candidate_y"]
        copy["huber_converged"] = 1; result.append(copy)
    return result


def fit_quality_alignments(decisions, trajectory, lever):
    prefix, sliding = [], []
    for scheme in SCHEMES:
        records = accepted_records(decisions, scheme)
        if not records:
            continue
        first, last = int(records[0]["target_timestamp_ns"]), int(records[-1]["target_timestamp_ns"])
        for seconds in BASE.PREFIX_SECONDS:
            end = first+int(seconds*1e9)
            window = [x for x in records if int(x["target_timestamp_ns"]) <= end]
            for model in ("SE2", "Sim2"):
                fit, _ = BASE.fit_alignment(window, trajectory, lever, model, BASE.PRIMARY_METHOD,
                                            f"prefix_{seconds}s", first, end, True)
                fit["scheme"] = scheme; prefix.append(fit)
        for seconds in BASE.SLIDING_SECONDS:
            start = first
            while start <= last:
                end = start+int(seconds*1e9)
                window = [x for x in records if start <= int(x["target_timestamp_ns"]) <= end]
                for model in ("SE2", "Sim2"):
                    fit, _ = BASE.fit_alignment(window, trajectory, lever, model, BASE.PRIMARY_METHOD,
                                                f"sliding_{seconds}s", start, end, True)
                    fit["scheme"] = scheme; sliding.append(fit)
                start += int(BASE.SLIDING_STRIDE_SECONDS*1e9)
    return prefix, sliding


def metric_rows(values):
    values = np.asarray(list(values), dtype=float)
    if not len(values): return {"count": 0, "mean": math.nan, "median": math.nan, "rmse": math.nan, "p90": math.nan, "p95": math.nan, "maximum": math.nan}
    return {"count": len(values), "mean": float(np.mean(values)), "median": float(np.median(values)),
            "rmse": float(math.sqrt(np.mean(values*values))), "p90": float(np.quantile(values,.9)),
            "p95": float(np.quantile(values,.95)), "maximum": float(np.max(values))}


def summarize_schemes(decisions):
    rows = []
    for scheme in SCHEMES:
        current = [x for x in decisions if x["scheme"] == scheme]
        accepted = [x for x in current if x["accepted"]]
        rows.append({"scheme": scheme, "candidate_count": len(current), "accepted_count": len(accepted),
                     "rejected_count": len(current)-len(accepted),
                     "accepted_fraction": len(accepted)/len(current) if current else 0,
                     **{"accepted_residual_"+k: v for k,v in metric_rows(x["huber_rmse_m"] for x in accepted).items()},
                     "exactly_three_accepted": sum(x["anchor_count"] == 3 for x in accepted),
                     "four_or_more_accepted": sum(x["anchor_count"] >= 4 for x in accepted)})
    return rows


def quality_sensitivities(decisions):
    baseline = [x for x in decisions if x["scheme"] == "ungated_huber"]
    rows = []
    for kind, values, field, comparison in (
        ("range_residual_threshold_m", (.5,1.,2.,3.), "residual_abs_maximum", lambda x,t:x<=t),
        ("condition_threshold", (30.,100.,300.), "condition_number", lambda x,t:x<=t),
        ("causal_speed_threshold_mps", (1.5,2.,3.,5.), "temporal_speed_mps", lambda x,t:not math.isfinite(x) or x<=t)):
        for threshold in values:
            kept = [x for x in baseline if comparison(float(x[field]),threshold)]
            rows.append({"sensitivity": kind, "threshold": threshold, "accepted_count": len(kept),
                         "accepted_fraction": len(kept)/len(baseline),
                         **{"residual_"+k:v for k,v in metric_rows(x["huber_rmse_m"] for x in kept).items()}})
    return rows


def diagnostics(decisions, anchors):
    baseline = [x for x in decisions if x["scheme"] == "ungated_huber"]
    per_anchor = []
    for responder in sorted(anchors):
        residual, ages, noise, vpeak, snr, errors, largest = [], [], [], [], [], [], 0
        excluded = 0; loo = []
        for row in baseline:
            selected = selected_from_row(row)
            ids = [x["responder_id"] for x in selected]
            if responder not in ids: continue
            index = ids.index(responder); signed = split_values(row["signed_residuals_m"])[index]
            residual.append(signed); ages.append(selected[index]["age_s"]); noise.append(selected[index]["noise"])
            vpeak.append(selected[index]["vpeak"]); snr.append(selected[index]["snr_db"]); errors.append(selected[index]["range_error_m"])
            largest += row["largest_residual_responder_id"] == responder
            if row["validated_subset_count"] and str(responder) not in row["selected_subset"].split(";"): excluded += 1
        absolute=np.abs(residual)
        def corr(values):
            return float(np.corrcoef(values,absolute)[0,1]) if len(values)>1 and np.std(values)>0 and np.std(absolute)>0 else math.nan
        per_anchor.append({"responder_id":responder,"use_count":len(residual),"largest_residual_count":largest,
                           "consensus_excluded_count":excluded,"signed_median_m":float(np.median(residual)),
                           "signed_mad_m":float(np.median(np.abs(residual-np.median(residual)))),
                           "abs_p90_m":float(np.quantile(absolute,.9)),"abs_p95_m":float(np.quantile(absolute,.95)),
                           "abs_maximum_m":float(np.max(absolute)),"age_abs_residual_correlation":corr(ages),
                           "noise_abs_residual_correlation":corr(noise),"vpeak_abs_residual_correlation":corr(vpeak),
                           "snr_abs_residual_correlation":corr(snr),"range_error_abs_residual_correlation":corr(errors)})
    combo_rows=[]
    for combo, group in itertools.groupby(sorted(baseline,key=lambda x:x["responder_ids"]),key=lambda x:x["responder_ids"]):
        values=list(group); jumps=[]
        for a,b in zip(values,values[1:]): jumps.append(math.hypot(b["candidate_x"]-a["candidate_x"],b["candidate_y"]-a["candidate_y"]))
        combo_rows.append({"responder_ids":combo,"count":len(values),"validated_count":sum(x["independently_validated"] for x in values),
                           **{"residual_"+k:v for k,v in metric_rows(x["huber_rmse_m"] for x in values).items()},
                           **{"jump_"+k:v for k,v in metric_rows(jumps).items()}})
    return per_anchor,combo_rows


def write_outputs(output, manifest, baseline, decisions, subsets, heldout, schemes, sensitivities,
                  per_anchor, combinations, prefix, sliding, stop_rows, closure_rows, args, overwrite):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and not overwrite: raise FileExistsError(f"output directory is not empty: {output}")
    def w(name, rows): BASE.write_csv(output/name, rows, overwrite=overwrite)
    w("input_manifest.csv",manifest); w("uwb_measurements_per_update.csv",baseline)
    w("uwb_positions_ungated.csv",[x for x in decisions if x["scheme"] in ("ungated_ols","ungated_huber")])
    w("uwb_positions_quality_decisions.csv",decisions); w("subset_solutions.csv",subsets)
    w("held_out_anchor_validation.csv",heldout); w("per_anchor_residual_statistics.csv",per_anchor)
    w("anchor_combination_statistics.csv",combinations)
    w("geometry_statistics.csv",[{"scheme":"ungated_huber",**metric_rows(x["condition_number"] for x in decisions if x["scheme"]=="ungated_huber" and math.isfinite(x["condition_number"]))}])
    w("temporal_gate_statistics.csv",sensitivities); w("quality_scheme_comparison.csv",schemes)
    w("prefix_alignment_results.csv",prefix); w("sliding_window_alignment_results.csv",sliding)
    stability=[]
    for key, values in itertools.groupby(sorted([x for x in sliding if x.get("converged")],key=lambda x:(x["scheme"],x["model"],x["fit_label"],x["start_stamp_ns"])),key=lambda x:(x["scheme"],x["model"],x["fit_label"])):
        values=list(values); stability.append({"scheme":key[0],"model":key[1],"window":key[2],"valid_windows":len(values),
            "scale_std":float(np.std([x["scale_map_per_vins"] for x in values])),"yaw_deg_std":float(np.std([x["yaw_deg"] for x in values])),
            "translation_step_median":float(np.median([math.hypot(b["translation_x_m"]-a["translation_x_m"],b["translation_y_m"]-a["translation_y_m"]) for a,b in zip(values,values[1:])])) if len(values)>1 else math.nan,
            "scale_boundary_count":sum(x.get("scale_boundary_reached",0) for x in values)})
    w("transform_stability_statistics.csv",stability); w("held_out_stop_statistics.csv",stop_rows)
    w("repeated_location_closure_statistics.csv",closure_rows)
    reasons=[]
    for scheme in SCHEMES:
        count=Counter(r for x in decisions if x["scheme"]==scheme for r in x["reject_reasons"].split(";") if r)
        reasons.extend({"scheme":scheme,"reason":k,"count":v} for k,v in sorted(count.items()))
    w("rejected_reason_counts.csv",reasons)
    summary={"scope":"offline causal UWB quality gating and short-window alignment",
             "inputs":manifest,"thresholds":{"max_age_s":args.max_age_s,"validation_residual_m":args.validation_residual_m,
             "max_range_residual_m":args.max_range_residual_m,"max_condition":args.max_condition,
             "max_subset_dispersion_m":args.max_subset_dispersion_m,"max_speed_mps":args.max_speed_mps,
             "max_innovation_m":args.max_innovation_m,"reacquisition_gap_s":args.reacquisition_gap_s,
             "residual_sensitivity_m":[.5,1.,2.,3.],"condition_sensitivity":[30.,100.,300.],"speed_sensitivity_mps":[1.5,2.,3.,5.]},
             "quality_schemes":list(SCHEMES),"association":{"history_size":4,"latest_past_only":True,"future_source_count":0,
             "max_age_s":args.max_age_s,"same_source_can_serve_adjacent_updates":True,"alignment_source_combination_deduplicated":True},
             "chi_square_gate":False,"gate_name":"range residual / normalized-residual-style engineering thresholds; no state P or innovation S",
             "baseline":{"attempts":len(baseline),"huber_success":sum(x["huber_converged"] for x in baseline),
             "distinct_source_combinations":len({x["source_combination"] for x in baseline if x["huber_converged"]})},
             "scheme_comparison":schemes,"per_anchor":per_anchor,"alignment":{"prefix":prefix,"sliding":sliding,"stability":stability},
             "held_out_stops":stop_rows,"repeat_closure":closure_rows,
             "S13_through_S16_used_for_quality_or_alignment":False,
             "confirmed":["quality decisions are causal","three-anchor solutions are not independently validated"],
             "unconfirmed":["accepted UWB positions are not continuous ground truth","measurement error estimate is not assumed to be a calibrated standard deviation"]}
    (output/"validation_summary.yaml").write_text(yaml.safe_dump(BASE.yaml_plain(summary),sort_keys=False,allow_unicode=True))
    raw=[x for x in decisions if x["scheme"]=="ungated_huber"]
    strict=[x for x in decisions if x["scheme"]=="strict_causal_quality_gate"]
    def fig(name, fn): BASE.save_plot(output/name,fn,overwrite)
    fig("raw_uwb_positions_scatter.png",lambda ax:(ax.scatter([x["candidate_x"] for x in raw],[x["candidate_y"] for x in raw],s=2),ax.set_aspect("equal"),ax.grid(True)))
    fig("accepted_rejected_uwb_positions.png",lambda ax:(ax.scatter([x["candidate_x"] for x in strict if not x["accepted"]],[x["candidate_y"] for x in strict if not x["accepted"]],s=2,label="rejected"),ax.scatter([x["candidate_x"] for x in strict if x["accepted"]],[x["candidate_y"] for x in strict if x["accepted"]],s=3,label="accepted"),ax.legend(),ax.set_aspect("equal")))
    fig("accepted_positions_by_anchor_count.png",lambda ax:([ax.scatter([x["candidate_x"] for x in strict if x["accepted"] and x["anchor_count"]==n],[x["candidate_y"] for x in strict if x["accepted"] and x["anchor_count"]==n],s=3,label=str(n)) for n in range(3,7)],ax.legend(),ax.set_aspect("equal")))
    fig("residual_vs_geometry_condition.png",lambda ax:(ax.scatter([x["condition_number"] for x in raw],[x["huber_rmse_m"] for x in raw],s=2),ax.set_xlabel("condition"),ax.set_ylabel("range RMSE [m]"),ax.grid(True)))
    fig("residual_vs_source_age.png",lambda ax:(ax.scatter([max(split_values(x["source_ages_s"])) for x in raw],[x["huber_rmse_m"] for x in raw],s=2),ax.set_xlabel("max source age [s]"),ax.set_ylabel("range RMSE [m]")))
    fig("per_anchor_residual_distribution.png",lambda ax:([ax.hist([split_values(x["signed_residuals_m"])[split_values(x["responder_ids"],int).index(a)] for x in raw if a in split_values(x["responder_ids"],int)],bins=50,alpha=.35,label=str(a)) for a in sorted({a for x in raw for a in split_values(x["responder_ids"],int)})],ax.legend()))
    fig("subset_consensus_dispersion.png",lambda ax:(ax.hist([x["subset_dispersion_max_m"] for x in raw if math.isfinite(x["subset_dispersion_max_m"])],bins=60),ax.set_xlabel("maximum subset dispersion [m]")))
    fig("uwb_jump_speed_before_after.png",lambda ax:(ax.hist([x["temporal_speed_mps"] for x in strict if math.isfinite(x["temporal_speed_mps"])],bins=60),ax.set_xlabel("strict causal candidate speed [m/s]")))
    fig("vins_and_quality_gated_uwb_alignment.png",lambda ax:(ax.scatter([x["candidate_x"] for x in strict if x["accepted"]],[x["candidate_y"] for x in strict if x["accepted"]],s=3,label="strict accepted UWB"),ax.legend(),ax.set_aspect("equal")))
    fig("transform_parameters_vs_window_time.png",lambda ax:([ax.plot([x["start_stamp_ns"]*1e-9 for x in sliding if x.get("converged") and x["scheme"]==s and x["model"]=="Sim2"],[x["scale_map_per_vins"] for x in sliding if x.get("converged") and x["scheme"]==s and x["model"]=="Sim2"],label=s) for s in ("ungated_huber","strict_causal_quality_gate")],ax.legend(),ax.set_ylabel("Sim(2) scale")))
    fig("alignment_residual_before_after.png",lambda ax:(ax.bar([x["scheme"] for x in schemes],[x["accepted_residual_rmse"] for x in schemes]),ax.tick_params(axis="x",rotation=70)))
    fig("held_out_stop_error_comparison.png",lambda ax:(ax.bar(range(len(stop_rows)),[x["rmse"] for x in stop_rows]),ax.set_ylabel("S13-S16 RMSE [m]")))


def main(argv=None):
    args=parser().parse_args(argv)
    paths={"trajectory":args.trajectory,"uwb":args.uwb,"stops":args.stops,"controls":args.controls,
           "anchors":args.anchors,"current_d_summary":args.current_d_summary,"baseline_tool":BASE_TOOL}
    for name,path in paths.items():
        if not path.is_file(): raise FileNotFoundError(f"{name}: {path}")
    if args.output_dir.exists() and not args.overwrite: raise FileExistsError(args.output_dir)
    anchor_yaml,anchors,lever=BASE.load_anchors(args.anchors)
    trajectory,columns=BASE.load_trajectory(args.trajectory)
    measurements=BASE.load_uwb(args.uwb,anchors)
    baseline,attempts,successes,responder_use=BASE.build_uwb_trajectory(trajectory,measurements,anchors,args.tag_height_m,args.max_age_s)
    decisions,subsets,heldout=quality_decisions(baseline,anchors,args.tag_height_m,args)
    prefix,sliding=fit_quality_alignments(decisions,trajectory,lever)
    # Evaluation truth is intentionally unavailable until all decisions and transforms are frozen.
    stops=BASE.load_stops(args.stops); control_yaml,groups=BASE.load_controls(args.controls,lever)
    observations=BASE.stop_observations(trajectory,stops,groups,lever)
    stop_rows=[]
    for fit in prefix:
        if not fit.get("converged"): continue
        rows=BASE.evaluate_fit(fit,trajectory,observations,lever)
        values=[x["error_m"] for x in rows if 13<=int(x["segment_id"])<=16]
        if values:
            stop_rows.append({"scope":"S13_S16_combined","segment_id":"",
                              "scheme":fit["scheme"],"fit_label":fit["fit_label"],"model":fit["model"],**metric_rows(values)})
            for segment in range(13,17):
                segment_values=[x["error_m"] for x in rows if int(x["segment_id"])==segment]
                stop_rows.append({"scope":"per_segment","segment_id":segment,
                                  "scheme":fit["scheme"],"fit_label":fit["fit_label"],"model":fit["model"],
                                  **metric_rows(segment_values)})
    closure=[]
    by_segment=observations
    for a,b,label in ((7,13,"S7_S13"),(12,16,"S12_S16")):
        closure.append({"pair":label,"raw_vins_tag_closure_m":float(np.linalg.norm(by_segment[a]["tag_mean"]-by_segment[b]["tag_mean"]))})
    schemes=summarize_schemes(decisions); sensitivities=quality_sensitivities(decisions)
    per_anchor,combinations=diagnostics(decisions,anchors)
    manifest=[{"name":name,"path":str(path.resolve()),"size_bytes":path.stat().st_size,"sha256":BASE.sha256(path)} for name,path in paths.items()]
    write_outputs(args.output_dir,manifest,baseline,decisions,subsets,heldout,schemes,sensitivities,
                  per_anchor,combinations,prefix,sliding,stop_rows,closure,args,args.overwrite)
    print("output_dir",args.output_dir)
    print("baseline attempts/success/distinct",len(baseline),sum(x["huber_converged"] for x in baseline),len({x["source_combination"] for x in baseline}))
    for row in schemes: print("SCHEME",row)
    for row in stop_rows: print("HELD_OUT",row)


if __name__ == "__main__":
    main()
