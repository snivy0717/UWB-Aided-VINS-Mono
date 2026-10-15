#!/usr/bin/env python3
"""Diagnose and calibrate aligned UWB ranges using known stationary tag points.

S6--S12 are the only calibration/development observations.  S13--S16 are
loaded only after the models are frozen and are used solely for evaluation.
The stop controls are UWB-tag ground projections, so the horizontal lever arm
is deliberately not applied when computing their theoretical ranges.
"""
import argparse
import csv
import hashlib
import importlib.util
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import pearsonr, spearmanr
import yaml

HERE = Path(__file__).resolve().parent
UWB_FIELDS = ("phone_timestamp_ns", "phone_timestamp_s", "host_timestamp_s",
              "embedded_timestamp_ms", "embedded_unwrapped_ms", "responder_id",
              "range_status", "precision_range_m", "precision_range_error_m",
              "noise", "vpeak", "snr_db")
STOP_FIELDS = ("segment_id", "start_idx", "end_idx", "sample_count", "duration_s",
               "center_idx", "start_timestamp", "center_timestamp", "end_timestamp",
               "start_time_from_trajectory_s", "center_time_from_trajectory_s",
               "end_time_from_trajectory_s", "mean_x", "mean_y", "mean_z",
               "std_x", "std_y", "std_z")
DEVELOPMENT = tuple(range(6, 13))
EVALUATION = tuple(range(13, 17))
ANCHOR_IDS = (101, 103, 104, 105, 106, 107)
INTERVALS = ("full", "trim_1s", "trim_2s", "central_80pct")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--uwb", required=True, type=Path)
    p.add_argument("--stops", required=True, type=Path)
    p.add_argument("--controls", required=True, type=Path)
    p.add_argument("--anchors", required=True, type=Path)
    p.add_argument("--trajectory", required=True, type=Path)
    p.add_argument("--quality-v2", required=True, type=Path)
    p.add_argument("--alignment-script", required=True, type=Path)
    p.add_argument("--tag-height-m", required=True, type=float)
    p.add_argument("--max-age-s", type=float, default=0.24)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--overwrite", action="store_true")
    return p


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_csv_exact(path, fields):
    with path.open(newline="") as f:
        r = csv.DictReader(f)
        if tuple(r.fieldnames or ()) != tuple(fields):
            raise ValueError(f"{path}: header mismatch: {r.fieldnames}")
        return list(r)


def validate_non_overlapping_stop_intervals(intervals):
    ordered=sorted(intervals)
    for left,right in zip(ordered,ordered[1:]):
        if left[1]>=right[0]:raise ValueError(f"overlapping stop intervals: S{left[2]} and S{right[2]}")
    return ordered


def causal_latest_per_anchor(histories,target_ns,max_age_s):
    selected=[]
    for responder in sorted(histories):
        past=[x for x in histories[responder] if int(x["stamp_ns"])<=target_ns]
        if not past:continue
        source=max(past,key=lambda x:int(x["stamp_ns"]));age=(target_ns-int(source["stamp_ns"]))*1e-9
        if 0<=age<=max_age_s:selected.append(dict(source,age_s=age))
    return selected


def load_inputs(args):
    for value in (args.uwb, args.stops, args.controls, args.anchors,
                  args.trajectory, args.quality_v2, args.alignment_script):
        if not value.is_file():
            raise FileNotFoundError(value)
    if not math.isfinite(args.tag_height_m):
        raise ValueError("tag-height-m must be finite")
    uwb = load_csv_exact(args.uwb, UWB_FIELDS)
    stops_raw = load_csv_exact(args.stops, STOP_FIELDS)
    stops = {int(x["segment_id"]): x for x in stops_raw}
    controls = yaml.safe_load(args.controls.read_text())
    anchors_yaml = yaml.safe_load(args.anchors.read_text())
    if controls.get("point_definition") != "uwb_tag_antenna_ground_projection":
        raise ValueError("controls must define the UWB tag antenna ground projection")
    groups = {}
    for g in controls.get("control_groups", []):
        for segment in g["segment_ids"]:
            groups[int(segment)] = {"group_id": g["group_id"],
                                    "map_xy": np.asarray(g["map_xy_m"], float)}
    if set(DEVELOPMENT + EVALUATION) - set(groups):
        raise ValueError("controls do not cover S6--S16")
    anchors = {int(k): np.asarray(v, float) for k, v in anchors_yaml.get("anchors", {}).items()}
    if tuple(sorted(anchors)) != ANCHOR_IDS:
        raise ValueError(f"unexpected anchors: {sorted(anchors)}")
    intervals = validate_non_overlapping_stop_intervals(
        (int(stops[s]["start_timestamp"]), int(stops[s]["end_timestamp"]), s)
        for s in DEVELOPMENT + EVALUATION)
    return uwb, stops, controls, groups, anchors_yaml, anchors


def theoretical_range(stop_xy, anchor_xyz, tag_z):
    """Distance from tag ground-projection+height; no lever is applied here."""
    delta_xy = np.asarray(stop_xy, float) - np.asarray(anchor_xyz[:2], float)
    return math.sqrt(float(delta_xy @ delta_xy) + (float(tag_z)-float(anchor_xyz[2]))**2)


def interval_bounds(start, end, variant):
    if variant == "full": return start, end
    if variant == "trim_1s": return start + 1_000_000_000, end - 1_000_000_000
    if variant == "trim_2s": return start + 2_000_000_000, end - 2_000_000_000
    if variant == "central_80pct":
        margin = int(round((end-start)*0.1)); return start+margin, end-margin
    raise ValueError(variant)


def extract_stop_measurements(uwb, stops, groups, anchors, tag_z):
    rows = []
    ordered = sorted((int(stops[s]["start_timestamp"]), int(stops[s]["end_timestamp"]), s)
                     for s in DEVELOPMENT + EVALUATION)
    for source_row, raw in enumerate(uwb, 2):
        stamp = int(raw["phone_timestamp_ns"])
        matches = [item for item in ordered if item[0] <= stamp <= item[1]]
        if len(matches) > 1:
            raise ValueError(f"UWB row {source_row} belongs to overlapping stops")
        if not matches: continue
        start, end, segment = matches[0]
        responder = int(raw["responder_id"])
        if responder not in anchors: continue
        measured = float(raw["precision_range_m"])
        expected = theoretical_range(groups[segment]["map_xy"], anchors[responder], tag_z)
        for variant in INTERVALS:
            lo, hi = interval_bounds(start, end, variant)
            if lo <= stamp <= hi:
                rows.append({
                    "source_csv_row": source_row, "segment_id": segment,
                    "control_group_id": groups[segment]["group_id"],
                    "development_or_evaluation": "development" if segment in DEVELOPMENT else "evaluation",
                    "stop_start_timestamp_ns": start, "stop_end_timestamp_ns": end,
                    "uwb_timestamp_ns": stamp,
                    "time_from_stop_start_s": (stamp-start)*1e-9,
                    "time_to_stop_end_s": (end-stamp)*1e-9,
                    "responder_id": responder, "range_status": int(raw["range_status"]),
                    "measured_range_m": measured, "expected_range_m": expected,
                    "signed_error_m": measured-expected,
                    "absolute_error_m": abs(measured-expected),
                    "precision_range_error_m": float(raw["precision_range_error_m"]),
                    "noise": int(raw["noise"]), "vpeak": int(raw["vpeak"]),
                    "snr_db": float(raw["snr_db"]),
                    "embedded_timestamp_ms": int(raw["embedded_timestamp_ms"]),
                    "embedded_unwrapped_ms": int(raw["embedded_unwrapped_ms"]),
                    "host_timestamp_s": float(raw["host_timestamp_s"]),
                    "stop_map_x_m": float(groups[segment]["map_xy"][0]),
                    "stop_map_y_m": float(groups[segment]["map_xy"][1]),
                    "tag_z_m": tag_z, "anchor_x_m": float(anchors[responder][0]),
                    "anchor_y_m": float(anchors[responder][1]),
                    "anchor_z_m": float(anchors[responder][2]), "interval_variant": variant})
    return rows


def valid_full(rows):
    return [x for x in rows if x["interval_variant"] == "full" and x["range_status"] == 0
            and math.isfinite(x["measured_range_m"]) and x["measured_range_m"] > 0]


def metrics(values, signed=True):
    a = np.asarray(list(values), float)
    if not len(a):
        result = {k: math.nan for k in ("mean_signed_error_m", "median_signed_error_m",
                "signed_error_mad_m", "std_m", "rmse_m", "median_absolute_error_m",
                "p90_absolute_error_m", "p95_absolute_error_m", "p99_absolute_error_m",
                "maximum_absolute_error_m", "positive_fraction", "negative_fraction",
                "abs_gt_0_5_count", "abs_gt_1_count", "abs_gt_2_count", "abs_gt_5_count")}
        result["count"] = 0
        return result
    aa = np.abs(a); med = float(np.median(a))
    return {"count": len(a), "mean_signed_error_m": float(np.mean(a)),
            "median_signed_error_m": med, "signed_error_mad_m": float(np.median(np.abs(a-med))),
            "std_m": float(np.std(a)), "rmse_m": float(np.sqrt(np.mean(a*a))),
            "median_absolute_error_m": float(np.median(aa)),
            "p90_absolute_error_m": float(np.quantile(aa, .9)),
            "p95_absolute_error_m": float(np.quantile(aa, .95)),
            "p99_absolute_error_m": float(np.quantile(aa, .99)),
            "maximum_absolute_error_m": float(np.max(aa)),
            "positive_fraction": float(np.mean(a > 0)), "negative_fraction": float(np.mean(a < 0)),
            "abs_gt_0_5_count": int(np.sum(aa > .5)), "abs_gt_1_count": int(np.sum(aa > 1)),
            "abs_gt_2_count": int(np.sum(aa > 2)), "abs_gt_5_count": int(np.sum(aa > 5))}


def grouped_statistics(rows, keys):
    groups = defaultdict(list)
    for row in rows: groups[tuple(row[k] for k in keys)].append(row["signed_error_m"])
    return [{**dict(zip(keys, key)), **metrics(values)} for key, values in sorted(groups.items())]


def fit_models(dev_rows):
    params = []
    models = {}
    for anchor in ANCHOR_IDS:
        rows = [x for x in dev_rows if x["responder_id"] == anchor]
        centers = []
        for stop in DEVELOPMENT:
            local = [x for x in rows if x["segment_id"] == stop]
            if local:
                centers.append((stop, float(np.median([x["measured_range_m"] for x in local])),
                                float(np.median([x["signed_error_m"] for x in local]))))
        bias = float(np.median([x[2] for x in centers])) if centers else math.nan
        x = np.asarray([[1., c[1]] for c in centers]); y = np.asarray([c[2] for c in centers])
        rank = int(np.linalg.matrix_rank(x)) if len(x) else 0
        if len(centers) >= 2 and rank == 2:
            intercept, slope = np.linalg.lstsq(x, y, rcond=None)[0]; linear_valid = True; reason = ""
        else:
            intercept = slope = math.nan; linear_valid = False; reason = "insufficient_stops_or_rank"
        models[anchor] = {"bias_m": bias, "intercept_m": float(intercept), "slope": float(slope),
                          "linear_valid": linear_valid, "minimum_measured_range_m": min((c[1] for c in centers), default=math.nan),
                          "maximum_measured_range_m": max((c[1] for c in centers), default=math.nan)}
        params += [
            {"responder_id": anchor, "model": "constant_bias", "valid": int(math.isfinite(bias)),
             "bias_m": bias, "intercept_m": bias, "slope": 0., "development_stop_count": len(centers),
             "design_rank": 1 if centers else 0, "failure_reason": "" if centers else "no_development_data"},
            {"responder_id": anchor, "model": "measured_range_linear", "valid": int(linear_valid),
             "bias_m": "", "intercept_m": intercept, "slope": slope,
             "development_stop_count": len(centers), "design_rank": rank, "failure_reason": reason}]
    return models, params


def correction(row, model, kind):
    if kind == "raw": return row["measured_range_m"]
    if kind == "constant_bias": return row["measured_range_m"] - model["bias_m"]
    if kind == "measured_range_linear" and model["linear_valid"]:
        return row["measured_range_m"] - (model["intercept_m"] + model["slope"]*row["measured_range_m"])
    return math.nan


def evaluate_models(rows, models, scope):
    out = []
    for model_name in ("raw", "constant_bias", "measured_range_linear"):
        groups = defaultdict(list)
        for row in rows:
            corrected = correction(row, models[row["responder_id"]], model_name)
            if math.isfinite(corrected):
                groups[(row["responder_id"], row["segment_id"])].append(corrected-row["expected_range_m"])
                out.append({"scope": scope, "level": "measurement", "model": model_name,
                            "responder_id": row["responder_id"], "segment_id": row["segment_id"],
                            "corrected_range_m": corrected, "corrected_signed_error_m": corrected-row["expected_range_m"]})
        for key, vals in sorted(groups.items()):
            out.append({"scope": scope, "level": "anchor_stop_summary", "model": model_name,
                        "responder_id": key[0], "segment_id": key[1], **metrics(vals)})
        vals = [x["corrected_signed_error_m"] for x in out if x.get("scope") == scope and x.get("level") == "measurement" and x["model"] == model_name]
        out.append({"scope": scope, "level": "overall_summary", "model": model_name,
                    "responder_id": "all", "segment_id": "all", **metrics(vals)})
    return out


def loso(dev_rows):
    output = []
    for held in DEVELOPMENT:
        train = [x for x in dev_rows if x["segment_id"] != held]
        test = [x for x in dev_rows if x["segment_id"] == held]
        models, _ = fit_models(train)
        rows = evaluate_models(test, models, f"held_out_S{held}")
        output.extend(x for x in rows if x["level"] != "measurement")
    return output


def correlations(rows):
    output = []
    fields = ("expected_range_m", "measured_range_m", "precision_range_error_m", "noise", "vpeak", "snr_db")
    for anchor in ANCHOR_IDS:
        subset = [x for x in rows if x["responder_id"] == anchor]
        for field in fields:
            for outcome in ("signed_error_m", "absolute_error_m"):
                x = np.asarray([r[field] for r in subset], float); y = np.asarray([r[outcome] for r in subset], float)
                valid = np.isfinite(x) & np.isfinite(y)
                if valid.sum() >= 3 and np.ptp(x[valid]) > 0:
                    pr, pp = pearsonr(x[valid], y[valid]); sr, sp = spearmanr(x[valid], y[valid])
                else: pr = pp = sr = sp = math.nan
                output.append({"row_type":"correlation","responder_id": anchor, "field": field,
                               "outcome":outcome,"count": int(valid.sum()),
                               "pearson_r": pr, "pearson_p": pp, "spearman_rho": sr, "spearman_p": sp})
        expected=np.asarray([r["expected_range_m"] for r in subset],float)
        if len(expected):
            edges=np.unique(np.quantile(expected,[0,.25,.5,.75,1.]))
            for lo,hi in zip(edges,edges[1:]):
                local=[r for r in subset if lo<=r["expected_range_m"]<hi or (hi==edges[-1] and r["expected_range_m"]==hi)]
                output.append({"row_type":"expected_range_quartile","responder_id":anchor,"field":"expected_range_m",
                               "bin_lower":lo,"bin_upper":hi,**metrics(r["signed_error_m"] for r in local)})
    return output


def outlier_runs(rows, threshold=2.0):
    output = []
    for anchor in ANCHOR_IDS:
        local = sorted([x for x in rows if x["responder_id"] == anchor], key=lambda x: x["uwb_timestamp_ns"])
        run = []
        for row in local + [None]:
            if row is not None and abs(row["signed_error_m"]) > threshold:
                if run and row["uwb_timestamp_ns"]-run[-1]["uwb_timestamp_ns"] > 500_000_000:
                    output.append(run); run = []
                run.append(row)
            elif run:
                output.append(run); run = []
    return [{"responder_id": run[0]["responder_id"], "threshold_m": threshold,
             "start_timestamp_ns": run[0]["uwb_timestamp_ns"], "end_timestamp_ns": run[-1]["uwb_timestamp_ns"],
             "duration_s": (run[-1]["uwb_timestamp_ns"]-run[0]["uwb_timestamp_ns"])*1e-9,
             "count": len(run), "maximum_abs_error_m": max(x["absolute_error_m"] for x in run)} for run in output]


def anchor_diagnostics(dev_rows, held_rows, anchors, tag_z):
    output = []
    for anchor in ANCHOR_IDS:
        centers = []
        for stop in DEVELOPMENT:
            local = [x for x in dev_rows if x["responder_id"] == anchor and x["segment_id"] == stop]
            if local: centers.append((np.asarray([local[0]["stop_map_x_m"], local[0]["stop_map_y_m"]]),
                                      float(np.median([x["measured_range_m"] for x in local])), stop))
        for mode in ("fixed_xy_bias", "fit_xy_no_bias", "fit_xy_bias"):
            original = anchors[anchor][:2]
            if not centers:
                output.append({"responder_id":anchor,"mode":mode,"success":0,"reliably_identified":0,
                               "fitted_x_m":math.nan,"fitted_y_m":math.nan,"yaml_x_m":original[0],"yaml_y_m":original[1],
                               "displacement_m":math.nan,"bias_m":math.nan,"jacobian_rank":0,
                               "parameter_count":1 if mode=="fixed_xy_bias" else (2 if mode=="fit_xy_no_bias" else 3),
                               "singular_values":"","condition":math.inf,"development_rmse_m":math.nan,
                               "heldout_rmse_m":math.nan,"failure_reason":"no_development_data"})
                continue
            if mode == "fixed_xy_bias":
                bias = float(np.median([m-theoretical_range(xy, anchors[anchor], tag_z) for xy,m,_ in centers])); xy=original.copy(); success=True; jac=np.ones((len(centers),1))
            else:
                initial = original if mode == "fit_xy_no_bias" else np.r_[original, 0.]
                def fun(p):
                    point = p[:2]; bias = 0. if mode == "fit_xy_no_bias" else p[2]
                    return np.asarray([math.sqrt(float(np.sum((xy-point)**2))+(tag_z-anchors[anchor][2])**2)+bias-m for xy,m,_ in centers])
                result = least_squares(fun, initial, loss="linear", max_nfev=1000)
                xy=result.x[:2]; bias=0. if mode == "fit_xy_no_bias" else float(result.x[2]); success=result.success and np.all(np.isfinite(result.x));jac=result.jac
            sv=np.linalg.svd(jac,compute_uv=False); rank=int(np.linalg.matrix_rank(jac)); cond=math.inf if not len(sv) or sv[-1]<=1e-12 else float(sv[0]/sv[-1])
            dev_err=[math.sqrt(float(np.sum((xy-sxy)**2))+(tag_z-anchors[anchor][2])**2)+bias-m for sxy,m,_ in centers]
            loso_err=[]
            for held_index,(held_xy,held_m,_) in enumerate(centers):
                train=[x for i,x in enumerate(centers) if i!=held_index]
                if not train:continue
                if mode=="fixed_xy_bias":
                    lxy=original;lbiased=float(np.median([m-theoretical_range(sxy,anchors[anchor],tag_z) for sxy,m,_ in train]))
                else:
                    init=original if mode=="fit_xy_no_bias" else np.r_[original,0.]
                    def lfun(p):
                        point=p[:2];bb=0. if mode=="fit_xy_no_bias" else p[2]
                        return np.asarray([math.sqrt(float(np.sum((sxy-point)**2))+(tag_z-anchors[anchor][2])**2)+bb-m for sxy,m,_ in train])
                    lr=least_squares(lfun,init,loss="linear",max_nfev=1000);lxy=lr.x[:2];lbiased=0. if mode=="fit_xy_no_bias" else float(lr.x[2])
                loso_err.append(math.sqrt(float(np.sum((held_xy-lxy)**2))+(tag_z-anchors[anchor][2])**2)+lbiased-held_m)
            held_err=[]
            for row in held_rows:
                if row["responder_id"]==anchor:
                    held_err.append(math.sqrt((row["stop_map_x_m"]-xy[0])**2+(row["stop_map_y_m"]-xy[1])**2+(tag_z-anchors[anchor][2])**2)+bias-row["measured_range_m"])
            reliable=int(success and rank==jac.shape[1] and math.isfinite(cond) and cond<1e6)
            output.append({"responder_id":anchor,"mode":mode,"success":int(success),"reliably_identified":reliable,
                           "fitted_x_m":xy[0],"fitted_y_m":xy[1],"yaml_x_m":original[0],"yaml_y_m":original[1],
                           "displacement_m":float(np.linalg.norm(xy-original)),"bias_m":bias,"jacobian_rank":rank,
                           "parameter_count":jac.shape[1],"singular_values":";".join(map(str,sv)),"condition":cond,
                           "development_rmse_m":float(np.sqrt(np.mean(np.square(dev_err)))) if dev_err else math.nan,
                           "development_loso_rmse_m":float(np.sqrt(np.mean(np.square(loso_err)))) if loso_err else math.nan,
                           "heldout_rmse_m":float(np.sqrt(np.mean(np.square(held_err)))) if held_err else math.nan})
    return output


def timestamp_diagnostics(uwb):
    output=[]
    def sequence(name, values):
        a=np.asarray(values,float); d=np.diff(a)
        output.append({"scope":name,"count":len(a),"duplicate_count":int(np.sum(d==0)),"out_of_order_count":int(np.sum(d<0)),
                       "interval_median":float(np.median(d)) if len(d) else math.nan,"interval_p95":float(np.quantile(d,.95)) if len(d) else math.nan,"interval_maximum":float(np.max(d)) if len(d) else math.nan})
    phone=np.asarray([int(x["phone_timestamp_ns"])*1e-9 for x in uwb]);embedded=np.asarray([int(x["embedded_unwrapped_ms"])*1e-3 for x in uwb]);host=np.asarray([float(x["host_timestamp_s"]) for x in uwb])
    sequence("phone_global_s",phone);sequence("embedded_global_s",embedded)
    for anchor in ANCHOR_IDS:
        vals=[int(x["phone_timestamp_ns"])*1e-9 for x in uwb if int(x["responder_id"])==anchor];sequence(f"phone_anchor_{anchor}_s",vals)
    def regression(name,x,y):
        design=np.c_[np.ones(len(x)),x-x[0]];coef=np.linalg.lstsq(design,y-y[0],rcond=None)[0];res=(y-y[0])-design@coef
        output.append({"scope":name,"count":len(x),"intercept_relative_s":coef[0],"slope":coef[1],"residual_rmse_s":float(np.sqrt(np.mean(res**2))),"residual_max_abs_s":float(np.max(np.abs(res)))})
    for label,sl in (("full",slice(None)),("first_half",slice(0,len(phone)//2)),("second_half",slice(len(phone)//2,None))):
        regression(f"phone_from_embedded_{label}",embedded[sl],phone[sl]);regression(f"host_from_embedded_{label}",embedded[sl],host[sl])
    return output


def import_module(path, name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def source_spread_and_quality(args, raw_measurements, corrected_measurements, anchors, lever):
    v2=import_module(args.quality_v2,"quality_v2_for_range_diagnosis");base=v2.BASE
    trajectory,_=base.load_trajectory(args.trajectory)
    result={}; spread=[]; comparison=[]; prefixes=[]; sliding=[]; held=[]
    class A: pass
    qa=A();
    for key,value in {"max_age_s":args.max_age_s,"validation_residual_m":2.,"max_range_residual_m":2.,"max_condition":100.,"max_subset_dispersion_m":2.,"max_speed_mps":3.,"max_innovation_m":3.,"reacquisition_gap_s":1.}.items():setattr(qa,key,value)
    for label,measurements in (("raw",raw_measurements),("constant_bias_corrected",corrected_measurements)):
        baseline,*_=base.build_uwb_trajectory(trajectory,measurements,anchors,args.tag_height_m,args.max_age_s)
        evidence,_,_=v2.prepare_evidence(baseline,anchors,args.tag_height_m,2.,args.max_age_s)
        decisions,_=v2.decide_all(evidence,qa);accepted=v2.accepted_records(decisions,"corrected_safe_reacquisition_2")
        pf,sl=v2.align_all(decisions,trajectory,lever)
        pf=[dict(x,range_input=label) for x in pf if x["rule_version"]=="corrected_safe_reacquisition_2"]
        sl=[dict(x,range_input=label) for x in sl if x["rule_version"]=="corrected_safe_reacquisition_2"]
        prefixes+=pf;sliding+=sl
        for b in baseline:
            ages=[float(x) for x in str(b["source_ages_s"]).split(";")]; stamps=[int(x) for x in str(b["source_timestamps_ns"]).split(";")]
            spread.append({"range_input":label,"target_timestamp_ns":b["target_timestamp_ns"],"anchor_count":b["anchor_count"],
                           "source_time_spread_s":(max(stamps)-min(stamps))*1e-9,"maximum_source_age_s":max(ages),
                           "uwb_position_residual_rmse_m":b["huber_rmse_m"]})
        ac=[x for x in decisions if x["rule_version"]=="corrected_safe_reacquisition_2"]
        comparison.append({"range_input":label,"position_attempt_count":len(baseline),"accepted_count":sum(int(x["accepted"]) for x in ac),
                           "accepted_fraction":sum(int(x["accepted"]) for x in ac)/len(ac) if ac else 0,
                           "first_accepted_stamp_ns":min((int(x["target_timestamp_ns"]) for x in ac if x["accepted"]),default=""),
                           "last_accepted_stamp_ns":max((int(x["target_timestamp_ns"]) for x in ac if x["accepted"]),default="")})
        result[label]=(baseline,decisions,accepted,trajectory)
    stops=base.load_stops(args.stops);_,groups=base.load_controls(args.controls,lever);observations=base.stop_observations(trajectory,stops,groups,lever)
    for fit in prefixes:
        if fit.get("converged") and fit["fit_label"] in {"prefix_30s","prefix_60s","prefix_120s","prefix_180s"}:
            for row in base.evaluate_fit(fit,trajectory,observations,lever):
                if int(row["segment_id"]) in EVALUATION:held.append({"range_input":fit["range_input"],**row})
    return comparison,prefixes,sliding,held,spread,result


def raw_source_spread_statistics(args, anchors):
    """Run only the established causal association and summarize source skew."""
    v2=import_module(args.quality_v2,"quality_v2_spread_only");base=v2.BASE
    trajectory,_=base.load_trajectory(args.trajectory);measurements=base.load_uwb(args.uwb,anchors)
    baseline,*_=base.build_uwb_trajectory(trajectory,measurements,anchors,args.tag_height_m,args.max_age_s)
    records=[];previous=None
    for row in baseline:
        stamps=np.asarray([int(x) for x in row["source_timestamps_ns"].split(";")],dtype=np.int64)
        point=np.asarray([float(row["huber_x"]),float(row["huber_y"])]);jump=math.nan if previous is None else float(np.linalg.norm(point-previous));previous=point
        records.append({"row_type":"measurement","anchor_count":int(row["anchor_count"]),
                        "target_timestamp_ns":int(row["target_timestamp_ns"]),
                        "source_time_spread_s":float((stamps.max()-stamps.min())*1e-9),
                        "uwb_position_residual_rmse_m":float(row["huber_rmse_m"]),"uwb_position_jump_m":jump})
    output=list(records)
    for count in (3,4,5,6):
        local=[x for x in records if x["anchor_count"]==count];values=np.asarray([x["source_time_spread_s"] for x in local])
        output.append({"row_type":"anchor_count_summary","anchor_count":count,"count":len(local),
                       "median_source_time_spread_s":float(np.median(values)) if len(values) else math.nan,
                       "p90_source_time_spread_s":float(np.quantile(values,.9)) if len(values) else math.nan,
                       "p95_source_time_spread_s":float(np.quantile(values,.95)) if len(values) else math.nan,
                       "maximum_source_time_spread_s":float(np.max(values)) if len(values) else math.nan})
    for outcome in ("uwb_position_residual_rmse_m","uwb_position_jump_m"):
        local=[x for x in records if math.isfinite(x[outcome])];a=np.asarray([x["source_time_spread_s"] for x in local]);b=np.asarray([x[outcome] for x in local])
        pr,pp=pearsonr(a,b) if len(a)>=3 and np.ptp(a)>0 else (math.nan,math.nan);sr,sp=spearmanr(a,b) if len(a)>=3 and np.ptp(a)>0 else (math.nan,math.nan)
        output.append({"row_type":"correlation","outcome":outcome,"count":len(local),"pearson_r":pr,"pearson_p":pp,"spearman_rho":sr,"spearman_p":sp})
    return output,baseline


def make_corrected_csv(uwb, models, path):
    fields=list(UWB_FIELDS)+["constant_bias_m","corrected_precision_range_m","correction_model","model_source","in_model_applicability_range"]
    rows=[]
    for raw in uwb:
        anchor=int(raw["responder_id"]);m=models.get(anchor);measured=float(raw["precision_range_m"])
        bias=m["bias_m"] if m and math.isfinite(m["bias_m"]) else 0.; corrected=measured-bias
        inside=int(bool(m) and m["minimum_measured_range_m"]<=measured<=m["maximum_measured_range_m"])
        rows.append({**raw,"constant_bias_m":bias,"corrected_precision_range_m":corrected,"correction_model":"per_anchor_constant_bias",
                     "model_source":"S6-S12 equal-stop-median","in_model_applicability_range":inside})
    write_csv(path,rows,fields)
    return rows


def plot_scatter(path, rows, x, y, group="responder_id", xlabel=None, ylabel=None):
    fig,ax=plt.subplots(figsize=(10,6))
    for key in sorted(set(r[group] for r in rows),key=str):
        local=[r for r in rows if r[group]==key];ax.scatter([r[x] for r in local],[r[y] for r in local],s=7,alpha=.5,label=str(key))
    ax.set_xlabel(xlabel or x);ax.set_ylabel(ylabel or y);ax.grid(True);ax.legend(ncol=3);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def write_csv(path, rows, fields=None):
    rows=list(rows)
    if fields is None:
        fields=[]
        for row in rows:
            for key in row:
                if key not in fields:fields.append(key)
        if not fields:fields=["status"]
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows or [{"status":"not_applicable"}])


def yaml_plain(value):
    if isinstance(value,dict):return {str(k):yaml_plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [yaml_plain(x) for x in value]
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,float) and not math.isfinite(value):return str(value)
    return value


def main(argv=None):
    args=parser().parse_args(argv)
    if args.output_dir.exists() and not args.overwrite:raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    uwb,stops,controls,groups,anchors_yaml,anchors=load_inputs(args)
    lever=np.asarray(anchors_yaml["P_UWB_IMU"],float)
    manifest=[]
    for name in ("uwb","stops","controls","anchors","trajectory","quality_v2","alignment_script"):
        p=getattr(args,name);manifest.append({"name":name,"path":str(p.resolve()),"size_bytes":p.stat().st_size,"sha256":sha256(p)})
    write_csv(args.output_dir/"input_manifest.csv",manifest)
    extracted=extract_stop_measurements(uwb,stops,groups,anchors,args.tag_height_m);write_csv(args.output_dir/"uwb_stop_measurements.csv",extracted)
    valid=valid_full(extracted);dev=[x for x in valid if x["segment_id"] in DEVELOPMENT];held=[x for x in valid if x["segment_id"] in EVALUATION]
    boundary=[]
    for variant in INTERVALS:
        local=[x for x in extracted if x["interval_variant"]==variant and x["range_status"]==0]
        for anchor in ANCHOR_IDS:boundary.append({"interval_variant":variant,"responder_id":anchor,**metrics(x["signed_error_m"] for x in local if x["responder_id"]==anchor)})
    write_csv(args.output_dir/"interval_boundary_sensitivity.csv",boundary)
    anchor_stats=[]
    for scope,local in (("all_stops",valid),("development_S6_S12",dev),("evaluation_S13_S16",held)):
        anchor_stats += [dict(x,scope=scope) for x in grouped_statistics(local,["responder_id"])]
    anchor_stats.append({"responder_id":"all","scope":"all_stops",**metrics(x["signed_error_m"] for x in valid)})
    stop_stats=grouped_statistics(valid,["segment_id"]);anchor_stop_stats=grouped_statistics(valid,["responder_id","segment_id"])
    write_csv(args.output_dir/"per_anchor_statistics.csv",anchor_stats);write_csv(args.output_dir/"per_stop_statistics.csv",stop_stats);write_csv(args.output_dir/"per_anchor_stop_statistics.csv",anchor_stop_stats)
    models,params=fit_models(dev);write_csv(args.output_dir/"development_calibration_parameters.csv",params)
    loso_rows=loso(dev);write_csv(args.output_dir/"development_loso_results.csv",loso_rows)
    held_eval=evaluate_models(held,models,"S13_S16");write_csv(args.output_dir/"held_out_range_evaluation.csv",held_eval)
    repeated=[]
    for a,b,label in ((7,13,"S7_S13"),(12,16,"S12_S16")):
        for anchor in ANCHOR_IDS:
            for stop in (a,b):
                local=[x for x in valid if x["segment_id"]==stop and x["responder_id"]==anchor]
                repeated.append({"pair":label,"segment_id":stop,"responder_id":anchor,**metrics(x["signed_error_m"] for x in local)})
    write_csv(args.output_dir/"repeated_location_range_comparison.csv",repeated)
    anchor_diag=anchor_diagnostics(dev,held,anchors,args.tag_height_m);write_csv(args.output_dir/"anchor_position_diagnostics.csv",anchor_diag)
    time_diag=timestamp_diagnostics(uwb);write_csv(args.output_dir/"timestamp_diagnostics.csv",time_diag)
    corr=correlations(valid);write_csv(args.output_dir/"quality_field_correlations.csv",corr)
    runs=outlier_runs(valid);write_csv(args.output_dir/"outlier_runs.csv",runs)
    corrected_path=args.output_dir/"test3_uwb_phone_aligned_constant_bias_corrected.csv";corrected_rows=make_corrected_csv(uwb,models,corrected_path)
    write_csv(args.output_dir/"corrected_uwb_manifest.csv",[{"path":str(corrected_path),"size_bytes":corrected_path.stat().st_size,"sha256":sha256(corrected_path),"row_count":len(corrected_rows),"source_sha256":sha256(args.uwb)}])
    # Eligibility is fixed before held-out truth is consulted for model selection.
    loso_raw=[x for x in loso_rows if x.get("level")=="overall_summary" and x["model"]=="raw"]
    loso_const=[x for x in loso_rows if x.get("level")=="overall_summary" and x["model"]=="constant_bias"]
    improved_stops=sum(c.get("rmse_m",math.inf)<r.get("rmse_m",-math.inf) for r,c in zip(loso_raw,loso_const))
    held_over={x["model"]:x for x in held_eval if x.get("level")=="overall_summary"}
    continue_quality=improved_stops>=2 and held_over["constant_bias"]["rmse_m"]<=held_over["raw"]["rmse_m"] and sum(math.isfinite(x["bias_m"]) for x in models.values())>=2
    spread,raw_baseline=raw_source_spread_statistics(args,anchors)
    qcomp=[];prefix=[];sliding=[];held_quality=[];quality_result={}
    if continue_quality:
        base=import_module(args.quality_v2,"quality_v2_loader").BASE
        raw_m=base.load_uwb(args.uwb,anchors)
        corrected_m=[]
        for x in raw_m:
            y=dict(x);y["measured_range_m"]-=models[y["responder_id"]]["bias_m"];corrected_m.append(y)
        qcomp,prefix,sliding,held_quality,quality_spread,quality_result=source_spread_and_quality(args,raw_m,corrected_m,anchors,lever)
    write_csv(args.output_dir/"source_time_spread_statistics.csv",spread)
    write_csv(args.output_dir/"corrected_quality_gate_comparison.csv",qcomp)
    write_csv(args.output_dir/"corrected_prefix_alignment_results.csv",prefix)
    write_csv(args.output_dir/"corrected_sliding_alignment_results.csv",sliding)
    write_csv(args.output_dir/"corrected_held_out_stop_statistics.csv",held_quality)
    # Truth isolation: perturb held-out controls and prove calibration products unchanged.
    calibration_signature=tuple((a,models[a]["bias_m"],models[a]["intercept_m"],models[a]["slope"],models[a]["linear_valid"]) for a in ANCHOR_IDS)
    altered=dict(groups)
    for s in EVALUATION:altered[s]={**groups[s],"map_xy":np.asarray([999.,-999.])}
    models_again,_=fit_models(dev)
    isolation_ok=calibration_signature==tuple((a,models_again[a]["bias_m"],models_again[a]["intercept_m"],models_again[a]["slope"],models_again[a]["linear_valid"]) for a in ANCHOR_IDS)
    # Required plots.
    plot_scatter(args.output_dir/"per_anchor_signed_error_distribution.png",valid,"responder_id","signed_error_m",group="development_or_evaluation")
    plot_scatter(args.output_dir/"per_anchor_absolute_error_distribution.png",valid,"responder_id","absolute_error_m",group="development_or_evaluation")
    plot_scatter(args.output_dir/"error_by_anchor_and_stop.png",valid,"segment_id","signed_error_m")
    for filename,x in (("error_vs_expected_range.png","expected_range_m"),("error_vs_measured_range.png","measured_range_m"),("error_vs_snr.png","snr_db"),("error_vs_noise.png","noise"),("error_vs_vpeak.png","vpeak"),("error_vs_time.png","uwb_timestamp_ns")):
        plot_scatter(args.output_dir/filename,valid,x,"signed_error_m")
    compare=[]
    for row in valid:
        compare.append({"responder_id":row["responder_id"],"raw_abs":row["absolute_error_m"],"corrected_abs":abs(correction(row,models[row["responder_id"]],"constant_bias")-row["expected_range_m"])})
    plot_scatter(args.output_dir/"raw_vs_constant_bias_range_error.png",compare,"raw_abs","corrected_abs")
    plot_scatter(args.output_dir/"development_vs_heldout_error.png",valid,"expected_range_m","absolute_error_m",group="development_or_evaluation")
    spread_points=[x for x in spread if x.get("row_type")=="measurement"]
    plot_scatter(args.output_dir/"source_time_spread_vs_error.png",spread_points,"source_time_spread_s","uwb_position_residual_rmse_m",group="anchor_count")
    plot_scatter(args.output_dir/"anchor_position_diagnostic.png",anchor_diag,"yaml_x_m","fitted_x_m",group="mode")
    if continue_quality:
        positions=[]
        for label,(baseline,decisions,accepted,traj) in quality_result.items():
            positions += [{"range_input":label,"x":x["huber_x"],"y":x["huber_y"]} for x in accepted]
        plot_scatter(args.output_dir/"corrected_uwb_positions.png",positions,"x","y",group="range_input")
        good=[x for x in prefix if x.get("converged") and x["fit_label"]=="prefix_180s" and x["model"]=="Sim2"]
        plot_scatter(args.output_dir/"raw_corrected_alignment_comparison.png",good,"range_input","rmse_m",group="model")
    else:
        plot_scatter(args.output_dir/"corrected_uwb_positions.png",[{"x":0,"y":0,"g":"not_run"}],"x","y",group="g")
        plot_scatter(args.output_dir/"raw_corrected_alignment_comparison.png",[{"x":0,"y":0,"g":"not_run"}],"x","y",group="g")
    summary={"scope":"known-stop raw UWB range diagnosis and frozen per-anchor calibration",
             "inputs":manifest,"schemas":{"uwb":list(UWB_FIELDS),"stops":list(STOP_FIELDS)},
             "coordinates":{"point_definition":controls["point_definition"],"anchor_frame":anchors_yaml["anchor_frame"],"ground_z_m":anchors_yaml["ground_z_m"],"P_UWB_IMU":anchors_yaml["P_UWB_IMU"],"tag_height_m":args.tag_height_m,
                            "lever_applied_to_known_stop_truth":False,"tag_height_source":"existing dynamic diagnostic configuration / prior user-provided approximate 30 cm estimate; not precision truth"},
             "development_segments":list(DEVELOPMENT),"evaluation_segments":list(EVALUATION),
             "models":models,"development_loso_improved_stop_count":improved_stops,
             "heldout_overall":held_over,"continuation_criteria_met":continue_quality,
             "quality_thresholds_unchanged":{"max_age_s":args.max_age_s,"validation_residual_m":2.,"max_range_residual_m":2.,"max_condition":100.,"max_subset_dispersion_m":2.,"max_speed_mps":3.,"max_innovation_m":3.,"reacquisition_gap_s":1.,"rule":"corrected_safe_reacquisition_2"},
             "truth_isolation":{"S13_S16_used_for_fit_or_model_selection":False,"perturbed_truth_calibration_signature_unchanged":isolation_ok},
             "timestamp_semantics":{"phone_formula":"reference_phone_ns/1e9 + clock_scale*(embedded_unwrapped_ms-reference_embedded_ms)/1000 (or equivalent session origin form)","mapping_internal_consistency_is_not_physical_clock_validation":True},
             "anchor_statistics":anchor_stats,"quality_gate_comparison":qcomp,
             "claim_boundaries":["range error, UWB position error, alignment residual, and held-out map error are distinct","no LOS/NLOS labels are inferred","no real-time state was modified"]}
    (args.output_dir/"validation_summary.yaml").write_text(yaml.safe_dump(yaml_plain(summary),sort_keys=False,allow_unicode=True))
    print("output_dir",args.output_dir);print("stop_measurements_full_valid",len(valid));print("development",len(dev),"evaluation",len(held));print("continue_quality",continue_quality)
    for row in anchor_stats:print("ANCHOR",row)
    for row in params:print("MODEL",row)
    for row in qcomp:print("QUALITY",row)


if __name__ == "__main__":
    main()
