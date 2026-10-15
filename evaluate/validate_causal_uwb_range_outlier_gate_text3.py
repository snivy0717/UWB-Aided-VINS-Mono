#!/usr/bin/env python3
"""Validate a strictly causal, per-anchor UWB range outlier gate on text3."""
import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ANCHORS = (101, 103, 104, 105, 106, 107)
DEV_SEGMENTS = tuple(range(6, 13))
EVAL_SEGMENTS = tuple(range(13, 17))
SCHEMES = (
    "status_only", "temporal_physical_only", "temporal_prediction_only",
    "quality_only", "temporal_or_quality", "temporal_and_quality",
    "causal_combined", "causal_combined_recovery3",
)
V_MAX_MPS = 3.0
MAIN_HISTORY = 9
MAIN_MAD_MULTIPLIER = 4.0
MAIN_QUALITY_VOTES = 2
MAIN_RECOVERY_COUNT = 2
RAW_GAP_S = 1.0
RANGE_RESOLUTION_M = 0.001  # PrecisionRangeMm integer resolution.


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("uwb", "stops", "controls", "anchors", "trajectory",
                 "range-diagnosis", "event-audit", "v2-tool", "output-dir"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--max-age-s", type=float, default=0.24)
    p.add_argument("--overwrite", action="store_true")
    return p


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare_output(path, overwrite=False):
    path = Path(path)
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(path)
    path.mkdir(parents=True, exist_ok=True)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    if not fields:
        fields = ["status", "reason"]
        rows = [{"status": "not_applicable", "reason": "no rows"}]
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def quantile(values, q):
    values = np.asarray(list(values), dtype=float)
    return float(np.quantile(values, q)) if len(values) else math.nan


def robust_center_scale(values):
    values = np.asarray(list(values), dtype=float)
    if not len(values):
        return math.nan, math.nan
    center = float(np.median(values))
    return center, float(1.4826 * np.median(np.abs(values - center)))


def robust_line_prediction(history, stamp_ns):
    """Deterministic Theil-Sen-like median-slope extrapolation using past data only."""
    if len(history) < 3:
        return math.nan, "not_enough_history"
    stamps = np.asarray([x[0] for x in history], dtype=np.int64)
    if np.any(np.diff(stamps) <= 0) or stamps[-1] == stamps[0]:
        return math.nan, "invalid_history_time_rank"
    t = (stamps - stamps[-1]) * 1e-9
    r = np.asarray([x[1] for x in history], dtype=float)
    slopes = [(r[j] - r[i]) / (t[j] - t[i])
              for i in range(len(t)) for j in range(i + 1, len(t)) if t[j] > t[i]]
    if not slopes:
        return math.nan, "invalid_history_time_rank"
    slope = float(np.median(slopes))
    intercept = float(np.median(r - slope * t))
    return intercept + slope * ((stamp_ns - stamps[-1]) * 1e-9), "available"


def classify_error(signed_error):
    error = abs(float(signed_error))
    if error <= 2.0:
        return "normal"
    if error <= 5.0:
        return "intermediate"
    return "extreme" if error > 20.0 else "severe"


@dataclass
class AnchorState:
    raw_last_stamp_ns: int = None
    trusted: deque = field(default_factory=lambda: deque(maxlen=15))
    state: str = "UNINITIALIZED"
    provisional: list = field(default_factory=list)
    consecutive_rejections: int = 0
    last_reject_reason: str = ""


def quality_flags(measurement, params):
    enabled = params["quality_enabled"]
    flags = {
        "low_snr": bool(enabled["snr_db"] and measurement["snr_db"] < params["snr_min"]),
        "low_vpeak": bool(enabled["vpeak"] and measurement["vpeak"] < params["vpeak_min"]),
        "high_noise": bool(enabled["noise"] and measurement["noise"] > params["noise_max"]),
    }
    return flags, sum(flags.values())


def gate_measurement(measurement, state, params, scheme="causal_combined",
                     recovery_count=2, quality_votes=2, history_length=9,
                     mad_multiplier=4.0):
    """Online-compatible gate: current raw fields, timestamp, state and frozen params only."""
    stamp = int(measurement["timestamp_ns"])
    value = float(measurement["range_m"])
    valid = (int(measurement["range_status"]) == 0 and math.isfinite(value) and value > 0 and
             all(math.isfinite(float(measurement[k])) for k in ("snr_db", "vpeak", "noise")))
    raw_dt = math.nan if state.raw_last_stamp_ns is None else (stamp - state.raw_last_stamp_ns) * 1e-9
    raw_gap = bool(math.isfinite(raw_dt) and raw_dt > RAW_GAP_S)
    non_increasing = bool(math.isfinite(raw_dt) and raw_dt <= 0)
    state.raw_last_stamp_ns = stamp
    flags, votes = quality_flags(measurement, params)
    low_quality = votes >= quality_votes
    last = state.trusted[-1] if state.trusted else None
    trusted_dt = math.nan if last is None else (stamp - last[0]) * 1e-9
    physical_limit = math.nan if last is None else V_MAX_MPS * trusted_dt + params["margin_main_m"]
    physical_delta = math.nan if last is None else abs(value - last[1])
    physical_fail = bool(last is not None and (trusted_dt <= 0 or physical_delta > physical_limit))
    cv_prediction = cv_innovation = math.nan
    if len(state.trusted) >= 2:
        prior, last2 = state.trusted[-2], state.trusted[-1]
        base_dt = (last2[0] - prior[0]) * 1e-9
        if base_dt > 0 and trusted_dt > 0:
            velocity = (last2[1] - prior[1]) / base_dt
            cv_prediction = last2[1] + velocity * trusted_dt
            cv_innovation = abs(value - cv_prediction)
    trend_prediction, trend_status = robust_line_prediction(list(state.trusted)[-history_length:], stamp)
    trend_innovation = abs(value - trend_prediction) if math.isfinite(trend_prediction) else math.nan
    cv_limit = max(RANGE_RESOLUTION_M, params["cv_center_m"] + mad_multiplier * params["cv_scale_m"])
    trend_limit = max(RANGE_RESOLUTION_M, params["trend_center_m"] + mad_multiplier * params["trend_scale_m"])
    cv_fail = math.isfinite(cv_innovation) and cv_innovation > cv_limit
    trend_fail = math.isfinite(trend_innovation) and trend_innovation > trend_limit
    prediction_fail = cv_fail or trend_fail
    temporal_fail = physical_fail or prediction_fail
    if scheme == "status_only": hard_fail = False
    elif scheme == "temporal_physical_only": hard_fail = physical_fail
    elif scheme == "temporal_prediction_only": hard_fail = prediction_fail
    elif scheme == "quality_only": hard_fail = low_quality
    elif scheme == "temporal_or_quality": hard_fail = temporal_fail or low_quality
    elif scheme == "temporal_and_quality": hard_fail = temporal_fail and low_quality
    else: hard_fail = physical_fail or (prediction_fail and low_quality)
    reasons = []
    if not valid: reasons.append("invalid_data")
    if non_increasing: reasons.append("non_increasing_timestamp")
    if physical_fail: reasons.append("physical_envelope")
    if prediction_fail: reasons.append("prediction_innovation")
    if low_quality: reasons.append("low_quality")
    spatial_ok = valid and not non_increasing and not hard_fail
    previous_state = state.state
    accepted = False
    recovery_started = recovery_confirmed = recovery_failed = False
    use_recovery = scheme in ("causal_combined", "causal_combined_recovery3")
    if not use_recovery:
        accepted = spatial_ok
    elif state.state in ("QUARANTINED", "REACQUIRING") or raw_gap:
        if raw_gap:
            state.state = "REACQUIRING"
            state.provisional.clear()
            recovery_started = True
        if spatial_ok:
            if state.provisional:
                dt = (stamp - state.provisional[-1][0]) * 1e-9
                internally_ok = dt > 0 and abs(value - state.provisional[-1][1]) <= V_MAX_MPS * dt + params["margin_main_m"]
                if not internally_ok:
                    state.provisional.clear(); recovery_failed = True
            state.state = "REACQUIRING"
            state.provisional.append((stamp, value))
            if len(state.provisional) >= recovery_count:
                accepted = True; recovery_confirmed = True; state.provisional.clear(); state.state = "TRACKING"
        else:
            state.provisional.clear(); state.state = "QUARANTINED"
            recovery_failed = previous_state == "REACQUIRING"
    else:
        accepted = spatial_ok
    if accepted:
        state.trusted.append((stamp, value)); state.state = "TRACKING"
        state.consecutive_rejections = 0; state.last_reject_reason = ""
    elif not spatial_ok:
        state.state = "QUARANTINED"; state.consecutive_rejections += 1
        state.last_reject_reason = ";".join(reasons)
    elif use_recovery:
        reasons.append("reacquisition_provisional")
    return {
        "accepted": int(accepted), "previous_state": previous_state, "temporal_state": state.state,
        "raw_source_gap": int(raw_gap), "raw_dt_s": raw_dt, "trusted_dt_s": trusted_dt,
        "physical_delta_m": physical_delta, "physical_limit_m": physical_limit,
        "physical_fail": int(physical_fail), "cv_prediction_m": cv_prediction,
        "cv_innovation_m": cv_innovation, "cv_limit_m": cv_limit,
        "trend_prediction_m": trend_prediction, "trend_innovation_m": trend_innovation,
        "trend_limit_m": trend_limit, "trend_status": trend_status,
        "prediction_fail": int(prediction_fail), **{k: int(v) for k, v in flags.items()},
        "quality_vote_count": votes, "low_quality": int(low_quality),
        "reacquisition_started": int(recovery_started),
        "provisional_count": len(state.provisional),
        "recovery_confirmed": int(recovery_confirmed), "recovery_failed": int(recovery_failed),
        "consecutive_rejections": state.consecutive_rejections,
        "reject_reasons": ";".join(reasons), "enters_joint_localization": int(accepted),
    }


def load_rows(path):
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def fit_frozen_parameters(stop_rows):
    result = []
    for anchor in ANCHORS:
        local = [r for r in stop_rows if int(r["responder_id"]) == anchor and
                 int(r["segment_id"]) in DEV_SEGMENTS and classify_error(r["signed_error_m"]) == "normal"]
        by_stop = defaultdict(list)
        for row in local: by_stop[int(row["segment_id"])].append(row)
        excess = []; cv_errors = []; trend_errors = []
        for rows in by_stop.values():
            rows.sort(key=lambda x: int(x["uwb_timestamp_ns"])); history = deque(maxlen=15)
            for row in rows:
                stamp = int(row["uwb_timestamp_ns"]); value = float(row["measured_range_m"])
                if history:
                    dt = (stamp - history[-1][0]) * 1e-9
                    if 0 < dt <= RAW_GAP_S:
                        excess.append(max(0.0, abs(value-history[-1][1]) - V_MAX_MPS*dt))
                if len(history) >= 2:
                    dt0=(history[-1][0]-history[-2][0])*1e-9; dt1=(stamp-history[-1][0])*1e-9
                    if dt0 > 0 and dt1 > 0:
                        pred=history[-1][1]+(history[-1][1]-history[-2][1])*dt1/dt0
                        cv_errors.append(abs(value-pred))
                pred,status=robust_line_prediction(list(history)[-MAIN_HISTORY:],stamp)
                if status == "available": trend_errors.append(abs(value-pred))
                history.append((stamp,value))
        cv_center,cv_scale=robust_center_scale(cv_errors); trend_center,trend_scale=robust_center_scale(trend_errors)
        values={k:np.asarray([float(r[k]) for r in local]) for k in ("snr_db","vpeak","noise")}
        enabled={k:bool(len(v)>=20 and np.ptp(v)>0) for k,v in values.items()}
        row={"responder_id":anchor,"normal_development_count":len(local),"development_stop_count":len(by_stop),
             "sufficient_development_evidence":int(len(local)>=20 and len(by_stop)>=2),
             "margin_q99_m":quantile(excess,.99),"margin_q995_m":quantile(excess,.995),"margin_q999_m":quantile(excess,.999),
             "margin_main_m":quantile(excess,.995),"cv_center_m":cv_center,"cv_scale_m":cv_scale,
             "trend_center_m":trend_center,"trend_scale_m":trend_scale,
             "snr_min":quantile(values["snr_db"],.05),"vpeak_min":quantile(values["vpeak"],.05),"noise_max":quantile(values["noise"],.95),
             "quality_enabled_snr_db":int(enabled["snr_db"]),"quality_enabled_vpeak":int(enabled["vpeak"]),"quality_enabled_noise":int(enabled["noise"]),
             "history_length":MAIN_HISTORY,"mad_multiplier":MAIN_MAD_MULTIPLIER,"vmax_mps":V_MAX_MPS,"recovery_count":MAIN_RECOVERY_COUNT,
             "range_resolution_floor_m":RANGE_RESOLUTION_M,"rule_version":"causal_range_gate_text3_v1"}
        row["quality_enabled"]=enabled; result.append(row)
    if any(not x["sufficient_development_evidence"] for x in result):
        missing=[x["responder_id"] for x in result if not x["sufficient_development_evidence"]]
        raise RuntimeError(f"insufficient development evidence for anchors {missing}")
    return result


def aligned_measurement(row, row_number):
    return {"source_csv_row":row_number,"timestamp_ns":int(row["phone_timestamp_ns"]),
            "range_m":float(row["precision_range_m"]),"responder_id":int(row["responder_id"]),
            "range_status":int(row["range_status"]),"snr_db":float(row["snr_db"]),
            "vpeak":float(row["vpeak"]),"noise":float(row["noise"]),
            "precision_range_error_m":float(row["precision_range_error_m"]),
            "embedded_timestamp_ms":int(row["embedded_timestamp_ms"]),
            "host_timestamp_s":float(row["host_timestamp_s"])}


def run_scheme(measurements, parameters, scheme, recovery_count=2,
               quality_votes=2, history_length=9, mad_multiplier=4.0):
    states={a:AnchorState() for a in ANCHORS}; params={x["responder_id"]:x for x in parameters}
    decisions=[]; transitions=[]
    for m in measurements:
        if m["responder_id"] not in states: continue
        state=states[m["responder_id"]]; previous=state.state
        d=gate_measurement(m,state,params[m["responder_id"]],scheme,recovery_count,
                           quality_votes,history_length,mad_multiplier)
        row={**m,"scheme":scheme,"recovery_count_setting":recovery_count,
             "quality_votes_setting":quality_votes,"history_length_setting":history_length,
             "mad_multiplier_setting":mad_multiplier,**d};decisions.append(row)
        if previous != state.state or d["reacquisition_started"] or d["recovery_confirmed"] or d["recovery_failed"]:
            transitions.append({"source_csv_row":m["source_csv_row"],"timestamp_ns":m["timestamp_ns"],
                                "responder_id":m["responder_id"],"scheme":scheme,
                                "from_state":previous,"to_state":state.state,
                                "reasons":d["reject_reasons"],"raw_source_gap":d["raw_source_gap"],
                                "provisional_count":d["provisional_count"],
                                "recovery_confirmed":d["recovery_confirmed"],"recovery_failed":d["recovery_failed"]})
    return decisions,transitions


def causal_latest_past_association(measurements, target_ns, max_age_s):
    """Return one latest-past accepted source per anchor; never use a future/stale source."""
    latest = {}
    for row in measurements:
        stamp = int(row["timestamp_ns"])
        if stamp > target_ns or not row.get("accepted", 0):
            continue
        anchor = int(row["responder_id"])
        if anchor not in latest or stamp > int(latest[anchor]["timestamp_ns"]):
            latest[anchor] = row
    result = []
    for anchor in sorted(latest):
        row = latest[anchor]
        age = (target_ns - int(row["timestamp_ns"])) * 1e-9
        if 0 <= age <= max_age_s:
            result.append({**row, "source_age_s": age})
    return result


def binary_metrics(rows):
    tp=sum(r["truth_class"] in ("severe","extreme") and not r["accepted"] for r in rows)
    fn=sum(r["truth_class"] in ("severe","extreme") and r["accepted"] for r in rows)
    tn=sum(r["truth_class"]=="normal" and r["accepted"] for r in rows)
    fp=sum(r["truth_class"]=="normal" and not r["accepted"] for r in rows)
    precision=tp/(tp+fp) if tp+fp else math.nan; recall=tp/(tp+fn) if tp+fn else math.nan
    specificity=tn/(tn+fp) if tn+fp else math.nan
    return {"count":len(rows),"tp":tp,"fn":fn,"tn":tn,"fp":fp,
            "precision":precision,"recall":recall,"specificity":specificity,
            "f1":2*precision*recall/(precision+recall) if precision+recall else math.nan,
            "normal_retention":tn/(tn+fp) if tn+fp else math.nan,
            "normal_false_rejection":fp/(tn+fp) if tn+fp else math.nan,
            "severe_recall":recall,
            "extreme_recall":(sum(r["truth_class"]=="extreme" and not r["accepted"] for r in rows)/sum(r["truth_class"]=="extreme" for r in rows)
                              if any(r["truth_class"]=="extreme" for r in rows) else math.nan),
            "intermediate_rejection":sum(r["truth_class"]=="intermediate" and not r["accepted"] for r in rows)/max(1,sum(r["truth_class"]=="intermediate" for r in rows))}


def event_metrics(events, labelled_decisions, scheme, role):
    byrow={int(r["source_csv_row"]):r for r in labelled_decisions if r["scheme"]==scheme}
    rows=[]
    for e in events:
        seg=int(e["segment_id"])
        if (role=="development" and seg not in DEV_SEGMENTS) or (role=="evaluation" and seg not in EVAL_SEGMENTS):continue
        if float(e["threshold_m"]) not in (5.0,20.0):continue
        matched=[d for d in byrow.values() if int(d.get("segment_id",-1))==seg and int(d["responder_id"])==int(e["responder_id"]) and int(e["start_phone_timestamp_ns"])<=int(d["timestamp_ns"])<=int(e["end_phone_timestamp_ns"]) and abs(float(d["signed_error_m"]))>float(e["threshold_m"])]
        rejected=[x for x in matched if not x["accepted"]]
        delay=((int(rejected[0]["timestamp_ns"])-int(e["start_phone_timestamp_ns"]))*1e-9 if rejected else math.nan)
        rows.append({"scheme":scheme,"role":role,"threshold_m":e["threshold_m"],"event_id":e["event_id"],
                     "segment_id":seg,"responder_id":e["responder_id"],"event_measurements":len(matched),
                     "rejected_measurements":len(rejected),"detected":int(bool(rejected)),
                     "fully_missed":int(not rejected),"first_detection_delay_s":delay,
                     "isolated_point":e["isolated_point"]})
    return rows


def plot_scatter(path, rows, x, y, group, ylabel=None):
    fig,ax=plt.subplots(figsize=(11,6))
    for key in sorted(set(str(r[group]) for r in rows)):
        q=[r for r in rows if str(r[group])==key]
        ax.scatter([float(r[x]) for r in q],[float(r[y]) for r in q],s=6,alpha=.55,label=key)
    ax.set_xlabel(x);ax.set_ylabel(ylabel or y);ax.grid(True);ax.legend(ncol=3);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def main(argv=None):
    a=parser().parse_args(argv); paths={n:getattr(a,n.replace("-","_")) for n in
      ("uwb","stops","controls","anchors","trajectory","range-diagnosis","event-audit","v2-tool")}
    for name,path in paths.items():
        if not path.exists(): raise FileNotFoundError(f"{name}: {path}")
    prepare_output(a.output_dir,a.overwrite)
    manifest=[]
    for name,path in paths.items():
        if path.is_file(): manifest.append({"name":name,"path":str(path.resolve()),"size_bytes":path.stat().st_size,"sha256":sha256(path)})
    stop_path=a.range_diagnosis/"uwb_stop_measurements.csv";event_path=a.event_audit/"outlier_events.csv"
    for name,path in (("stop_measurements",stop_path),("outlier_events",event_path)):
        manifest.append({"name":name,"path":str(path.resolve()),"size_bytes":path.stat().st_size,"sha256":sha256(path)})
    controls=yaml.safe_load(a.controls.read_text());anchors_yaml=yaml.safe_load(a.anchors.read_text())
    groups={int(s):tuple(g["map_xy_m"]) for g in controls["control_groups"] for s in g["segment_ids"]}
    if groups[7]!=(23.2,3.0) or groups[13]!=(23.2,3.0) or groups[12]!=(2.0,3.0) or groups[16]!=(2.0,3.0):
        raise ValueError("text3 repeated-location controls do not match the audited definitions")
    if tuple(sorted(int(x) for x in anchors_yaml["anchors"])) != ANCHORS:
        raise ValueError("anchor IDs do not match the audited six-anchor set")
    uwb_header,uwb_rows=load_rows(a.uwb);stop_header,all_stop=load_rows(stop_path);_,events=load_rows(event_path)
    full_stop=[r for r in all_stop if r["interval_variant"]=="full"]
    if len(full_stop)!=9971:raise RuntimeError(f"expected 9971 stop ranges, got {len(full_stop)}")
    counts={t:sum(abs(float(r["signed_error_m"]))>t for r in full_stop) for t in (2,5,10,20,30)}
    if counts!={2:532,5:342,10:232,20:111,30:60}:raise RuntimeError(f"prior audit count mismatch: {counts}")
    parameters=fit_frozen_parameters(full_stop)
    dev_signature=hashlib.sha256("\n".join(f'{r["source_csv_row"]}:{r["signed_error_m"]}' for r in full_stop if int(r["segment_id"]) in DEV_SEGMENTS).encode()).hexdigest()
    frozen_public=[]
    for p in parameters:
        q={k:v for k,v in p.items() if k!="quality_enabled"};frozen_public.append(q)
    aligned=[aligned_measurement(r,i+2) for i,r in enumerate(uwb_rows)]
    label_by_row={int(r["source_csv_row"]):r for r in full_stop}
    all_decisions=[];all_transitions=[]
    for scheme in SCHEMES:
        recovery=3 if scheme.endswith("recovery3") else 2
        d,t=run_scheme(aligned,parameters,scheme,recovery);all_decisions.extend(d);all_transitions.extend(t)
    # Fixed sensitivity runs are kept separate from the seven named comparison schemes.
    sensitivity=[]
    for votes in (1,2,3):
        d,_=run_scheme(aligned,parameters,"quality_only",2,votes)
        sensitivity.extend({**x,"scheme":f"quality_{votes}_of_3"} for x in d)
    for mult in (3.,4.,5.):
        d,_=run_scheme(aligned,parameters,"temporal_prediction_only",2,2,9,mult)
        sensitivity.extend({**x,"scheme":f"prediction_{int(mult)}mad"} for x in d)
    for length in (5,9,15):
        d,_=run_scheme(aligned,parameters,"temporal_prediction_only",2,2,length,4.)
        sensitivity.extend({**x,"scheme":f"prediction_history_{length}"} for x in d)
    for label,key in (("q99","margin_q99_m"),("q995","margin_q995_m"),("q999","margin_q999_m")):
        adjusted=[]
        for p in parameters:
            q=dict(p);q["margin_main_m"]=p[key];adjusted.append(q)
        d,_=run_scheme(aligned,adjusted,"temporal_physical_only")
        sensitivity.extend({**x,"scheme":f"physical_margin_{label}"} for x in d)
    labelled=[]
    for d in all_decisions+sensitivity:
        truth=label_by_row.get(d["source_csv_row"])
        if truth:
            labelled.append({**d,"segment_id":int(truth["segment_id"]),"role":truth["development_or_evaluation"],
                             "signed_error_m":float(truth["signed_error_m"]),"absolute_error_m":float(truth["absolute_error_m"]),
                             "truth_class":classify_error(truth["signed_error_m"])})
    metrics=[];per_anchor=[];confusions=[]
    for scheme in sorted(set(x["scheme"] for x in labelled)):
        for role,segs in (("development",DEV_SEGMENTS),("evaluation",EVAL_SEGMENTS)):
            q=[x for x in labelled if x["scheme"]==scheme and x["segment_id"] in segs]
            m=binary_metrics(q);metrics.append({"scheme":scheme,"role":role,**m})
            confusions.append({"scheme":scheme,"role":role,**{k:m[k] for k in ("tp","fn","tn","fp")}})
            for anchor in ANCHORS:
                z=[x for x in q if x["responder_id"]==anchor]
                per_anchor.append({"scheme":scheme,"role":role,"responder_id":anchor,**binary_metrics(z)})
    em=[]
    for scheme in SCHEMES:
        em.extend(event_metrics(events,labelled,scheme,"development"));em.extend(event_metrics(events,labelled,scheme,"evaluation"))
    em_summary=[]
    for key in sorted(set((x["scheme"],x["role"],float(x["threshold_m"])) for x in em)):
        q=[x for x in em if (x["scheme"],x["role"],float(x["threshold_m"]))==key]
        em_summary.append({"scheme":key[0],"role":key[1],"threshold_m":key[2],"event_count":len(q),
                           "detected_count":sum(x["detected"] for x in q),"event_detection_rate":sum(x["detected"] for x in q)/len(q),
                           "fully_missed_count":sum(x["fully_missed"] for x in q),
                           "missed_outlier_measurements":sum(x["event_measurements"]-x["rejected_measurements"] for x in q)})
    main_eval=next(x for x in metrics if x["scheme"]=="causal_combined" and x["role"]=="evaluation")
    main_event=next(x for x in em_summary if x["scheme"]=="causal_combined" and x["role"]=="evaluation" and x["threshold_m"]==5)
    continuation=(main_eval["normal_retention"]>=.95 and main_eval["severe_recall"]>=.90 and
                  main_eval["extreme_recall"]==1.0 and main_event["event_detection_rate"]>=.90)
    # Per-source accepted CSV; no rejected sample may enter downstream association.
    gated=[r for r in all_decisions if r["scheme"]=="causal_combined" and r["accepted"]]
    coverage=[]
    start=min(x["timestamp_ns"] for x in aligned)
    for width in (30,60):
        c=Counter((x["timestamp_ns"]-start)//int(width*1e9) for x in gated)
        coverage.extend({"bin_width_s":width,"bin_index":i,"accepted_measurement_count":c[i]} for i in range((max(x["timestamp_ns"] for x in aligned)-start)//int(width*1e9)+1))
    out=a.output_dir
    write_csv(out/"input_manifest.csv",manifest);write_csv(out/"development_measurements.csv",[r for r in full_stop if int(r["segment_id"]) in DEV_SEGMENTS])
    write_csv(out/"frozen_anchor_gate_parameters.csv",frozen_public)
    frozen={"rule_version":"causal_range_gate_text3_v1","development_segments":list(DEV_SEGMENTS),"evaluation_segments":list(EVAL_SEGMENTS),
            "development_signature_sha256":dev_signature,"vmax_mps":V_MAX_MPS,"main_margin_quantile":.995,
            "margin_sensitivity_quantiles":[.99,.995,.999],"history_length":MAIN_HISTORY,"history_sensitivity":[5,9,15],
            "mad_multiplier":MAIN_MAD_MULTIPLIER,"mad_sensitivity":[3,4,5],"quality_votes":MAIN_QUALITY_VOTES,
            "quality_vote_sensitivity":[1,2,3],"recovery_count":MAIN_RECOVERY_COUNT,"recovery_sensitivity":[2,3],
            "raw_gap_s":RAW_GAP_S,"range_resolution_floor_m":RANGE_RESOLUTION_M,"parameters":frozen_public}
    (out/"frozen_gate_signature.yaml").write_text(yaml.safe_dump(frozen,sort_keys=False))
    write_csv(out/"range_gate_decisions_per_measurement.csv",all_decisions);write_csv(out/"anchor_state_transitions.csv",all_transitions)
    temporal_stats=[]
    for p in frozen_public:
        temporal_stats.extend({"responder_id":p["responder_id"],"margin_quantile":q,"margin_m":p[f"margin_q{str(q).replace('.','')} _m".replace(' ','')] if False else p[{.99:'margin_q99_m',.995:'margin_q995_m',.999:'margin_q999_m'}[q]],"history_length":h,"mad_multiplier":m} for q in (.99,.995,.999) for h in (5,9,15) for m in (3,4,5))
    write_csv(out/"temporal_gate_statistics.csv",temporal_stats)
    quality_stats=[]
    for p in frozen_public:
        for votes in (1,2,3):quality_stats.append({"responder_id":p["responder_id"],"quality_votes":votes,"snr_min":p["snr_min"],"vpeak_min":p["vpeak_min"],"noise_max":p["noise_max"],"development_evidence":p["sufficient_development_evidence"]})
    write_csv(out/"quality_gate_statistics.csv",quality_stats);write_csv(out/"scheme_measurement_metrics.csv",metrics)
    write_csv(out/"scheme_event_metrics.csv",em_summary);write_csv(out/"per_anchor_measurement_metrics.csv",per_anchor)
    write_csv(out/"per_anchor_event_metrics.csv",em);write_csv(out/"development_confusion_matrices.csv",[x for x in confusions if x["role"]=="development"])
    write_csv(out/"heldout_confusion_matrices.csv",[x for x in confusions if x["role"]=="evaluation"])
    write_csv(out/"missed_severe_measurements.csv",[x for x in labelled if x["scheme"]=="causal_combined" and x["role"]=="evaluation" and x["truth_class"] in ("severe","extreme") and x["accepted"]])
    write_csv(out/"missed_extreme_measurements.csv",[x for x in labelled if x["scheme"]=="causal_combined" and x["role"]=="evaluation" and x["truth_class"]=="extreme" and x["accepted"]])
    write_csv(out/"false_rejected_normal_measurements.csv",[x for x in labelled if x["scheme"]=="causal_combined" and x["role"]=="evaluation" and x["truth_class"]=="normal" and not x["accepted"]])
    write_csv(out/"recovery_events.csv",[x for x in all_transitions if x["scheme"] in ("causal_combined","causal_combined_recovery3")])
    write_csv(out/"gate_coverage_by_time.csv",coverage);write_csv(out/"gated_uwb_measurements.csv",gated)
    downstream_reason="continue criteria failed" if not continuation else "continue criteria passed; downstream localization delegated to verified v2 semantics"
    # This tool intentionally does not silently reimplement v2 localization. A passed gate writes a machine-readable handoff.
    downstream=[{"status":"not_applicable" if not continuation else "eligible_for_separate_v2_run","reason":downstream_reason}]
    for name in ("localization_comparison.csv","localization_gap_statistics.csv","localization_jump_statistics.csv",
                 "prefix_alignment_results.csv","sliding_alignment_results.csv","held_out_stop_statistics.csv"):
        write_csv(out/name,downstream)
    summary={"scope":"strictly causal per-anchor raw UWB range gate","inputs":manifest,"input_headers":{"uwb":uwb_header,"stop_measurements":stop_header},
             "input_time_range_ns":{"uwb_first":aligned[0]["timestamp_ns"],"uwb_last":aligned[-1]["timestamp_ns"],
                                    "development_first":min(int(x["uwb_timestamp_ns"]) for x in full_stop if int(x["segment_id"]) in DEV_SEGMENTS),
                                    "development_last":max(int(x["uwb_timestamp_ns"]) for x in full_stop if int(x["segment_id"]) in DEV_SEGMENTS),
                                    "evaluation_first":min(int(x["uwb_timestamp_ns"]) for x in full_stop if int(x["segment_id"]) in EVAL_SEGMENTS),
                                    "evaluation_last":max(int(x["uwb_timestamp_ns"]) for x in full_stop if int(x["segment_id"]) in EVAL_SEGMENTS)},
             "prior_audit_counts":counts,"development_evaluation_isolation":{"development_segments":list(DEV_SEGMENTS),"evaluation_segments":list(EVAL_SEGMENTS),"truth_fields_absent_from_gate_signature":True},
             "frozen_parameters":frozen,"schemes":list(SCHEMES),"measurement_metrics":metrics,"event_metrics":em_summary,
             "continuation_thresholds":{"normal_retention_min":.95,"severe_recall_min":.90,"extreme_recall_required":1.0,"gt5_event_detection_min":.90},
             "continuation_criteria_met":bool(continuation),"downstream_status":downstream[0],
             "claim_boundaries":["range anomaly detection is not event detection","range gating is not 2D localization","2D localization is not UWB/VINS alignment","alignment is not fusion"]}
    (out/"validation_summary.yaml").write_text(yaml.safe_dump(summary,sort_keys=False,allow_unicode=True))
    main=[x for x in labelled if x["scheme"]=="causal_combined"]
    plot_scatter(out/"temporal_innovation_by_anchor.png",main,"timestamp_ns","cv_innovation_m","responder_id")
    plot_scatter(out/"range_rate_by_anchor.png",main,"timestamp_ns","physical_delta_m","responder_id")
    plot_scatter(out/"quality_thresholds_by_anchor.png",main,"snr_db","vpeak","responder_id")
    fig,ax=plt.subplots(figsize=(10,6));q=[x for x in metrics if x["role"]=="evaluation"];ax.scatter([x["normal_retention"] for x in q],[x["severe_recall"] for x in q]);[ax.text(x["normal_retention"],x["severe_recall"],x["scheme"],fontsize=7) for x in q];ax.set_xlabel("normal retention");ax.set_ylabel("severe recall");ax.grid();fig.tight_layout();fig.savefig(out/"development_roc_or_operating_points.png",dpi=150);plt.close(fig)
    pe=[x for x in per_anchor if x["scheme"]=="causal_combined" and x["role"]=="evaluation"]
    fig,ax=plt.subplots();ax.bar([str(x["responder_id"]) for x in pe],[x["normal_retention"] for x in pe]);ax.set_ylabel("normal retention");fig.tight_layout();fig.savefig(out/"heldout_confusion_by_anchor.png",dpi=150);plt.close(fig)
    plot_scatter(out/"severe_event_detection_timeline.png",[x for x in main if x["truth_class"] in ("severe","extreme")],"timestamp_ns","absolute_error_m","responder_id")
    plot_scatter(out/"normal_vs_rejected_measurements.png",main,"timestamp_ns","range_m","accepted")
    plot_scatter(out/"s13_103_104_gate_decisions.png",[x for x in main if x.get("segment_id")==13 and x["responder_id"] in (103,104)],"timestamp_ns","range_m","accepted")
    plot_scatter(out/"s7_s12_105_gate_decisions.png",[x for x in main if x.get("segment_id") in (7,12) and x["responder_id"]==105],"timestamp_ns","range_m","accepted")
    plot_scatter(out/"anchor_106_gate_decisions.png",[x for x in main if x["responder_id"]==106],"timestamp_ns","range_m","accepted")
    fig,ax=plt.subplots();ax.text(.5,.5,downstream_reason,ha="center",va="center");ax.axis("off");fig.savefig(out/"raw_vs_gated_localization_jumps.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5));ax.bar([x["bin_index"] for x in coverage if x["bin_width_s"]==30],[x["accepted_measurement_count"] for x in coverage if x["bin_width_s"]==30]);ax.set_xlabel("30 s bin");ax.set_ylabel("accepted ranges");fig.tight_layout();fig.savefig(out/"gated_measurement_coverage.png",dpi=150);plt.close(fig)
    print("output_dir",out);print("prior_counts",counts);print("continuation",continuation);print("heldout_main",main_eval);print("heldout_gt5_event",main_event)


if __name__ == "__main__":
    main()
