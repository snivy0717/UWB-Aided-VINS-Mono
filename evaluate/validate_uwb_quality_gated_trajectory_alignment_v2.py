#!/usr/bin/env python3
"""Correctness-repaired causal UWB quality gating and VIO alignment.

This tool retains the former strict rule as ``legacy_exact`` and evaluates all
repaired rules before loading stop-control truth.  It performs localization and
coordinate initialization only; it is not UWB/VIO fusion.
"""
import argparse
import csv
import hashlib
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

HERE=Path(__file__).resolve().parent
V1_PATH=HERE/"validate_uwb_quality_gated_trajectory_alignment.py"
SPEC=importlib.util.spec_from_file_location("quality_v1",V1_PATH)
V1=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(V1)
BASE=V1.BASE

SCHEMES={
 "legacy_exact":dict(method="ranked_subset",min_subsets=1,recheck=False,reacquisition="legacy"),
 "final_point_rechecked":dict(method="ranked_subset",min_subsets=1,recheck=True,reacquisition="legacy"),
 "median_consensus_min1":dict(method="componentwise_median",min_subsets=1,recheck=True,reacquisition="legacy"),
 "median_consensus_min2":dict(method="componentwise_median",min_subsets=2,recheck=True,reacquisition="legacy"),
 "median_consensus_min3":dict(method="componentwise_median",min_subsets=3,recheck=True,reacquisition="legacy"),
 "corrected_safe_reacquisition_2":dict(method="componentwise_median",min_subsets=2,recheck=True,reacquisition="safe",confirm=2),
 "corrected_safe_reacquisition_3":dict(method="componentwise_median",min_subsets=2,recheck=True,reacquisition="safe",confirm=3),
}

def parser():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ("trajectory","uwb","stops","controls","anchors","legacy-results"):
  p.add_argument("--"+name,required=True,type=Path)
 p.add_argument("--tag-height-m",required=True,type=float)
 p.add_argument("--max-age-s",type=float,default=.24)
 p.add_argument("--validation-residual-m",type=float,default=2.)
 p.add_argument("--max-range-residual-m",type=float,default=2.)
 p.add_argument("--max-condition",type=float,default=100.)
 p.add_argument("--max-subset-dispersion-m",type=float,default=2.)
 p.add_argument("--max-speed-mps",type=float,default=3.)
 p.add_argument("--max-innovation-m",type=float,default=3.)
 p.add_argument("--reacquisition-gap-s",type=float,default=1.)
 p.add_argument("--output-dir",required=True,type=Path)
 p.add_argument("--overwrite",action="store_true")
 return p

def residual_geometry(point,selected,anchors,height):
 point=np.asarray(point,float)
 residual=np.asarray([V1.predicted_range(point,anchors[x["responder_id"]],height)-x["measured_range_m"] for x in selected])
 j,singular,rank,eigs,condition,horizontal=V1.geometry(point,selected,anchors,height)
 return {"signed_residuals_m":";".join(repr(float(x)) for x in residual),
  "residual_rmse_m":float(np.sqrt(np.mean(residual**2))),
  "residual_median_abs_m":float(np.median(np.abs(residual))),
  "residual_max_abs_m":float(np.max(np.abs(residual))),
  "jacobian_rank":rank,"jacobian_singular_values":";".join(repr(float(x)) for x in singular),
  "normal_eigenvalues":";".join(repr(float(x)) for x in eigs),
  "condition_number":condition,"horizontal_geometry":horizontal}

def prepare_evidence(baseline,anchors,height,validation_threshold,max_age):
 evidence=[];subsets=[];rechecks=[]
 for base in baseline:
  selected=V1.selected_from_row(base);target=int(base["target_timestamp_ns"])
  if any(x["stamp_ns"]>target for x in selected):raise AssertionError("future UWB source")
  if any(x["age_s"]<0 or x["age_s"]>max_age+1e-12 for x in selected):raise AssertionError("UWB source exceeds max age")
  original=np.asarray([base["huber_x"],base["huber_y"]])
  original_metrics=residual_geometry(original,selected,anchors,height)
  subrows,candidates,ranked,dmed,dp90,dmax=V1.subset_diagnostics(selected,anchors,height,validation_threshold)
  points=np.asarray([x[1] for x in candidates])
  median=np.median(points,axis=0) if len(points) else np.array([math.nan,math.nan])
  ranked=np.asarray(ranked) if ranked is not None else np.array([math.nan,math.nan])
  ranked_metrics=residual_geometry(ranked,selected,anchors,height) if np.all(np.isfinite(ranked)) else None
  median_metrics=residual_geometry(median,selected,anchors,height) if np.all(np.isfinite(median)) else None
  common={**base,"original_huber_x":original[0],"original_huber_y":original[1],
   "componentwise_median_center_x":median[0],"componentwise_median_center_y":median[1],
   "ranked_subset_x":ranked[0],"ranked_subset_y":ranked[1],
   "subset_count":len(subrows),"validated_subset_count":len(candidates),
   "subset_dispersion_median_m":dmed,"subset_dispersion_p90_m":dp90,"subset_dispersion_max_m":dmax,
   "selected_subset":candidates[0][0]["subset_ids"] if candidates else "",
   **{"original_"+k:v for k,v in original_metrics.items()}}
  common["selected_measurements"]=selected;common["ranked_metrics"]=ranked_metrics;common["median_metrics"]=median_metrics
  evidence.append(common)
  for row in subrows:subsets.append({"target_timestamp_ns":target,**row})
  for method,point,metrics in (("ranked_subset",ranked,ranked_metrics),("componentwise_median",median,median_metrics)):
   if metrics:rechecks.append({"target_timestamp_ns":target,"final_position_method":method,"final_position_x":point[0],"final_position_y":point[1],**metrics})
 return evidence,subsets,rechecks

def spatial_decision(ev,cfg,args):
 reasons=[];n=int(ev["anchor_count"]);validated=int(ev["validated_subset_count"])
 point=np.asarray([ev["ranked_subset_x"],ev["ranked_subset_y"]]) if cfg["method"]=="ranked_subset" else np.asarray([ev["componentwise_median_center_x"],ev["componentwise_median_center_y"]])
 metrics=(ev["ranked_metrics"] if cfg["method"]=="ranked_subset" else ev["median_metrics"])
 checks={k[len("original_"):]:v for k,v in ev.items() if k.startswith("original_") and k not in ("original_huber_x","original_huber_y")} if not cfg["recheck"] else metrics
 if n<4:reasons.append("strict_requires_four_anchors")
 if validated<cfg["min_subsets"]:reasons.append("insufficient_validated_subsets")
 if not np.all(np.isfinite(point)) or checks is None:reasons.append("nonfinite_final_position")
 else:
  if float(checks["residual_max_abs_m"])>args.max_range_residual_m:reasons.append("range_residual")
  if int(checks["jacobian_rank"])!=2 or float(checks["condition_number"])>args.max_condition:reasons.append("geometry")
 if not math.isfinite(float(ev["subset_dispersion_max_m"])) or float(ev["subset_dispersion_max_m"])>args.max_subset_dispersion_m:reasons.append("subset_dispersion")
 return point,metrics,checks,reasons

def shortest_angle_difference_deg(a,b):return (b-a+180.)%360.-180.

class TemporalState:
 def __init__(self):self.accepted=[];self.provisional=[];self.state="TRACKING"

def safe_temporal(point,stamp,state,args,confirm):
 out={"temporal_state":state.state,"reacquisition_started":0,"provisional_count":len(state.provisional),
  "reacquisition_confirmed":0,"reacquisition_failed":0,"temporal_dt_s":math.nan,
  "temporal_speed_mps":math.nan,"temporal_prediction_innovation_m":math.nan,"temporal_ok":0}
 if not state.accepted:
  state.accepted=[(stamp,point.copy())];out.update(temporal_state="TRACKING",temporal_ok=1);return out
 last_stamp,last_point=state.accepted[-1];dt=(stamp-last_stamp)*1e-9;out["temporal_dt_s"]=dt
 if dt<=0:return out
 if dt<=args.reacquisition_gap_s and state.state=="TRACKING":
  chk=V1.temporal_check(point,stamp,state.accepted,args.max_speed_mps,args.max_innovation_m,args.reacquisition_gap_s)
  out.update(temporal_speed_mps=chk["temporal_speed_mps"],temporal_prediction_innovation_m=chk["temporal_prediction_innovation_m"],temporal_ok=chk["temporal_ok"])
  if chk["temporal_ok"]:state.accepted=(state.accepted+[(stamp,point.copy())])[-2:]
  return out
 if state.state!="REACQUIRING":state.state="REACQUIRING";state.provisional=[];out["reacquisition_started"]=1
 ok=True
 if state.provisional:
  ps,pp=state.provisional[-1];pdt=(stamp-ps)*1e-9;out["temporal_dt_s"]=pdt
  if pdt<=0:ok=False
  else:
   speed=float(np.linalg.norm(point-pp)/pdt);out["temporal_speed_mps"]=speed;ok=speed<=args.max_speed_mps
   if len(state.provisional)>=2:
    pps,ppp=state.provisional[-2];ddt=(ps-pps)*1e-9
    if ddt>0:
     innovation=float(np.linalg.norm(point-(pp+(pp-ppp)*(pdt/ddt))));out["temporal_prediction_innovation_m"]=innovation;ok=ok and innovation<=args.max_innovation_m
 if not ok:
  state.provisional=[(stamp,point.copy())];out.update(reacquisition_failed=1,provisional_count=1,temporal_state="REACQUIRING");return out
 state.provisional.append((stamp,point.copy()));out["provisional_count"]=len(state.provisional);out["temporal_state"]="REACQUIRING"
 if len(state.provisional)>=confirm:
  state.accepted=[state.provisional[-1]];state.provisional=[];state.state="TRACKING"
  out.update(reacquisition_confirmed=1,temporal_ok=1,temporal_state="TRACKING")
 return out

def decide_all(evidence,args):
 decisions=[];transitions=[];states={name:TemporalState() for name in SCHEMES}
 for ev in evidence:
  for name,cfg in SCHEMES.items():
   point,metrics,checks,reasons=spatial_decision(ev,cfg,args);state=states[name];before=state.state
   temporal={"temporal_state":state.state,"reacquisition_started":0,"provisional_count":0,"reacquisition_confirmed":0,"reacquisition_failed":0,"temporal_dt_s":math.nan,"temporal_speed_mps":math.nan,"temporal_prediction_innovation_m":math.nan,"temporal_ok":0}
   if not reasons:
    if cfg["reacquisition"]=="legacy":
     chk=V1.temporal_check(point,int(ev["target_timestamp_ns"]),state.accepted,args.max_speed_mps,args.max_innovation_m,args.reacquisition_gap_s)
     temporal.update(temporal_state="TRACKING",reacquisition_started=chk["reacquisition"],temporal_dt_s=chk["temporal_dt_s"],temporal_speed_mps=chk["temporal_speed_mps"],temporal_prediction_innovation_m=chk["temporal_prediction_innovation_m"],temporal_ok=chk["temporal_ok"])
     if chk["temporal_ok"]:state.accepted=(state.accepted+[(int(ev["target_timestamp_ns"]),point.copy())])[-2:]
    else:temporal=safe_temporal(point,int(ev["target_timestamp_ns"]),state,args,cfg["confirm"])
    if not temporal["temporal_ok"]:reasons.append("causal_temporal_or_reacquiring")
   accepted=not reasons
   row={k:v for k,v in ev.items() if k not in ("selected_measurements","ranked_metrics","median_metrics")}
   row.update({"rule_version":name,"final_position_x":point[0],"final_position_y":point[1],"final_position_method":cfg["method"],
              "residual_evaluation_position":"original_huber" if not cfg["recheck"] else cfg["method"],
              "min_validated_subsets":cfg["min_subsets"],**temporal,"accepted":int(accepted),"enters_alignment":int(accepted),"reject_reasons":";".join(reasons)})
   if metrics:row.update({"final_"+k:v for k,v in metrics.items()})
   decisions.append(row)
   if before!=state.state or temporal["reacquisition_started"] or temporal["reacquisition_confirmed"] or temporal["reacquisition_failed"]:
    transitions.append({"target_timestamp_ns":ev["target_timestamp_ns"],"rule_version":name,"state_before":before,"state_after":state.state,**temporal})
 return decisions,transitions

def accepted_records(decisions,name):
 seen=set();out=[]
 for row in decisions:
  if row["rule_version"]!=name or not row["accepted"] or row["source_combination"] in seen:continue
  seen.add(row["source_combination"]);copy=dict(row);copy.update(huber_x=row["final_position_x"],huber_y=row["final_position_y"],huber_converged=1);out.append(copy)
 return out

def enrich_alignment_fit(fit,records,trajectory,lever):
 if not fit.get("converged") or not records:return fit
 indices=np.asarray([int(x["trajectory_index"]) for x in records]);predicted=np.asarray([BASE.transform_tag(trajectory.positions[i],trajectory.quaternions[i],lever,fit) for i in indices])
 target=np.asarray([[float(x["huber_x"]),float(x["huber_y"])] for x in records]);errors=np.linalg.norm(predicted-target,axis=1)
 stamps=np.asarray([int(x["target_timestamp_ns"]) for x in records],dtype=np.int64)
 fit.update(actual_first_input_stamp_ns=int(stamps.min()),actual_last_input_stamp_ns=int(stamps.max()),
            actual_input_time_span_s=float((stamps.max()-stamps.min())*1e-9),
            p90_error_m=float(np.quantile(errors,.9)),p95_error_m=float(np.quantile(errors,.95)))
 return fit

def align_all(decisions,trajectory,lever):
 prefix=[];sliding=[]
 for name in SCHEMES:
  records=accepted_records(decisions,name)
  if not records:continue
  first,last=int(records[0]["target_timestamp_ns"]),int(records[-1]["target_timestamp_ns"])
  for sec in BASE.PREFIX_SECONDS:
   end=first+int(sec*1e9);window=[x for x in records if int(x["target_timestamp_ns"])<=end]
   for model in ("SE2","Sim2"):
    fit,_=BASE.fit_alignment(window,trajectory,lever,model,BASE.PRIMARY_METHOD,f"prefix_{sec}s",first,end,True);fit["rule_version"]=name;prefix.append(enrich_alignment_fit(fit,window,trajectory,lever))
  for sec in BASE.SLIDING_SECONDS:
   start=first
   while start<=last:
    end=start+int(sec*1e9);window=[x for x in records if start<=int(x["target_timestamp_ns"])<=end]
    for model in ("SE2","Sim2"):
     fit,_=BASE.fit_alignment(window,trajectory,lever,model,BASE.PRIMARY_METHOD,f"sliding_{sec}s",start,end,True);fit["rule_version"]=name;sliding.append(enrich_alignment_fit(fit,window,trajectory,lever))
    start+=int(BASE.SLIDING_STRIDE_SECONDS*1e9)
 return prefix,sliding

def yaw_stability_rows(sliding):
 out=[]
 groups=defaultdict(list)
 for row in sliding:
  if row.get("converged"):groups[(row["rule_version"],row["model"],row["fit_label"])].append(row)
 for key,rows in sorted(groups.items()):
  rows.sort(key=lambda x:int(x["start_stamp_ns"]));yaw=np.asarray([float(x["yaw_deg"]) for x in rows]);unwrapped=np.degrees(np.unwrap(np.radians(yaw)))
  delta=np.asarray([shortest_angle_difference_deg(a,b) for a,b in zip(yaw,yaw[1:])]);r=abs(np.mean(np.exp(1j*np.radians(yaw))))
  circular=math.degrees(math.sqrt(-2*math.log(r))) if 0<r<=1 else math.inf
  out.append({"rule_version":key[0],"model":key[1],"window":key[2],"window_count":len(rows),
   "raw_linear_yaw_std_deg":float(np.std(yaw)),"unwrapped_yaw_std_deg":float(np.std(unwrapped)),"circular_yaw_std_deg":circular,
   "adjacent_shortest_angle_median_deg":float(np.median(np.abs(delta))) if len(delta) else math.nan,
   "adjacent_shortest_angle_p90_deg":float(np.quantile(np.abs(delta),.9)) if len(delta) else math.nan,
   "adjacent_shortest_angle_p95_deg":float(np.quantile(np.abs(delta),.95)) if len(delta) else math.nan,
   "adjacent_shortest_angle_max_deg":float(np.max(np.abs(delta))) if len(delta) else math.nan})
 return out

def coverage_outputs(decisions):
 bins=[];gaps=[];anchors=[];combos=[];funnel=[]
 for name in SCHEMES:
  allrows=[x for x in decisions if x["rule_version"]==name];accepted=[x for x in allrows if x["accepted"]]
  stamps=np.asarray([int(x["target_timestamp_ns"]) for x in accepted],dtype=np.int64);diff=np.diff(stamps)*1e-9
  gaps.append({"rule_version":name,"accepted_count":len(accepted),"first_stamp_ns":int(stamps[0]) if len(stamps) else "","last_stamp_ns":int(stamps[-1]) if len(stamps) else "","covered_span_s":(stamps[-1]-stamps[0])*1e-9 if len(stamps)>1 else 0,
   "gap_median_s":float(np.median(diff)) if len(diff) else math.nan,"gap_p90_s":float(np.quantile(diff,.9)) if len(diff) else math.nan,"gap_p95_s":float(np.quantile(diff,.95)) if len(diff) else math.nan,"gap_max_s":float(np.max(diff)) if len(diff) else math.nan})
  if allrows:
   start=int(allrows[0]["target_timestamp_ns"])
   for width in (30,60):
    counts=Counter((int(x["target_timestamp_ns"])-start)//int(width*1e9) for x in accepted)
    total_bins=(int(allrows[-1]["target_timestamp_ns"])-start)//int(width*1e9)+1
    bins.extend({"rule_version":name,"bin_width_s":width,"bin_index":i,"start_stamp_ns":start+i*int(width*1e9),"accepted_count":counts[i]} for i in range(total_bins))
  ac=Counter(int(x["anchor_count"]) for x in accepted);anchors.extend({"rule_version":name,"anchor_count":k,"accepted_count":v} for k,v in sorted(ac.items()))
  cc=Counter(x["source_combination"] for x in accepted);combos.extend({"rule_version":name,"source_combination":k,"accepted_count":v} for k,v in sorted(cc.items()))
  rc=Counter(r for x in allrows for r in x["reject_reasons"].split(";") if r)
  funnel.append({"rule_version":name,"candidate_count":len(allrows),"accepted_count":len(accepted),"accepted_fraction":len(accepted)/len(allrows) if allrows else 0,"validated_subsets_ge1":sum(int(x["validated_subset_count"])>=1 for x in allrows),"validated_subsets_ge2":sum(int(x["validated_subset_count"])>=2 for x in allrows),"validated_subsets_ge3":sum(int(x["validated_subset_count"])>=3 for x in allrows)})
 return bins,gaps,anchors,combos,funnel

def legacy_check(decisions,legacy_dir):
 current={int(x["target_timestamp_ns"]):x for x in decisions if x["rule_version"]=="legacy_exact"}
 old={}
 with (legacy_dir/"uwb_positions_quality_decisions.csv").open(newline="") as f:
  for x in csv.DictReader(f):
   if x["scheme"]=="strict_causal_quality_gate":old[int(x["target_timestamp_ns"])]=x
 rows=[];mismatch=0
 for stamp,row in current.items():
  same=stamp in old and int(row["accepted"])==int(old[stamp]["accepted"])
  mismatch+=not same;rows.append({"target_timestamp_ns":stamp,"new_accepted":row["accepted"],"old_accepted":old.get(stamp,{}).get("accepted",""),"match":int(same)})
 return rows,{"old_count":len(old),"new_count":len(current),"old_accepted":sum(int(x["accepted"]) for x in old.values()),"new_accepted":sum(int(x["accepted"]) for x in current.values()),"acceptance_mismatch_count":mismatch}

def metric(values):
 a=np.asarray(list(values),float)
 if not len(a):return {"count":0,"mean":math.nan,"median":math.nan,"rmse":math.nan,"p90":math.nan,"p95":math.nan,"maximum":math.nan}
 return {"count":len(a),"mean":float(a.mean()),"median":float(np.median(a)),"rmse":float(np.sqrt(np.mean(a*a))),"p90":float(np.quantile(a,.9)),"p95":float(np.quantile(a,.95)),"maximum":float(a.max())}

def plot_alignment(path,fit,records,trajectory,lever,observations,overwrite):
 if path.exists() and not overwrite:raise FileExistsError(path)
 fig,ax=plt.subplots(figsize=(11,7));uwb=np.asarray([[x["huber_x"],x["huber_y"]] for x in records]);ax.scatter(uwb[:,0],uwb[:,1],s=5,label="accepted UWB positions")
 points=np.asarray([BASE.transform_tag(p,q,lever,fit) for p,q in zip(trajectory.positions,trajectory.quaternions)]);inside=trajectory.stamps<=int(fit["end_stamp_ns"])
 ax.plot(points[inside,0],points[inside,1],label="transformed VINS fitting interval");ax.plot(points[~inside,0],points[~inside,1],"--",label="transformed VINS after fit")
 for segment in range(13,17):
  xy=observations[segment]["map_xy"];ax.scatter(*xy,marker="x",s=60);ax.text(xy[0],xy[1],f"S{segment} post-fit truth")
 ax.set_title(f'{fit["rule_version"]} {fit["fit_label"]} {fit["model"]}; scale={fit["scale_map_per_vins"]:.6g}, yaw={fit["yaw_deg"]:.3f} deg, t=({fit["translation_x_m"]:.3f},{fit["translation_y_m"]:.3f})')
 ax.set_aspect("equal",adjustable="box");ax.grid(True);ax.legend();fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)

def write_csv(path,rows,fields=None):
 rows=list(rows);fields=fields or (list(rows[0]) if rows else ["empty"])
 with path.open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)

def prepare_output_directory(path,overwrite=False):
 if path.exists() and not overwrite:raise FileExistsError(path)
 path.mkdir(parents=True,exist_ok=True)

def frozen_quality_alignment_signature(decisions,prefix):
 """Signature intentionally excludes all stop-control truth and evaluation."""
 decision_part=tuple((x["target_timestamp_ns"],x["rule_version"],x["accepted"],x["reject_reasons"],
                      x["selected_subset"],x["final_position_method"],x["final_position_x"],x["final_position_y"]) for x in decisions)
 fit_part=tuple((x["rule_version"],x["fit_label"],x["model"],x.get("converged",0),
                x.get("scale_map_per_vins"),x.get("yaw_deg"),x.get("translation_x_m"),x.get("translation_y_m")) for x in prefix)
 return decision_part,fit_part

def main(argv=None):
 args=parser().parse_args(argv)
 paths={k:getattr(args,k.replace("-","_")) for k in ("trajectory","uwb","stops","controls","anchors","legacy-results")}
 for n,p in paths.items():
  if not p.is_file() and not (n=="legacy-results" and p.is_dir()):raise FileNotFoundError(f"{n}: {p}")
 prepare_output_directory(args.output_dir,args.overwrite)
 _,anchors,lever=BASE.load_anchors(args.anchors);trajectory,columns=BASE.load_trajectory(args.trajectory);measurements=BASE.load_uwb(args.uwb,anchors)
 baseline,*_=BASE.build_uwb_trajectory(trajectory,measurements,anchors,args.tag_height_m,args.max_age_s)
 evidence,subsets,rechecks=prepare_evidence(baseline,anchors,args.tag_height_m,args.validation_residual_m,args.max_age_s)
 decisions,transitions=decide_all(evidence,args);prefix,sliding=align_all(decisions,trajectory,lever)
 frozen_signature=frozen_quality_alignment_signature(decisions,prefix)
 legacy_rows,legacy_summary=legacy_check(decisions,args.legacy_results)
 if legacy_summary["acceptance_mismatch_count"]:raise RuntimeError(f"legacy_exact regression failed: {legacy_summary}")
 bins,gaps,anchor_counts,combos,funnel=coverage_outputs(decisions);yaw=yaw_stability_rows(sliding)
 # Truth isolation boundary: controls and stops are loaded only after all decisions and fits are frozen.
 stops=BASE.load_stops(args.stops);_,groups=BASE.load_controls(args.controls,lever);observations=BASE.stop_observations(trajectory,stops,groups,lever)
 if frozen_signature!=frozen_quality_alignment_signature(decisions,prefix):raise AssertionError("stop truth changed frozen quality/alignment")
 held=[]
 for fit in prefix:
  if not fit.get("converged"):continue
  ev=BASE.evaluate_fit(fit,trajectory,observations,lever)
  for scope,segments in [("S13_S16",range(13,17))]+[(f"S{x}",(x,)) for x in range(13,17)]:
   held.append({"rule_version":fit["rule_version"],"fit_label":fit["fit_label"],"model":fit["model"],"scope":scope,**metric(x["error_m"] for x in ev if int(x["segment_id"]) in segments)})
 closure=[]
 for a,b,label in ((7,13,"S7_S13"),(12,16,"S12_S16")):
  raw=float(np.linalg.norm(observations[a]["tag_mean"]-observations[b]["tag_mean"]));closure.append({"pair":label,"raw_vins_tag_closure_m":raw,"note":"fixed SE2 preserves this distance; Sim2 multiplies it by scale"})
 out=args.output_dir
 manifest=[]
 for n,p in paths.items():
  if p.is_file():manifest.append({"name":n,"path":str(p.resolve()),"size_bytes":p.stat().st_size,"sha256":BASE.sha256(p)})
 write_csv(out/"input_manifest.csv",manifest);write_csv(out/"legacy_reproduction_check.csv",legacy_rows)
 write_csv(out/"quality_decisions_per_update.csv",decisions);write_csv(out/"subset_validation_per_update.csv",subsets)
 write_csv(out/"final_position_recheck.csv",rechecks);write_csv(out/"reacquisition_state_transitions.csv",transitions)
 write_csv(out/"acceptance_funnel.csv",funnel);write_csv(out/"acceptance_by_time_bin.csv",bins);write_csv(out/"accepted_gap_statistics.csv",gaps)
 write_csv(out/"accepted_anchor_count_statistics.csv",anchor_counts);write_csv(out/"accepted_source_combination_statistics.csv",combos)
 window_obs=[{"rule_version":x["rule_version"],"fit_label":x["fit_label"],"model":x["model"],"start_stamp_ns":x["start_stamp_ns"],"end_stamp_ns":x["end_stamp_ns"],"pair_count":x.get("pair_count",0),"xy_span_m":x.get("uwb_motion_span_m",math.nan),"rank":x.get("centered_rank",0),"singular_values":x.get("centered_singular_values",""),"condition":x.get("centered_condition",math.nan),"valid":x.get("converged",0),"failure_reason":x.get("failure_reason","")} for x in prefix+sliding]
 write_csv(out/"window_observability_statistics.csv",window_obs);write_csv(out/"prefix_alignment_results.csv",prefix);write_csv(out/"sliding_window_alignment_results.csv",sliding)
 write_csv(out/"yaw_stability_statistics.csv",yaw);write_csv(out/"held_out_stop_statistics.csv",held);write_csv(out/"repeated_location_closure_statistics.csv",closure)
 comparison=[]
 for row in funnel:
  name=row["rule_version"];accepted=[x for x in decisions if x["rule_version"]==name and x["accepted"]]
  comparison.append({**row,**{"final_residual_"+k:v for k,v in metric(float(x["final_residual_rmse_m"]) for x in accepted).items()}})
 write_csv(out/"scheme_comparison.csv",comparison)
 reasons=[]
 for name in SCHEMES:
  c=Counter(r for x in decisions if x["rule_version"]==name for r in x["reject_reasons"].split(";") if r);reasons.extend({"rule_version":name,"reason":k,"count":v} for k,v in sorted(c.items()))
 write_csv(out/"rejected_reason_counts.csv",reasons)
 # OLS and Huber are evaluated at their own positions.
 solver_stats=[]
 for solver in ("ols","huber"):
  values=[]
  for ev in evidence:
   p=np.asarray([ev[f"{solver}_x"],ev[f"{solver}_y"]]);values.append(residual_geometry(p,ev["selected_measurements"],anchors,args.tag_height_m)["residual_rmse_m"])
  solver_stats.append({"solver":solver,"residual_evaluation_position":solver,"solver_objective":"least_squares range objective",**metric(values)})
 summary={"scope":"corrected causal UWB quality gating and short-window coordinate initialization","inputs":manifest,"thresholds":{k:getattr(args,k) for k in ("max_age_s","validation_residual_m","max_range_residual_m","max_condition","max_subset_dispersion_m","max_speed_mps","max_innovation_m","reacquisition_gap_s")},"rule_versions":SCHEMES,"baseline_attempts":len(baseline),"legacy_reproduction":legacy_summary,"solver_residual_statistics":solver_stats,"acceptance_funnel":funnel,"accepted_gap_statistics":gaps,"yaw_stability":yaw,"held_out_stop_statistics":held,"repeated_location_closure":closure,"truth_isolation":{"controls_loaded_after_decisions_and_fits":True,"S13_S16_used_for_quality_or_fit":False},"claim_boundary":"coordinate initialization only; no EKF, ESKF, factor graph, or online fusion"}
 (out/"validation_summary.yaml").write_text(yaml.safe_dump(BASE.yaml_plain(summary),sort_keys=False,allow_unicode=True))
 for name in ("corrected_safe_reacquisition_2","corrected_safe_reacquisition_3"):
  records=accepted_records(decisions,name)
  for model in ("SE2","Sim2"):
   fit=next((x for x in prefix if x["rule_version"]==name and x["fit_label"]=="prefix_180s" and x["model"]==model and x.get("converged")),None)
   if fit:plot_alignment(out/f"{name}_180s_{model.lower()}_vins_uwb_alignment.png",fit,records,trajectory,lever,observations,args.overwrite)
 # Additional diagnostic PNGs.
 def save(name,fn):fig,ax=plt.subplots(figsize=(10,6));fn(ax);fig.tight_layout();fig.savefig(out/name,dpi=150);plt.close(fig)
 save("acceptance_by_rule.png",lambda ax:ax.bar([x["rule_version"] for x in funnel],[x["accepted_fraction"] for x in funnel]))
 save("validated_subset_count_distribution.png",lambda ax:ax.hist([int(x["validated_subset_count"]) for x in evidence],bins=np.arange(8)-.5))
 save("yaw_stability_corrected.png",lambda ax:ax.bar(range(len(yaw)),[x["adjacent_shortest_angle_p95_deg"] for x in yaw]))
 save("accepted_gap_by_rule.png",lambda ax:ax.bar([x["rule_version"] for x in gaps],[x["gap_max_s"] for x in gaps]))
 print("output_dir",out);print("legacy",legacy_summary);[print("SCHEME",x) for x in comparison];[print("SOLVER",x) for x in solver_stats]

if __name__=="__main__":main()
