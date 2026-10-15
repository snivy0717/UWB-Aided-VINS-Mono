#!/usr/bin/env python3
"""Compare identical downstream localization/alignment for frozen text3 range gates."""
import argparse,csv,hashlib,importlib.util,math
from collections import Counter,defaultdict,deque
from pathlib import Path
from types import SimpleNamespace
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

HERE=Path(__file__).resolve().parent
def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
BASE=load_module("frozen_base",HERE/"validate_uwb_vio_short_window_trajectory_alignment.py")
V1=load_module("frozen_v1",HERE/"validate_uwb_quality_gated_trajectory_alignment.py")
V2=load_module("frozen_v2",HERE/"validate_uwb_quality_gated_trajectory_alignment_v2.py")
MAX_AGE=.24;TAG_HEIGHT=.3
SUBSET_ARGS=SimpleNamespace(max_range_residual_m=2.,max_condition=100.,max_subset_dispersion_m=2.,max_speed_mps=3.,max_innovation_m=3.,reacquisition_gap_s=1.)

def parser():
 p=argparse.ArgumentParser(description=__doc__)
 for n in ("frozen-results","uwb","trajectory","stops","controls","anchors","gate-tool","v2-tool","short-window-tool","output-dir"):p.add_argument("--"+n,required=True,type=Path)
 p.add_argument("--tag-height-m",type=float,default=.3);p.add_argument("--max-age-s",type=float,default=.24);p.add_argument("--overwrite",action="store_true");return p
def sha256(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def prepare_output(p,overwrite=False):
 if p.exists() and any(p.iterdir()) and not overwrite:raise FileExistsError(p)
 p.mkdir(parents=True,exist_ok=True)
def write_csv(p,rows,fields=None):
 rows=list(rows);fields=list(fields or [])
 for r in rows:
  for k in r:
   if k not in fields:fields.append(k)
 if not fields:fields=["status","reason"];rows=[{"status":"not_applicable","reason":"no rows"}]
 with p.open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
def load_csv(p):
 with p.open(newline="") as f:r=csv.DictReader(f);return r.fieldnames,list(r)
def semicolon(items):return ";".join(str(x) for x in items)

def read_frozen_decisions(path,summary):
 header,rows=load_csv(path);schemes=tuple(summary["schemes"]);grouped={s:[] for s in schemes}
 for r in rows:
  if r["scheme"] not in grouped:raise ValueError("decision contains non-frozen scheme")
  grouped[r["scheme"]].append({"source_csv_row":int(r["source_csv_row"]),"stamp_ns":int(r["timestamp_ns"]),"responder_id":int(r["responder_id"]),"measured_range_m":float(r["range_m"]),"range_error_m":float(r["precision_range_error_m"]),"noise":int(float(r["noise"])),"vpeak":int(float(r["vpeak"])),"snr_db":float(r["snr_db"]),"accepted":int(r["accepted"]),"reject_reasons":r["reject_reasons"],"temporal_state":r["temporal_state"]})
 expected={s:int(sum(x["accepted"] for x in grouped[s])) for s in schemes}
 return header,grouped,expected

def associate_scheme(trajectory,rows,max_age):
 rows=sorted(rows,key=lambda x:(x["stamp_ns"],x["source_csv_row"]));cursor=0;hist=defaultdict(lambda:deque(maxlen=4));out=[]
 for index,target0 in enumerate(trajectory.stamps):
  target=int(target0)
  while cursor<len(rows) and rows[cursor]["stamp_ns"]<=target:
   if rows[cursor]["accepted"]:hist[rows[cursor]["responder_id"]].append(rows[cursor])
   cursor+=1
  selected=[]
  for anchor in sorted(hist):
   source=hist[anchor][-1];age=(target-source["stamp_ns"])*1e-9
   if 0<=age<=max_age:selected.append({**source,"age_s":age})
  if any(x["stamp_ns"]>target or x["age_s"]>max_age for x in selected):raise AssertionError("causal association violated")
  out.append({"target_timestamp_ns":target,"trajectory_index":index,"anchor_count":len(selected),"responder_ids":semicolon(x["responder_id"] for x in selected),"source_timestamps_ns":semicolon(x["stamp_ns"] for x in selected),"source_rows":semicolon(x["source_csv_row"] for x in selected),"source_ages_s":semicolon(repr(x["age_s"]) for x in selected),"source_time_spread_s":((max(x["stamp_ns"] for x in selected)-min(x["stamp_ns"] for x in selected))*1e-9 if selected else math.nan),"source_combination":semicolon(f'{x["responder_id"]}:{x["stamp_ns"]}' for x in selected),"can_localize":int(len(selected)>=3),"cannot_localize_reason":"" if len(selected)>=3 else "fewer_than_three_accepted_anchors","selected":selected})
 return out

def solve_key(selected):return tuple((x["responder_id"],x["stamp_ns"],x["measured_range_m"]) for x in selected)
def all_huber_solution(selected,anchors,height,cache):
 key=("all",solve_key(selected))
 if key not in cache:cache[key]=BASE.solve_uwb_position(selected,anchors,height,"huber")
 return cache[key]
def subset_solution(selected,anchors,height,cache):
 key=("subset",solve_key(selected))
 if key in cache:return cache[key]
 sub,candidates,ranked,dmed,dp90,dmax=V1.subset_diagnostics(selected,anchors,height,2.)
 if candidates:
  points=np.asarray([x[1] for x in candidates]);point=np.median(points,axis=0);metrics=V2.residual_geometry(point,selected,anchors,height)
 else:point=np.array([math.nan,math.nan]);metrics=None
 reasons=[]
 if len(selected)<4:reasons.append("requires_four_anchors")
 if len(candidates)<2:reasons.append("fewer_than_two_validated_subsets")
 if not math.isfinite(dmax) or dmax>2.:reasons.append("subset_dispersion")
 if metrics:
  if metrics["residual_max_abs_m"]>2.:reasons.append("final_range_residual")
  if metrics["jacobian_rank"]!=2 or metrics["condition_number"]>100.:reasons.append("final_geometry")
 cache[key]={"subsets":sub,"validated_count":len(candidates),"point":point,"metrics":metrics,"dispersion_max_m":dmax,"spatial_ok":not reasons,"reasons":reasons}
 return cache[key]

def localize(scheme,associations,anchors,height,cache):
 rows=[];subrows=[];failures=[];state=V2.TemporalState()
 for a in associations:
  common={k:v for k,v in a.items() if k!="selected"};selected=a["selected"]
  if len(selected)<3:
   rows.append({"scheme":scheme,"mode":"all_available_huber",**common,"solver_success":0,"position_accepted":0,"failure_reason":a["cannot_localize_reason"]})
   rows.append({"scheme":scheme,"mode":"validated_subset_median",**common,"solver_success":0,"position_accepted":0,"failure_reason":a["cannot_localize_reason"]});continue
  fit=all_huber_solution(selected,anchors,height,cache);classification="three_anchor_screened_unverified" if len(selected)==3 else "four_or_more_all_available_unvalidated"
  row={"scheme":scheme,"mode":"all_available_huber",**common,"solver_success":int(fit["converged"]),"position_accepted":int(fit["converged"]),"position_classification":classification,"position_x":float(fit["point"][0]),"position_y":float(fit["point"][1]),"range_residual_rmse_m":fit["rmse"],"range_residual_max_m":fit["maximum_abs"],"condition":fit["condition"],"gdop":fit["gdop"],"failure_reason":"" if fit["converged"] else fit["message"]};rows.append(row)
  if not fit["converged"]:failures.append(row)
  if len(selected)<4:
   rows.append({"scheme":scheme,"mode":"validated_subset_median",**common,"solver_success":0,"position_accepted":0,"failure_reason":"requires_four_anchors"});continue
  subfit=subset_solution(selected,anchors,height,cache)
  for sr in subfit["subsets"]:subrows.append({"scheme":scheme,"target_timestamp_ns":a["target_timestamp_ns"],"source_combination":a["source_combination"],**sr})
  temporal={"temporal_ok":0,"temporal_state":state.state,"reacquisition_started":0,"reacquisition_confirmed":0,"reacquisition_failed":0,"temporal_speed_mps":math.nan,"temporal_prediction_innovation_m":math.nan}
  reasons=list(subfit["reasons"])
  if subfit["spatial_ok"]:temporal=V2.safe_temporal(subfit["point"],a["target_timestamp_ns"],state,SUBSET_ARGS,2);reasons += ([] if temporal["temporal_ok"] else ["safe_reacquisition_or_temporal"])
  metrics=subfit["metrics"] or {}
  rows.append({"scheme":scheme,"mode":"validated_subset_median",**common,"solver_success":int(subfit["metrics"] is not None),"position_accepted":int(not reasons),"position_classification":"independently_validated_four_or_more" if not reasons else "rejected","position_x":float(subfit["point"][0]),"position_y":float(subfit["point"][1]),"validated_subset_count":subfit["validated_count"],"subset_dispersion_max_m":subfit["dispersion_max_m"],"range_residual_rmse_m":metrics.get("residual_rmse_m",math.nan),"range_residual_max_m":metrics.get("residual_max_abs_m",math.nan),"condition":metrics.get("condition_number",math.nan),"failure_reason":semicolon(reasons),**temporal})
 return rows,subrows,failures

def add_jump(rows):
 last={}
 for r in rows:
  key=(r["scheme"],r["mode"]);r.update(position_dt_s=math.nan,position_jump_m=math.nan,position_speed_mps=math.nan)
  if not r.get("position_accepted"):continue
  p=np.array([r["position_x"],r["position_y"]]);stamp=r["target_timestamp_ns"]
  if key in last:
   dt=(stamp-last[key][0])*1e-9;j=float(np.linalg.norm(p-last[key][1]));r.update(position_dt_s=dt,position_jump_m=j,position_speed_mps=j/dt if dt>0 else math.nan)
  last[key]=(stamp,p)

def metric(values):
 a=np.asarray([x for x in values if math.isfinite(float(x))],float)
 if not len(a):return {"count":0,"mean":math.nan,"median":math.nan,"rmse":math.nan,"p90":math.nan,"p95":math.nan,"p99":math.nan,"maximum":math.nan}
 return {"count":len(a),"mean":float(a.mean()),"median":float(np.median(a)),"rmse":float(np.sqrt(np.mean(a*a))),"p90":float(np.quantile(a,.9)),"p95":float(np.quantile(a,.95)),"p99":float(np.quantile(a,.99)),"maximum":float(a.max())}
def location_record(r):
 q=dict(r);q.update(huber_x=r["position_x"],huber_y=r["position_y"],huber_converged=1);return q
def dedup_positions(rows):
 seen=set();out=[]
 for r in rows:
  if not r.get("position_accepted") or not r.get("source_combination") or r["source_combination"] in seen:continue
  seen.add(r["source_combination"]);out.append(location_record(r))
 return out
def fit_alignments(localizations,trajectory,lever):
 prefix=[];sliding=[]
 for scheme in sorted(set(x["scheme"] for x in localizations)):
  for mode in ("all_available_huber","validated_subset_median"):
   records=dedup_positions([x for x in localizations if x["scheme"]==scheme and x["mode"]==mode]);
   if not records:continue
   first,last=records[0]["target_timestamp_ns"],records[-1]["target_timestamp_ns"]
   for sec in (30,60,120,180):
    end=first+int(sec*1e9);window=[x for x in records if x["target_timestamp_ns"]<=end]
    for model in ("SE2","Sim2"):
     fit,_=BASE.fit_alignment(window,trajectory,lever,model,BASE.PRIMARY_METHOD,f"prefix_{sec}s",first,end,True);fit.update(scheme=scheme,localization_mode=mode,diagnostic_only=1);prefix.append(fit)
   start=first
   while start<=last:
    end=start+60_000_000_000;window=[x for x in records if start<=x["target_timestamp_ns"]<=end]
    for model in ("SE2","Sim2"):
     fit,_=BASE.fit_alignment(window,trajectory,lever,model,BASE.PRIMARY_METHOD,"sliding_60s",start,end,True);fit.update(scheme=scheme,localization_mode=mode,diagnostic_only=1);sliding.append(fit)
    start+=60_000_000_000
 return prefix,sliding
def shortest(a,b):return (b-a+180)%360-180
def stability(sliding):
 out=[]
 for key in sorted(set((x["scheme"],x["localization_mode"],x["model"]) for x in sliding)):
  q=sorted([x for x in sliding if (x["scheme"],x["localization_mode"],x["model"])==key],key=lambda x:x["start_stamp_ns"]);valid=[x for x in q if x.get("converged")]
  y=np.array([x["yaw_deg"] for x in valid]);dy=np.array([shortest(y[i-1],y[i]) for i in range(1,len(y))]);sc=np.array([x["scale_map_per_vins"] for x in valid]);tr=np.array([[x["translation_x_m"],x["translation_y_m"]] for x in valid]);dt=np.linalg.norm(np.diff(tr,axis=0),axis=1) if len(tr)>1 else []
  out.append({"scheme":key[0],"localization_mode":key[1],"model":key[2],"total_windows":len(q),"valid_windows":len(valid),"scale_min":min(sc,default=math.nan),"scale_max":max(sc,default=math.nan),"scale_std":np.std(sc) if len(sc) else math.nan,"scale_boundary_count":sum(x.get("scale_boundary_reached",0) for x in q),"circular_yaw_std_deg":math.degrees(math.sqrt(max(0,-2*math.log(max(1e-15,abs(np.mean(np.exp(1j*np.radians(y))))))))) if len(y) else math.nan,"adjacent_yaw_median_deg":np.median(np.abs(dy)) if len(dy) else math.nan,"adjacent_yaw_p95_deg":np.quantile(np.abs(dy),.95) if len(dy) else math.nan,"adjacent_yaw_max_deg":max(np.abs(dy),default=math.nan),"translation_change_median_m":np.median(dt) if len(dt) else math.nan,"translation_change_p95_m":np.quantile(dt,.95) if len(dt) else math.nan,"translation_change_max_m":max(dt,default=math.nan)})
 return out

def plot_series(path,groups,x,y,title):
 fig,ax=plt.subplots(figsize=(11,6))
 for label,rows in groups.items():
  q=[]
  for r in rows:
   try:v=float(r.get(y,math.nan))
   except (TypeError,ValueError):continue
   if math.isfinite(v):q.append((r,v))
  ax.scatter([r[x]*1e-9 for r,_ in q],[v for _,v in q],s=3,label=label,alpha=.5)
 ax.set_title(title);ax.set_xlabel("timestamp s");ax.set_ylabel(y);ax.grid();ax.legend(fontsize=7);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)

def main(argv=None):
 a=parser().parse_args(argv);prepare_output(a.output_dir,a.overwrite)
 paths={n:getattr(a,n.replace("-","_")) for n in ("uwb","trajectory","stops","controls","anchors","gate-tool","v2-tool","short-window-tool")}
 for p in paths.values():
  if not p.is_file():raise FileNotFoundError(p)
 summary_path=a.frozen_results/"validation_summary.yaml";decisions_path=a.frozen_results/"range_gate_decisions_per_measurement.csv";params_path=a.frozen_results/"frozen_gate_signature.yaml"
 for p in (summary_path,decisions_path,params_path):
  if not p.is_file():raise FileNotFoundError(p)
 frozen_summary=yaml.safe_load(summary_path.read_text());decision_header,by_scheme,accepted_counts=read_frozen_decisions(decisions_path,frozen_summary)
 reported={x["scheme"]:x for x in frozen_summary["measurement_metrics"]
           if x["role"]=="evaluation" and x["scheme"] in by_scheme}
 for s in frozen_summary["schemes"]:
  if len(by_scheme[s])!=25159:raise RuntimeError(f"{s}: decision row count mismatch")
 # Reproduction compares full-timeline accepted counts against the saved decision file itself and evaluation metrics against summary.
 reproduction=[{"scheme":s,"decision_count":len(by_scheme[s]),"accepted_count":accepted_counts[s],
                "summary_evaluation_count":reported[s]["count"],
                "summary_evaluation_normal_retention":reported[s]["normal_retention"],
                "summary_evaluation_severe_recall":reported[s]["severe_recall"],
                "summary_evaluation_extreme_recall":reported[s]["extreme_recall"]}
               for s in frozen_summary["schemes"]]
 trajectory,trajectory_columns=BASE.load_trajectory(a.trajectory);_,anchors,lever=BASE.load_anchors(a.anchors)
 associations={};status_assoc=associate_scheme(trajectory,by_scheme["status_only"],a.max_age_s)
 raw_counts={x["target_timestamp_ns"]:x["anchor_count"] for x in status_assoc}
 association_rows=[]
 for scheme in frozen_summary["schemes"]:
  associations[scheme]=associate_scheme(trajectory,by_scheme[scheme],a.max_age_s)
  for x in associations[scheme]:association_rows.append({"scheme":scheme,**{k:v for k,v in x.items() if k!="selected"},"raw_available_anchor_count":raw_counts[x["target_timestamp_ns"]],"gating_reduced_anchor_count":raw_counts[x["target_timestamp_ns"]]-x["anchor_count"]})
 cache={};localizations=[];subsets=[];failures=[]
 for scheme in frozen_summary["schemes"]:
  r,s,f=localize(scheme,associations[scheme],anchors,a.tag_height_m,cache);localizations+=r;subsets+=s;failures+=f
 add_jump(localizations)
 # Freeze every gate, association, localization and alignment before loading stop truth.
 prefix,sliding=fit_alignments(localizations,trajectory,lever);frozen_signature=hashlib.sha256(str([(x["scheme"],x["mode"],x["target_timestamp_ns"],x.get("position_accepted"),x.get("position_x"),x.get("position_y")) for x in localizations]).encode()).hexdigest()
 stops=BASE.load_stops(a.stops);_,groups=BASE.load_controls(a.controls,lever);obs=BASE.stop_observations(trajectory,stops,groups,lever)
 stop_eval=[]
 for r in localizations:
  if not r.get("position_accepted"):continue
  stamp=r["target_timestamp_ns"]
  seg=next((s for s in range(6,17) if int(stops[s]["start_timestamp"])<=stamp<=int(stops[s]["end_timestamp"])),None)
  if seg:
   err=float(np.linalg.norm(np.array([r["position_x"],r["position_y"]])-obs[seg]["map_xy"]));stop_eval.append({"scheme":r["scheme"],"mode":r["mode"],"segment_id":seg,"role":"development" if seg<=12 else "evaluation","target_timestamp_ns":stamp,"anchor_count":r["anchor_count"],"position_error_m":err})
 if frozen_signature!=hashlib.sha256(str([(x["scheme"],x["mode"],x["target_timestamp_ns"],x.get("position_accepted"),x.get("position_x"),x.get("position_y")) for x in localizations]).encode()).hexdigest():raise AssertionError("truth leakage")
 per_seg=[]
 for key in sorted(set((x["scheme"],x["mode"],x["segment_id"]) for x in stop_eval)):
  q=[x for x in stop_eval if (x["scheme"],x["mode"],x["segment_id"])==key];per_seg.append({"scheme":key[0],"mode":key[1],"segment_id":key[2],**metric(x["position_error_m"] for x in q),"error_gt2":sum(x["position_error_m"]>2 for x in q),"error_gt5":sum(x["position_error_m"]>5 for x in q),"error_gt10":sum(x["position_error_m"]>10 for x in q)})
 coverage=[];gapstats=[];jumpstats=[];three=[];validated=[]
 base_localizable=sum(x["anchor_count"]>=3 for x in status_assoc)
 for scheme in frozen_summary["schemes"]:
  assoc=associations[scheme];dist=Counter(x["anchor_count"] for x in assoc);allpos=[x for x in localizations if x["scheme"]==scheme and x["mode"]=="all_available_huber" and x.get("position_accepted")];vpos=[x for x in localizations if x["scheme"]==scheme and x["mode"]=="validated_subset_median" and x.get("position_accepted")]
  stamps=np.array([x["target_timestamp_ns"] for x in allpos]);gaps=np.diff(stamps)*1e-9
  coverage.append({"scheme":scheme,"retained_measurement_count":accepted_counts[scheme],**{f"anchor_count_{i}":dist[i] for i in range(7)},"localizable_updates":sum(x["anchor_count"]>=3 for x in assoc),"three_anchor_updates":sum(x["anchor_count"]==3 for x in assoc),"four_or_more_updates":sum(x["anchor_count"]>=4 for x in assoc),"validated_subset_successes":len(vpos),"lost_localizable_vs_status":base_localizable-sum(x["anchor_count"]>=3 for x in assoc)})
  gapstats.append({"scheme":scheme,**metric(gaps)})
  for mode,pos in (("all_available_huber",allpos),("validated_subset_median",vpos)):
   js=[x["position_jump_m"] for x in pos];jumpstats.append({"scheme":scheme,"mode":mode,**metric(js),"jump_gt2":sum(x>2 for x in js if math.isfinite(x)),"jump_gt5":sum(x>5 for x in js if math.isfinite(x)),"jump_gt10":sum(x>10 for x in js if math.isfinite(x)),"jump_gt20":sum(x>20 for x in js if math.isfinite(x))})
   for n,label in ((3,"three"),(4,"four_or_more")):
    q=[x for x in pos if (x["anchor_count"]==3 if n==3 else x["anchor_count"]>=4)];truth=[z for z in stop_eval if z["scheme"]==scheme and z["mode"]==mode and (z["anchor_count"]==3 if n==3 else z["anchor_count"]>=4)];target=three if n==3 else validated;target.append({"scheme":scheme,"mode":mode,"anchor_group":label,"update_count":len(q),"stop_evaluation_count":len(truth),**{"stop_error_"+k:v for k,v in metric(x["position_error_m"] for x in truth).items()},"jump_gt5":sum(x.get("position_jump_m",0)>5 for x in q)})
 align_stability=stability(sliding)
 held=[]
 for fit in prefix:
  if not fit.get("converged"):continue
  ev=BASE.evaluate_fit(fit,trajectory,obs,lever)
  for scope,segs in [("S13_S16",range(13,17))]+[(f"S{s}",(s,)) for s in range(13,17)]:
   q=[x["error_m"] for x in ev if int(x["segment_id"]) in segs];held.append({"scheme":fit["scheme"],"mode":fit["localization_mode"],"fit_label":fit["fit_label"],"model":fit["model"],"scope":scope,**metric(q)})
 closure=[]
 for pair,u,v in (("S7_S13",7,13),("S12_S16",12,16)):
  for fit in prefix:
   if not fit.get("converged"):continue
   closure.append({"pair":pair,"scheme":fit["scheme"],"mode":fit["localization_mode"],"fit_label":fit["fit_label"],"model":fit["model"],"raw_vins_tag_closure_m":float(np.linalg.norm(obs[u]["tag_mean"]-obs[v]["tag_mean"])),"aligned_closure_m":float(np.linalg.norm(obs[u]["tag_mean"]-obs[v]["tag_mean"]))*fit["scale_map_per_vins"]})
 # Trace the six known development anchor-106 severe measurements missed by the physical gate.
 stop_header,stoprows=load_csv(a.frozen_results/"development_measurements.csv");leaks=[x for x in stoprows if int(x["responder_id"])==106 and abs(float(x["signed_error_m"]))>5]
 physical={x["source_csv_row"]:x for x in by_scheme["temporal_physical_only"]};leaks=[x for x in leaks if physical.get(int(x["source_csv_row"]),{}).get("accepted")]
 leaktrace=[]
 for source in leaks:
  sr=int(source["source_csv_row"])
  for r in localizations:
   if r["scheme"]=="temporal_physical_only" and str(sr) in str(r.get("source_rows","")).split(";"):
    leaktrace.append({"source_csv_row":sr,"source_timestamp_ns":source["uwb_timestamp_ns"],"signed_range_error_m":source["signed_error_m"],**{k:r.get(k,"") for k in ("target_timestamp_ns","mode","anchor_count","responder_ids","position_accepted","position_x","position_y","range_residual_max_m","validated_subset_count","failure_reason")}})
 s13_start=int(stops[13]["start_timestamp"]);s13_end=int(stops[13]["end_timestamp"]);s13_xy=obs[13]["map_xy"]
 s13_sources=[x for x in by_scheme["status_only"] if s13_start<=x["stamp_ns"]<=s13_end and x["responder_id"] in (103,104)]
 s13_bad=set()
 for x in s13_sources:
  anchor=anchors[x["responder_id"]]
  expected=math.sqrt(float(np.sum((s13_xy-anchor[:2])**2))+(a.tag_height_m-anchor[2])**2)
  if abs(x["measured_range_m"]-expected)>5:s13_bad.add(x["source_csv_row"])
 s13trace=[]
 for scheme in frozen_summary["schemes"]:
  decision={x["source_csv_row"]:x for x in by_scheme[scheme]}
  for sr in sorted(s13_bad):
   x=decision[sr];uses=[r for r in association_rows if r["scheme"]==scheme and str(sr) in r["source_rows"].split(";")]
   s13trace.append({"scheme":scheme,"source_csv_row":sr,"responder_id":x["responder_id"],"source_stamp_ns":x["stamp_ns"],"range_gate_accepted":x["accepted"],"reject_reasons":x["reject_reasons"],"association_use_count":len(uses),"minimum_associated_anchor_count":min([u["anchor_count"] for u in uses],default=""),"maximum_source_age_s":max([max(map(float,u["source_ages_s"].split(";"))) for u in uses],default="")})
 out=a.output_dir;manifest=[]
 for name,p in {**paths,"frozen_summary":summary_path,"frozen_decisions":decisions_path,"frozen_parameters":params_path}.items():manifest.append({"name":name,"path":str(p.resolve()),"size_bytes":p.stat().st_size,"sha256":sha256(p)})
 write_csv(out/"input_manifest.csv",manifest);write_csv(out/"frozen_gate_reproduction.csv",reproduction);write_csv(out/"association_per_vins_update.csv",association_rows);write_csv(out/"anchor_count_per_update.csv",[{k:v for k,v in x.items() if k in ("scheme","target_timestamp_ns","anchor_count","raw_available_anchor_count","gating_reduced_anchor_count","can_localize","cannot_localize_reason")} for x in association_rows]);write_csv(out/"localization_per_update.csv",localizations);write_csv(out/"localization_solver_failures.csv",failures);write_csv(out/"three_anchor_statistics.csv",three);write_csv(out/"validated_subset_statistics.csv",validated);write_csv(out/"subset_validation_per_update.csv",subsets);write_csv(out/"localization_coverage_statistics.csv",coverage);write_csv(out/"localization_gap_statistics.csv",gapstats);write_csv(out/"localization_jump_statistics.csv",jumpstats);write_csv(out/"localization_stop_evaluation.csv",stop_eval);write_csv(out/"per_segment_localization_statistics.csv",per_seg);write_csv(out/"anchor_106_leakage_trace.csv",leaktrace);write_csv(out/"s13_103_104_trace.csv",s13trace);write_csv(out/"prefix_alignment_results.csv",prefix);write_csv(out/"sliding_alignment_results.csv",sliding);write_csv(out/"alignment_stability_statistics.csv",align_stability);write_csv(out/"held_out_alignment_stop_statistics.csv",held);write_csv(out/"repeated_location_closure_statistics.csv",closure);write_csv(out/"scheme_comparison.csv",coverage)
 summary={"scope":"diagnostic downstream comparison; not deployment approval","inputs":manifest,"decision_header":decision_header,"frozen_rule_version":yaml.safe_load(params_path.read_text())["rule_version"],"schemes":frozen_summary["schemes"],"accepted_counts":accepted_counts,"association":{"latest_past_only":True,"history_size":4,"max_age_s":a.max_age_s,"future_source_count":0},"localization_thresholds":{"held_out_residual_m":2.,"final_max_residual_m":2.,"max_condition":100.,"max_subset_dispersion_m":2.,"min_validated_subsets":2,"position_temporal":"v2 safe_reacquisition_2"},"coverage":coverage,"jump_statistics":jumpstats,"three_anchor_statistics":three,"validated_subset_statistics":validated,"alignment_stability":align_stability,"truth_isolation":{"localization_and_alignment_frozen_before_control_truth":True,"S13_S16_used_to_select_gate_or_transform":False},"comparison_boundaries":"range gating, association, 2D localization, coordinate initialization, dynamic correction and fusion are distinct stages"};(out/"validation_summary.yaml").write_text(yaml.safe_dump(BASE.yaml_plain(summary),sort_keys=False,allow_unicode=True))
 major=("status_only","temporal_physical_only","quality_only","temporal_and_quality","causal_combined","causal_combined_recovery3")
 plot_series(out/"anchor_count_over_time_by_scheme.png",{s:[x for x in association_rows if x["scheme"]==s] for s in major},"target_timestamp_ns","anchor_count","Associated anchors")
 fig,ax=plt.subplots(figsize=(10,5));ax.bar([x["scheme"] for x in coverage],[x["localizable_updates"] for x in coverage]);ax.tick_params(axis="x",rotation=70);fig.tight_layout();fig.savefig(out/"localization_coverage_by_scheme.png",dpi=150);plt.close(fig)
 selected={s:[x for x in localizations if x["scheme"]==s and x["mode"]=="all_available_huber" and x.get("position_accepted")] for s in major};plot_series(out/"localization_jump_comparison.png",selected,"target_timestamp_ns","position_jump_m","Position jumps")
 fig,ax=plt.subplots();
 for s in ("status_only","temporal_physical_only","causal_combined"):
  q=selected[s];ax.scatter([x["position_x"] for x in q],[x["position_y"] for x in q],s=2,label=s,alpha=.3)
 ax.set_aspect("equal");ax.legend();fig.tight_layout();fig.savefig(out/"raw_vs_gated_position_scatter.png",dpi=150);plt.close(fig)
 plot_series(out/"three_vs_four_anchor_positions.png",{"3 anchors":[x for x in localizations if x.get("position_accepted") and x["anchor_count"]==3],"4+ anchors":[x for x in localizations if x.get("position_accepted") and x["anchor_count"]>=4]},"target_timestamp_ns","position_y","Three versus four anchors")
 fig,ax=plt.subplots(figsize=(12,5));
 for s in major:
  q=[x for x in per_seg if x["scheme"]==s and x["mode"]=="all_available_huber"];ax.plot([x["segment_id"] for x in q],[x["rmse"] for x in q],marker="o",label=s)
 ax.legend(fontsize=7);ax.set_xlabel("segment");ax.set_ylabel("position RMSE m");fig.tight_layout();fig.savefig(out/"stop_position_error_by_scheme.png",dpi=150);plt.close(fig)
 plot_series(out/"anchor_106_leakage.png",{"106 leakage":leaktrace},"target_timestamp_ns","position_y","Anchor 106 leakage")
 plot_series(out/"s13_103_104_localization.png",{"S13 sources":s13trace},"source_stamp_ns","range_gate_accepted","S13 103/104 decisions")
 for fname,field in (("sliding_yaw_comparison.png","yaw_deg"),("sliding_scale_comparison.png","scale_map_per_vins"),("sliding_translation_comparison.png","translation_x_m")):
  plot_series(out/fname,{s:[x for x in sliding if x["scheme"]==s and x.get("converged")] for s in major},"start_stamp_ns",field,field)
 plot_series(out/"prefix_transform_comparison.png",{s:[x for x in prefix if x["scheme"]==s and x.get("converged")] for s in major},"end_stamp_ns","yaw_deg","Prefix yaw")
 for s in major:
  for model in ("SE2","Sim2"):
   fit=next((x for x in prefix if x["scheme"]==s and x["localization_mode"]=="validated_subset_median" and x["fit_label"]=="prefix_180s" and x["model"]==model and x.get("converged")),None)
   fig,ax=plt.subplots(figsize=(8,6));
   if fit:
    q=dedup_positions([x for x in localizations if x["scheme"]==s and x["mode"]=="validated_subset_median" and x["target_timestamp_ns"]<=fit["end_stamp_ns"]]);ax.scatter([x["position_x"] for x in q],[x["position_y"] for x in q],s=4,label="validated UWB");pts=np.asarray([BASE.transform_tag(p,q0,lever,fit) for p,q0 in zip(trajectory.positions,trajectory.quaternions)]);ax.plot(pts[:,0],pts[:,1],label="transformed VINS");ax.legend();ax.set_aspect("equal")
   else:ax.text(.5,.5,"invalid or unavailable 180 s fit",ha="center")
   fig.tight_layout();fig.savefig(out/f'{s}_validated_subset_180s_{model.lower()}_alignment.png',dpi=150);plt.close(fig)
 print("output_dir",out);print("accepted_counts",accepted_counts);print("coverage",coverage);print("jumps",jumpstats)
if __name__=="__main__":main()
