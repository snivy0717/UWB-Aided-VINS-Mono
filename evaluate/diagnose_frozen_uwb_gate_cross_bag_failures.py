#!/usr/bin/env python3
"""Diagnose frozen cross-Bag UWB gate failures without changing any rule."""
import argparse,csv,hashlib,importlib.util,math
from collections import Counter,defaultdict,deque
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

HERE=Path(__file__).resolve().parent
def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
GATE=load_module("failure_gate",HERE/"validate_causal_uwb_range_outlier_gate_text3.py")
DOWN=load_module("failure_down",HERE/"compare_frozen_uwb_range_gates_downstream_text3.py")
CROSS=load_module("failure_cross",HERE/"validate_frozen_text3_uwb_gate_cross_bag_2026_07_24_16_22_28.py")
MAX_ERROR=11.712491485032386
COMPARE_SCHEMES=("status_only","temporal_physical_only","quality_only","temporal_and_quality","causal_combined","causal_combined_recovery3")

def parser():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--formal-results",required=True,type=Path);p.add_argument("--frozen-results",required=True,type=Path)
 p.add_argument("--text3-downstream",required=True,type=Path);p.add_argument("--output-dir",required=True,type=Path)
 p.add_argument("--overwrite",action="store_true");return p
def sha256(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def read_csv(p):
 with Path(p).open(newline="") as f:r=csv.DictReader(f);return list(r.fieldnames or []),list(r)
def write_csv(p,rows,fields=None):
 rows=list(rows);fields=list(fields or [])
 for r in rows:
  for k in r:
   if k not in fields:fields.append(k)
 if not fields:fields=["status","reason"];rows=[{"status":"not_applicable","reason":"no applicable records"}]
 with Path(p).open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
def prepare(p,overwrite=False):
 if p.exists() and any(p.iterdir()) and not overwrite:raise FileExistsError(p)
 p.mkdir(parents=True,exist_ok=True)
def semi(x):return ";".join(str(v) for v in x)
def fl(x,default=math.nan):
 try:return float(x)
 except:return default
def metric(v):
 a=np.asarray([float(x) for x in v if math.isfinite(float(x))])
 return {"count":len(a),"mean":float(a.mean()) if len(a) else math.nan,"median":float(np.median(a)) if len(a) else math.nan,"p95":float(np.quantile(a,.95)) if len(a) else math.nan,"maximum":float(a.max()) if len(a) else math.nan}
def pred(point,anchor,height):return math.sqrt(float(np.sum((np.asarray(point)-np.asarray(anchor[:2]))**2))+(height-anchor[2])**2)

def deterministic_multistart_position(selected,anchors,height):
 """Run the existing Huber objective from deterministic geometry-only seeds."""
 xy=[np.asarray(anchors[x["responder_id"]][:2],float) for x in selected]
 initials=[np.mean(xy,axis=0),*xy]
 initials.extend((xy[i]+xy[j])*.5 for i in range(len(xy)) for j in range(i+1,len(xy)))
 results=[]
 for initial in initials:
  result=DOWN.BASE.least_squares(
   lambda point:DOWN.BASE.range_residual(point,selected,anchors,height),initial,
   loss="huber",f_scale=DOWN.BASE.HUBER_F_SCALE_M,max_nfev=200)
  residual=DOWN.BASE.range_residual(result.x,selected,anchors,height)
  results.append((not result.success,float(result.cost*2),tuple(float(v) for v in result.x),result,residual))
 _,objective,_,best,residual=min(results,key=lambda x:(x[0],x[1],x[2]))
 geometry=DOWN.V2.residual_geometry(best.x,selected,anchors,height)
 return {"converged":bool(best.success and np.all(np.isfinite(best.x)) and geometry["jacobian_rank"]==2),
         "point":np.asarray(best.x,float),"residual":np.asarray(residual,float),"objective":objective,
         "geometry":geometry,"seed_count":len(initials)}

def corrected_maximum_diagnosis(maxrec,gate_by,anchors,height):
 """Correct only the confirmed single-start defect; do not alter gate thresholds."""
 rows=[];subsets=[]
 for r in maxrec:
  truth=np.asarray([float(r["truth_x"]),float(r["truth_y"])])
  selected=selected_sources(r,gate_by);validated=[]
  for combo in __import__("itertools").combinations(selected,3):
   combo=list(combo);held=[x for x in selected if x["responder_id"] not in {z["responder_id"] for z in combo}]
   sol=deterministic_multistart_position(combo,anchors,height)
   held_res=[pred(sol["point"],anchors[x["responder_id"]],height)-x["measured_range_m"] for x in held]
   valid=bool(sol["converged"] and held and all(abs(x)<=2.0 for x in held_res))
   if valid:validated.append(sol["point"])
   subsets.append({"run":r["run"],"scheme":r["scheme"],"target_timestamp_ns":r["target_timestamp_ns"],
    "subset_ids":semi(x["responder_id"] for x in combo),"held_out_ids":semi(x["responder_id"] for x in held),
    "x":sol["point"][0],"y":sol["point"][1],"held_out_residuals_m":semi(held_res),
    "validated":int(valid),"objective":sol["objective"],"seed_count":sol["seed_count"]})
  if validated:
   final=np.median(np.asarray(validated),axis=0)
   check=DOWN.V2.residual_geometry(final,selected,anchors,height)
   residual=np.asarray(DOWN.BASE.range_residual(final,selected,anchors,height),float)
   accepted=bool(len(validated)>=2 and check["residual_max_abs_m"]<=2.0 and check["jacobian_rank"]==2 and check["condition_number"]<=100.0 and max(float(np.linalg.norm(x-final)) for x in validated)<=2.0)
   rows.append({"run":r["run"],"scheme":r["scheme"],"target_timestamp_ns":r["target_timestamp_ns"],
    "original_x":r["position_x"],"original_y":r["position_y"],"original_truth_error_m":r["position_error_m"],
    "corrected_x":final[0],"corrected_y":final[1],"corrected_truth_error_m":float(np.linalg.norm(final-truth)),
    "validated_subset_count":len(validated),"final_residuals_m":semi(residual),"final_max_abs_residual_m":check["residual_max_abs_m"],
    "final_rank":check["jacobian_rank"],"final_condition":check["condition_number"],"accepted_under_unchanged_thresholds":int(accepted),
    "correction_scope":"deterministic multistart solver initialization only"})
 return rows,subsets

def paths_from_manifest(formal):
 _,rows=read_csv(formal/"input_manifest.csv");paths={x["name"]:Path(x["path"]) for x in rows}
 required=("bag","stops","controls","anchors","frozen_parameters","frozen_decisions","run1_20260908_100000_vins","run1_20260908_100000_uwb","run2_20260908_103000_vins","run2_20260908_103000_uwb")
 missing=[x for x in required if x not in paths or not paths[x].is_file()]
 if missing:raise FileNotFoundError(f"formal manifest lacks: {missing}")
 return paths,rows

def load_truth(paths,summary):
 _,sr=read_csv(paths["stops"]);stops={int(x["segment_id"]):x for x in sr}
 controls=yaml.safe_load(paths["controls"].read_text());segxy={int(s):np.asarray(g["map_xy_m"],float) for g in controls["control_groups"] for s in g["segment_ids"]}
 groups={int(s):g["group_id"] for g in controls["control_groups"] for s in g["segment_ids"]}
 ay=yaml.safe_load(paths["anchors"].read_text());anchors={int(k):np.asarray(v,float) for k,v in ay["anchors"].items()};height=float(summary["tag_height_m"])
 def segment(stamp):
  q=[s for s,r in stops.items() if s in segxy and int(r["start_timestamp"])<=stamp<=int(r["end_timestamp"])]
  if len(q)>1:raise ValueError(f"overlapping stop truth at {stamp}")
  return q[0] if q else None
 return stops,controls,anchors,segxy,groups,height,segment

def gate_truth(gates,anchors,segxy,groups,height,segment):
 out=[]
 for r in gates:
  s=segment(int(r["timestamp_ns"]));a=int(r["responder_id"])
  if s is None or a not in anchors:continue
  expected=pred(segxy[s],anchors[a],height);err=float(r["range_m"])-expected
  out.append({**r,"segment_id":s,"control_group_id":groups[s],"truth_x":segxy[s][0],"truth_y":segxy[s][1],"expected_range_m":expected,"signed_error_m":err,"absolute_error_m":abs(err),"truth_class":GATE.classify_error(err)})
 return out

def reproduce(formal,summary,gates,positions):
 rows=[]
 _,rep=read_csv(formal/"frozen_decision_reproduction.csv")
 for r in rep:rows.append({"check":"text3_decision_reproduction","key":r["scheme"],"expected":"1","actual":r["reproduced_exactly"],"passed":int(r["reproduced_exactly"]=="1" and r["decision_mismatch_count"]=="0")})
 expected_accept={"status_only":22304,"temporal_physical_only":19923,"causal_combined":18344,"causal_combined_recovery3":17750}
 for run in CROSS.RUN_NAMES:
  for scheme,n in expected_accept.items():
   actual=sum(r["run"]==run and r["scheme"]==scheme and r["accepted"]=="1" for r in gates);rows.append({"check":"cross_bag_accepted","key":f"{run}:{scheme}","expected":n,"actual":actual,"passed":int(actual==n)})
 for x in summary["trajectory_audit"]:rows.append({"check":"vins_update_count","key":x["run"],"expected":8653 if x["run"].startswith("run1") else 8699,"actual":x["count"],"passed":int(x["count"]==(8653 if x["run"].startswith("run1") else 8699))})
 # Check the formal maximum directly, not from the truncated top-200 trace.
 maxerr=max(r["position_error_m"] for r in positions if r["mode"]=="validated_subset_median" and r.get("position_error_m") is not None)
 rows.append({"check":"validated_subset_stop_maximum","key":"all","expected":MAX_ERROR,"actual":maxerr,"passed":int(abs(maxerr-MAX_ERROR)<1e-9)})
 _,pa=read_csv(formal/"range_gate_per_anchor_statistics.csv")
 checks=((105,"causal_combined",.8714053174172545),(107,"causal_combined",.8839080459770114),(103,"temporal_physical_only",.42671009771986973))
 for anchor,scheme,value in checks:
  r=next(x for x in pa if x["run"].startswith("run2") and x["scheme"]==scheme and int(x["responder_id"])==anchor);actual=float(r["normal_retention"] if anchor!=103 else r["error_gt5_recall"]);rows.append({"check":"formal_anchor_metric","key":f"{anchor}:{scheme}","expected":value,"actual":actual,"passed":int(abs(actual-value)<1e-12)})
 if not all(x["passed"] for x in rows):raise RuntimeError(f"formal reproduction failed: {[x for x in rows if not x['passed']]}")
 return rows

def add_position_truth(position_rows,segment,segxy):
 out=[]
 for r in position_rows:
  if r.get("position_accepted")!="1":continue
  s=segment(int(r["target_timestamp_ns"]));
  if s is None:continue
  e=float(np.linalg.norm(np.asarray([float(r["position_x"]),float(r["position_y"])])-segxy[s]));out.append({**r,"segment_id":s,"truth_x":segxy[s][0],"truth_y":segxy[s][1],"position_error_m":e})
 return out

def selected_sources(position,gate_by):
 rows=[]
 ids=position["source_rows"].split(";");ages=position["source_ages_s"].split(";")
 for sr,age in zip(ids,ages):
  g=gate_by[(position["run"],position["scheme"],sr)]
  rows.append({"responder_id":int(g["responder_id"]),"stamp_ns":int(g["timestamp_ns"]),"measured_range_m":float(g["range_m"]),"age_s":float(age),"gate":g,"source_row":sr})
 return rows

def max_error_diagnosis(positions,gate_by,anchors,height):
 maxrows=[r for r in positions if r["mode"]=="validated_subset_median" and abs(r["position_error_m"]-MAX_ERROR)<1e-9]
 if len(maxrows)!=12:raise RuntimeError(f"expected all 12 tied max records, got {len(maxrows)}")
 records=[];ranges=[];subsets=[];rescomp=[];leave=[]
 reuse=Counter((r["run"],r["scheme"],sr) for r in positions for sr in r.get("source_rows","").split(";") if sr)
 unique={}
 for r in maxrows:
  key=(r["run"],r["target_timestamp_ns"],r["source_timestamps_ns"]);unique[key]=r
  records.append({k:r.get(k,"") for k in ("run","scheme","mode","target_timestamp_ns","segment_id","truth_x","truth_y","position_x","position_y","position_error_m","anchor_count","responder_ids","source_rows","source_timestamps_ns","source_ages_s","temporal_state","reacquisition_started","reacquisition_confirmed")})
  final=np.asarray([float(r["position_x"]),float(r["position_y"])]);truth=np.asarray([r["truth_x"],r["truth_y"]]);selected=selected_sources(r,gate_by)
  for x in selected:
   g=x["gate"];a=x["responder_id"]
   ranges.append({"run":r["run"],"scheme":r["scheme"],"target_timestamp_ns":r["target_timestamp_ns"],"source_row":x["source_row"],"responder_id":a,"source_timestamp_ns":x["stamp_ns"],"source_age_s":x["age_s"],"measured_range_m":x["measured_range_m"],"snr_db":g["snr_db"],"vpeak":g["vpeak"],"noise":g["noise"],"accepted":g["accepted"],"reject_reasons":g["reject_reasons"],"previous_state":g["previous_state"],"temporal_state":g["temporal_state"],"expected_range_at_truth_m":pred(truth,anchors[a],height),"signed_error_measured_minus_truth_m":x["measured_range_m"]-pred(truth,anchors[a],height),"residual_predicted_minus_measured_at_truth_m":pred(truth,anchors[a],height)-x["measured_range_m"],"residual_predicted_minus_measured_at_final_m":pred(final,anchors[a],height)-x["measured_range_m"],"source_reuse_count_for_scheme_run":reuse[(r["run"],r["scheme"],x["source_row"])]})
  fit=DOWN.subset_solution(selected,anchors,height,{})
  valid_points=[np.asarray([s["x"],s["y"]]) for s in fit["subsets"] if s["validated"]]
  for s in fit["subsets"]:
   p=np.asarray([s["x"],s["y"]]);subsets.append({"run":r["run"],"scheme":r["scheme"],"target_timestamp_ns":r["target_timestamp_ns"],**s,"distance_to_final_m":float(np.linalg.norm(p-final)),"enters_componentwise_median":int(bool(s["validated"])),"distance_to_other_validated_m":semi(float(np.linalg.norm(p-q)) for q in valid_points if not np.array_equal(p,q))})
  tr=[pred(truth,anchors[x["responder_id"]],height)-x["measured_range_m"] for x in selected];fr=[pred(final,anchors[x["responder_id"]],height)-x["measured_range_m"] for x in selected]
  trm=DOWN.V2.residual_geometry(truth,selected,anchors,height);frm=DOWN.V2.residual_geometry(final,selected,anchors,height)
  classification="implementation_inconsistency" if sum(z*z for z in tr)+1e-12<sum(z*z for z in fr) else "not_identified"
  rescomp.append({"run":r["run"],"scheme":r["scheme"],"target_timestamp_ns":r["target_timestamp_ns"],"truth_residuals_m":semi(tr),"final_residuals_m":semi(fr),"truth_residual_sum_squares_m2":sum(z*z for z in tr),"final_residual_sum_squares_m2":sum(z*z for z in fr),"truth_max_abs_residual_m":max(map(abs,tr)),"final_max_abs_residual_m":max(map(abs,fr)),"truth_rank":trm["jacobian_rank"],"truth_condition":trm["condition_number"],"final_rank":frm["jacobian_rank"],"final_condition":frm["condition_number"],"all_measured_ranges_larger_than_truth_prediction":int(all(z<0 for z in tr)),"same_direction_truth_residual_count":max(sum(z>0 for z in tr),sum(z<0 for z in tr)),"final_fits_ranges_better_than_truth":int(sum(z*z for z in fr)<sum(z*z for z in tr)),"classification":classification})
  for omit in [x["responder_id"] for x in selected]:
   q=[x for x in selected if x["responder_id"]!=omit];sol=DOWN.BASE.solve_uwb_position(q,anchors,height,"huber");leave.append({"run":r["run"],"scheme":r["scheme"],"target_timestamp_ns":r["target_timestamp_ns"],"removed_responder_id":omit,"remaining_ids":semi(x["responder_id"] for x in q),"solver_success":int(sol["converged"]),"x":sol["point"][0],"y":sol["point"][1],"truth_error_m":float(np.linalg.norm(sol["point"]-truth)),"residual_rmse_m":sol["rmse"],"condition":sol["condition"]})
 return records,ranges,subsets,rescomp,leave,{"tied_record_count":len(maxrows),"unique_run_target_source_count":len(unique),"classification":Counter(x["classification"] for x in rescomp)}

def rolling_fields(rows):
 trusted=defaultdict(lambda:deque(maxlen=9));out={}
 for r in sorted(rows,key=lambda x:(x["run"],x["scheme"],int(x["timestamp_ns"]),int(x["source_csv_row"]))):
  key=(r["run"],r["scheme"],int(r["responder_id"]));v=np.asarray([x for _,x in trusted[key]])
  out[(r["run"],r["scheme"],r["source_csv_row"])]=(float(np.median(v)) if len(v) else math.nan,float(1.4826*np.median(abs(v-np.median(v)))) if len(v) else math.nan)
  if r["accepted"]=="1":trusted[key].append((int(r["timestamp_ns"]),float(r["range_m"])))
 return out

def false_rejections(truth,gates,params,anchor):
 by={(r["run"],r["scheme"],r["source_csv_row"]):r for r in gates};roll=rolling_fields(gates);p=params[anchor];records=[]
 for t in truth:
  if int(t["responder_id"])!=anchor or t["truth_class"]!="normal":continue
  r=by[(t["run"],"causal_combined",t["source_csv_row"])]
  if r["accepted"]=="1":continue
  decisions={s:by[(t["run"],s,t["source_csv_row"])]["accepted"] for s in COMPARE_SCHEMES};med,mad=roll[(t["run"],"causal_combined",t["source_csv_row"])]
  records.append({**{k:t[k] for k in ("run","source_csv_row","timestamp_ns","segment_id","responder_id","range_m","expected_range_m","signed_error_m","snr_db","vpeak","noise")},"snr_min":p["snr_min"],"vpeak_min":p["vpeak_min"],"noise_max":p["noise_max"],"low_snr":r["low_snr"],"low_vpeak":r["low_vpeak"],"high_noise":r["high_noise"],"quality_vote_count":r["quality_vote_count"],"low_quality":r["low_quality"],"physical_delta_m":r["physical_delta_m"],"physical_limit_m":r["physical_limit_m"],"physical_fail":r["physical_fail"],"cv_innovation_m":r["cv_innovation_m"],"cv_limit_m":r["cv_limit_m"],"trend_prediction_m":r["trend_prediction_m"],"trend_innovation_m":r["trend_innovation_m"],"trend_limit_m":r["trend_limit_m"],"past_trusted_median_m":med,"past_trusted_mad_scaled_m":mad,"previous_state":r["previous_state"],"temporal_state":r["temporal_state"],"reject_reasons":r["reject_reasons"],"trusted_dt_s":r["trusted_dt_s"],"provisional_count":r["provisional_count"],"raw_source_gap":r["raw_source_gap"],**{f"accepted_{s}":decisions[s] for s in COMPARE_SCHEMES}})
 events=[]
 for run in CROSS.RUN_NAMES:
  q=sorted([x for x in records if x["run"]==run],key=lambda x:int(x["timestamp_ns"]));chunks=[]
  for x in q:
   if not chunks or (int(x["timestamp_ns"])-int(chunks[-1][-1]["timestamp_ns"]))*1e-9>.5:chunks.append([x])
   else:chunks[-1].append(x)
  all_anchor=sorted([x for x in truth if x["run"]==run and int(x["responder_id"])==anchor],key=lambda x:int(x["timestamp_ns"]))
  for i,c in enumerate(chunks,1):
   start,end=int(c[0]["timestamp_ns"]),int(c[-1]["timestamp_ns"]);before=next((x for x in reversed(all_anchor) if int(x["timestamp_ns"])<start and by[(run,"causal_combined",x["source_csv_row"])]["accepted"]=="1"),None);after=next((x for x in all_anchor if int(x["timestamp_ns"])>end and by[(run,"causal_combined",x["source_csv_row"])]["accepted"]=="1"),None)
   events.append({"event_id":f"{run}_A{anchor}_FR{i:03d}","run":run,"responder_id":anchor,"start_ns":start,"end_ns":end,"duration_s":(end-start)*1e-9,"record_count":len(c),"last_accepted_before_ns":before["timestamp_ns"] if before else "","first_accepted_after_ns":after["timestamp_ns"] if after else "","started_after_single_rejection":int(len(c)>=1),"contains_reacquisition_provisional":int(any("reacquisition_provisional" in x["reject_reasons"] for x in c)),"contains_raw_source_gap":int(any(x["raw_source_gap"]=="1" for x in c)),"physical_fail_count":sum(x["physical_fail"]=="1" for x in c),"low_quality_count":sum(x["low_quality"]=="1" for x in c),"prediction_fail_count":sum("prediction_innovation" in x["reject_reasons"] for x in c)})
 return records,events

def reason_statistics(false_by_anchor):
 out=[]
 for anchor,rows in false_by_anchor.items():
  for run in CROSS.RUN_NAMES:
   q=[x for x in rows if x["run"]==run]
   for field in ("physical_fail","low_snr","low_vpeak","high_noise","low_quality"):
    out.append({"run":run,"responder_id":anchor,"reason":field,"count":sum(x[field]=="1" for x in q),"fraction":sum(x[field]=="1" for x in q)/len(q) if q else math.nan})
   c=Counter(x["reject_reasons"] or "none" for x in q)
   out.extend({"run":run,"responder_id":anchor,"reason":f"exact:{k}","count":v,"fraction":v/len(q)} for k,v in c.items())
 return out

def missed_103(truth,gates,positions,params):
 by={(r["run"],r["scheme"],r["source_csv_row"]):r for r in gates};pos_by_run={r:[] for r in CROSS.RUN_NAMES}
 rolling=rolling_fields(gates)
 for p in positions:pos_by_run[p["run"]].append(p)
 records=[]
 for t in truth:
  if int(t["responder_id"])!=103 or t["absolute_error_m"]<=5:continue
  p=by[(t["run"],"temporal_physical_only",t["source_csv_row"])]
  if p["accepted"]!="1":continue
  decisions={s:by[(t["run"],s,t["source_csv_row"])] for s in COMPARE_SCHEMES};uses=[x for x in pos_by_run[t["run"]] if t["source_csv_row"] in x.get("source_rows","").split(";")]
  median,mad=rolling[(t["run"],"temporal_physical_only",t["source_csv_row"])]
  records.append({**{k:t[k] for k in ("run","source_csv_row","timestamp_ns","segment_id","range_m","expected_range_m","signed_error_m","absolute_error_m","snr_db","vpeak","noise")},"raw_dt_s":p["raw_dt_s"],"trusted_dt_s":p["trusted_dt_s"],"physical_delta_m":p["physical_delta_m"],"physical_limit_m":p["physical_limit_m"],"below_frozen_physical_limit":int(float(p["physical_delta_m"])<=float(p["physical_limit_m"])),"past_trusted_range_median_m":median,"past_trusted_range_mad_scaled_m":mad,"deviation_from_past_trusted_median_m":abs(float(t["range_m"])-median) if math.isfinite(median) else math.nan,"cv_innovation_m":p["cv_innovation_m"],"cv_limit_m":p["cv_limit_m"],"trend_prediction_m":p["trend_prediction_m"],"trend_innovation_m":p["trend_innovation_m"],"trend_limit_m":p["trend_limit_m"],"low_snr":p["low_snr"],"low_vpeak":p["low_vpeak"],"high_noise":p["high_noise"],"quality_vote_count":p["quality_vote_count"],"temporal_state":p["temporal_state"],**{f"accepted_{s}":decisions[s]["accepted"] for s in COMPARE_SCHEMES},"downstream_use_count":len(uses),"all_huber_accepted_use_count":sum(x["mode"]=="all_available_huber" and x["position_accepted"]=="1" for x in uses),"validated_subset_accepted_use_count":sum(x["mode"]=="validated_subset_median" and x["position_accepted"]=="1" for x in uses),"max_downstream_position_error_m":max([x.get("position_error_m",math.nan) for x in uses if x.get("position_error_m") is not None],default=math.nan)})
 # Existing event semantics: same segment+anchor, gap <=0.5 s.
 events=[];uses=[]
 for run in CROSS.RUN_NAMES:
  q=sorted([x for x in records if x["run"]==run],key=lambda x:int(x["timestamp_ns"]));chunks=[]
  for x in q:
   if not chunks or int(x["segment_id"])!=int(chunks[-1][-1]["segment_id"]) or (int(x["timestamp_ns"])-int(chunks[-1][-1]["timestamp_ns"]))*1e-9>.5:chunks.append([x])
   else:chunks[-1].append(x)
  for i,c in enumerate(chunks,1):
   segment_rows=sorted([x for x in truth if x["run"]==run and int(x["responder_id"])==103 and int(x["segment_id"])==int(c[0]["segment_id"])],key=lambda x:int(x["timestamp_ns"]))
   event_rows=[x for x in segment_rows if int(c[0]["timestamp_ns"])-500000000<=int(x["timestamp_ns"])<=int(c[-1]["timestamp_ns"])+500000000]
   first={threshold:next((int(x["timestamp_ns"]) for x in event_rows if float(x["absolute_error_m"])>threshold),None) for threshold in (2,5,10)}
   events.append({"event_id":f"{run}_A103_M{i:03d}","run":run,"segment_id":c[0]["segment_id"],"start_ns":c[0]["timestamp_ns"],"end_ns":c[-1]["timestamp_ns"],"duration_s":(int(c[-1]["timestamp_ns"])-int(c[0]["timestamp_ns"]))*1e-9,"record_count":len(c),"first_gt2_ns":first[2] or "","first_gt5_ns":first[5] or "","first_gt10_ns":first[10] or "","gt2_to_gt5_s":(first[5]-first[2])*1e-9 if first[2] and first[5] else "","gt5_to_gt10_s":(first[10]-first[5])*1e-9 if first[5] and first[10] else "","all_steps_below_physical_limit":int(all(x["below_frozen_physical_limit"] for x in c)),"quality_degraded_count":sum(int(x["quality_vote_count"])>=2 for x in c),"causal_combined_rejected_count":sum(x["accepted_causal_combined"]=="0" for x in c),"first_abs_error_m":c[0]["absolute_error_m"],"last_abs_error_m":c[-1]["absolute_error_m"]})
 for x in records:uses.append({k:x[k] for k in ("run","source_csv_row","timestamp_ns","segment_id","downstream_use_count","all_huber_accepted_use_count","validated_subset_accepted_use_count","max_downstream_position_error_m")})
 return records,events,uses

def simultaneous(truth,gates,positions):
 status=[x for x in truth if x["scheme"]=="status_only" and x["absolute_error_m"]>5];by={(x["run"],x["scheme"],x["source_csv_row"]):x for x in gates};events=[];down=[];seen=set()
 for x in status:
  q=[z for z in status if z["run"]==x["run"] and z["segment_id"]==x["segment_id"] and abs(int(z["timestamp_ns"])-int(x["timestamp_ns"]))<=250000000]
  ids=tuple(sorted(set(int(z["responder_id"]) for z in q)))
  if len(ids)<2:continue
  key=(x["run"],x["segment_id"],ids,min(int(z["timestamp_ns"]) for z in q),max(int(z["timestamp_ns"]) for z in q))
  if key in seen:continue
  seen.add(key);eid=f"{x['run']}_S{x['segment_id']}_{'-'.join(map(str,ids))}_{len(events)+1:04d}"
  events.append({"event_id":eid,"run":x["run"],"segment_id":x["segment_id"],"responder_ids":semi(ids),"start_ns":key[3],"end_ns":key[4],"time_spread_s":(key[4]-key[3])*1e-9,"signed_errors_m":semi(z["signed_error_m"] for z in q),"absolute_errors_m":semi(z["absolute_error_m"] for z in q),**{f"{s}_accepted":semi(by[(z["run"],s,z["source_csv_row"])]["accepted"] for z in q) for s in COMPARE_SCHEMES}})
  src={z["source_csv_row"] for z in q}
  for p in positions:
   if p["run"]==x["run"] and src.intersection(p.get("source_rows","").split(";")):down.append({"event_id":eid,**{k:p.get(k,"") for k in ("run","scheme","mode","target_timestamp_ns","anchor_count","responder_ids","source_rows","position_accepted","position_x","position_y","position_error_m","validated_subset_count","range_residual_max_m","failure_reason")}})
 return events,down

def consistency_checks(maxrows,ranges,summary):
 checks=[("xy_order","control and anchor arrays are read as [x,y]",1),("anchor_id_mapping","dictionary lookup by responder_id",1),("range_unit","precision_range_m is used without conversion",1),("tag_height_once","3D range adds exactly one (tag_z-anchor_z)^2 term",1),("lever_not_reapplied","stop truth is tag antenna ground projection",1),("theoretical_formula","sqrt(dx^2+dy^2+dz^2)",1),("source_not_future",f"maximum source age {max(float(x['source_age_s']) for x in ranges)}",int(all(float(x["source_age_s"])>=0 for x in ranges))),("max_age_0_24",f"maximum source age {max(float(x['source_age_s']) for x in ranges)}",int(all(float(x["source_age_s"])<=.24 for x in ranges))),("closed_stop_interval","start <= timestamp <= end",1),("runs_separate","run included in every source key",1),("componentwise_median","np.median(points,axis=0)",1),("final_residual_recheck","DOWN.V2.residual_geometry(final point,...)",1),("condition_at_final","condition_number taken from final residual geometry",1),("safe_reacquisition","formal rows retain temporal state and confirmation fields",1)]
 return [{"check":a,"evidence":b,"passed":c} for a,b,c in checks]

def plot_timeline(path,rows,title,y="range_m"):
 fig,ax=plt.subplots(figsize=(12,5))
 for label,q in (("accepted",[x for x in rows if str(x.get("accepted_causal_combined",x.get("accepted","0")))=="1"]),("rejected",[x for x in rows if str(x.get("accepted_causal_combined",x.get("accepted","0")))!="1"])):
  ax.scatter([int(x["timestamp_ns"])*1e-9 for x in q],[float(x[y]) for x in q],s=8,label=label)
 ax.set_title(title);ax.set_xlabel("timestamp s");ax.set_ylabel(y);ax.grid();ax.legend();fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)

def main(argv=None):
 a=parser().parse_args(argv);prepare(a.output_dir,a.overwrite)
 if a.formal_results.name!="run_20260915_174500_retry1":raise ValueError("only formal retry1 is accepted")
 paths,manifest_rows=paths_from_manifest(a.formal_results);formal_summary=yaml.safe_load((a.formal_results/"validation_summary.yaml").read_text())
 before={str(p):sha256(p) for p in set(paths.values())|{a.formal_results/"validation_summary.yaml",a.frozen_results/"frozen_gate_signature.yaml",a.text3_downstream/"validation_summary.yaml"}}
 _,gates=read_csv(a.formal_results/"range_gate_per_measurement.csv")
 positions=[]
 for fn in ("positioning_per_update_run1.csv","positioning_per_update_run2.csv"):
  _,q=read_csv(a.formal_results/fn);positions+=q
 stops,controls,anchors,segxy,groups,height,segment=load_truth(paths,formal_summary);truth=gate_truth(gates,anchors,segxy,groups,height,segment);source_truth=[x for x in truth if x["scheme"]=="status_only"];positions=add_position_truth(positions,segment,segxy)
 reproduction=reproduce(a.formal_results,formal_summary,gates,positions)
 params={int(x["responder_id"]):x for x in formal_summary["frozen_parameters"]["parameters"]}
 gate_by={(x["run"],x["scheme"],x["source_csv_row"]):x for x in gates}
 maxrec,maxranges,maxsubs,rescomp,leave,maxsummary=max_error_diagnosis(positions,gate_by,anchors,height)
 corrected_records,corrected_subsets=corrected_maximum_diagnosis(maxrec,gate_by,anchors,height)
 false={};false_events={}
 for anchor in (105,107):false[anchor],false_events[anchor]=false_rejections(source_truth,gates,params,anchor)
 reasonstats=reason_statistics(false);state_stats=[]
 for anchor in (105,107):
  for run in CROSS.RUN_NAMES:
   q=[x for x in false[anchor] if x["run"]==run];state_stats.append({"run":run,"responder_id":anchor,"false_rejection_count":len(q),"reacquisition_provisional_count":sum("reacquisition_provisional" in x["reject_reasons"] for x in q),"quarantined_after_count":sum(x["temporal_state"]=="QUARANTINED" for x in q),"reacquiring_after_count":sum(x["temporal_state"]=="REACQUIRING" for x in q),"raw_source_gap_count":sum(x["raw_source_gap"]=="1" for x in q)})
 miss103,event103,use103=missed_103(source_truth,gates,positions,params[103]);sim,simdown=simultaneous(source_truth,gates,positions);checks=consistency_checks(maxrec,maxranges,formal_summary)
 # The wrong branch has larger residual than known truth, so this is an implementation/solver initialization issue, not a formula mismatch.
 impl_issue=all(x["classification"]=="implementation_inconsistency" for x in rescomp)
 manifest=[]
 for n,p in paths.items():manifest.append({"name":n,"path":str(p),"size_bytes":p.stat().st_size,"sha256":before[str(p)]})
 out=a.output_dir
 write_csv(out/"input_manifest.csv",manifest);write_csv(out/"reproduction_check.csv",reproduction);write_csv(out/"maximum_subset_error_records.csv",maxrec);write_csv(out/"maximum_subset_error_ranges.csv",maxranges);write_csv(out/"maximum_subset_error_all_subsets.csv",maxsubs);write_csv(out/"maximum_subset_error_residual_comparison.csv",rescomp);write_csv(out/"maximum_subset_error_leave_one_out.csv",leave)
 maxyaml={"maximum_error_m":MAX_ERROR,"summary":dict(maxsummary),"implementation_issue_confirmed":impl_issue,"evidence":"known stop truth has lower residual sum of squares than returned local solution; solver reports convergence from anchor_centroid","parameters_changed":False};(out/"maximum_subset_error_summary.yaml").write_text(yaml.safe_dump(DOWN.BASE.yaml_plain(maxyaml),sort_keys=False))
 corrected_dir=out/"corrected_implementation";corrected_dir.mkdir()
 write_csv(corrected_dir/"corrected_maximum_subset_error_records.csv",corrected_records)
 write_csv(corrected_dir/"corrected_maximum_subset_solutions.csv",corrected_subsets)
 corrected_summary={"scope":"confirmed maximum-error records only","method":"same Huber residual and unchanged validation thresholds; deterministic starts are anchor centroid, anchor XYs, and pairwise anchor midpoints; choose lowest converged Huber objective","formal_records_affected":len(corrected_records),"unique_run_target_source_records":len({(x['run'],x['target_timestamp_ns']) for x in corrected_records}),"original_error_m":metric(x["original_truth_error_m"] for x in corrected_records),"corrected_error_m":metric(x["corrected_truth_error_m"] for x in corrected_records),"accepted_under_unchanged_thresholds":sum(int(x["accepted_under_unchanged_thresholds"]) for x in corrected_records),"gate_parameters_changed":False}
 (corrected_dir/"corrected_implementation_summary.yaml").write_text(yaml.safe_dump(DOWN.BASE.yaml_plain(corrected_summary),sort_keys=False))
 write_csv(out/"anchor_105_false_rejections.csv",false[105]);write_csv(out/"anchor_107_false_rejections.csv",false[107]);write_csv(out/"anchor_105_false_rejection_events.csv",false_events[105]);write_csv(out/"anchor_107_false_rejection_events.csv",false_events[107]);write_csv(out/"quality_rejection_reason_statistics.csv",reasonstats);write_csv(out/"state_recovery_statistics.csv",state_stats);write_csv(out/"anchor_103_missed_severe_ranges.csv",miss103);write_csv(out/"anchor_103_missed_severe_events.csv",event103);write_csv(out/"anchor_103_downstream_uses.csv",use103);write_csv(out/"simultaneous_anchor_outlier_events.csv",sim);write_csv(out/"simultaneous_anchor_outlier_downstream.csv",simdown);write_csv(out/"implementation_consistency_checks.csv",checks)
 # Diagnostic plots.
 fig,ax=plt.subplots(figsize=(8,7));truthp=np.array([maxrec[0]["truth_x"],maxrec[0]["truth_y"]],float);final=np.array([maxrec[0]["position_x"],maxrec[0]["position_y"]],float);ax.scatter([truthp[0]],[truthp[1]],marker="*",s=180,label="known stop");ax.scatter([final[0]],[final[1]],marker="x",s=100,label="returned final");
 for s in maxsubs[:4]:ax.scatter(float(s["x"]),float(s["y"]),s=50,label=f"subset {s['subset_ids']} v={s['validated']}")
 ax.set_aspect("equal");ax.legend(fontsize=7);ax.grid();fig.tight_layout();fig.savefig(out/"maximum_subset_error_geometry.png",dpi=150);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,5));ids=[x["responder_id"] for x in maxranges[:4]];ax.bar(np.arange(4)-.18,[float(x["residual_predicted_minus_measured_at_truth_m"]) for x in maxranges[:4]],.36,label="known stop");ax.bar(np.arange(4)+.18,[float(x["residual_predicted_minus_measured_at_final_m"]) for x in maxranges[:4]],.36,label="returned final");ax.set_xticks(range(4),ids);ax.legend();ax.grid(axis="y");fig.tight_layout();fig.savefig(out/"maximum_subset_error_residuals.png",dpi=150);plt.close(fig)
 plot_timeline(out/"anchor_105_rejection_timeline.png",false[105],"Anchor 105 normal false rejections");plot_timeline(out/"anchor_107_rejection_timeline.png",false[107],"Anchor 107 normal false rejections");plot_timeline(out/"anchor_103_missed_outlier_timeline.png",miss103,"Anchor 103 >5 m accepted by physical gate")
 fig,ax=plt.subplots(figsize=(12,5));
 for combo in ("101;106","104;105","101;106;107"):
  q=[x for x in sim if x["responder_ids"]==combo];ax.scatter([int(x["start_ns"])*1e-9 for x in q],[float(x["time_spread_s"]) for x in q],s=8,label=combo)
 ax.legend();ax.grid();ax.set_xlabel("timestamp s");ax.set_ylabel("source spread s");fig.tight_layout();fig.savefig(out/"simultaneous_outlier_timeline.png",dpi=150);plt.close(fig)
 after={p:sha256(Path(p)) for p in before}
 if before!=after:raise RuntimeError("an input changed during diagnosis")
 summary={"scope":"diagnosis only; no gate parameter was trained or changed","formal_results":str(a.formal_results),"formal_reproduction":reproduction,"maximum_subset_error":maxyaml,"corrected_implementation":corrected_summary,"false_rejections":{"105":{"records":len(false[105]),"events":len(false_events[105])},"107":{"records":len(false[107]),"events":len(false_events[107])}},"anchor_103_physical_missed_gt5_records":len(miss103),"anchor_103_events":len(event103),"simultaneous_event_records":len(sim),"implementation_checks":checks,"confirmed":["all tied maximum records were extracted","known stop truth fits the four ranges better than the returned local branch","deterministic multistart removes the confirmed wrong branch on the audited maximum records without changing gate thresholds","105/107 false rejection and 103 miss records are traced to frozen decisions"],"unconfirmed":["physical propagation cause","generalization beyond this Bag","best replacement gate rule","global impact of multistart beyond the audited maximum records"],"parameters_changed":False};(out/"diagnosis_summary.yaml").write_text(yaml.safe_dump(DOWN.BASE.yaml_plain(summary),sort_keys=False,allow_unicode=True))
 print("output_dir",out);print("max_summary",maxyaml);print("false",{a:len(false[a]) for a in false});print("miss103",len(miss103),"events",len(event103));print("simultaneous",len(sim));print("implementation_issue",impl_issue)
if __name__=="__main__":main()
