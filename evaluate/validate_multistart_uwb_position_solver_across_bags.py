#!/usr/bin/env python3
"""Validate deterministic multistart UWB 2-D positioning on saved formal results."""
import argparse,csv,hashlib,importlib.util,itertools,math,time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

HERE=Path(__file__).resolve().parent
SCHEMES=("status_only","temporal_physical_only","causal_combined","causal_combined_recovery3")
MODES=("all_available_huber","validated_subset_median")
ARGS=SimpleNamespace(max_range_residual_m=2.,max_condition=100.,max_subset_dispersion_m=2.,max_speed_mps=3.,max_innovation_m=3.,reacquisition_gap_s=1.)

def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
BASE=load_module("multistart_base",HERE/"validate_uwb_vio_short_window_trajectory_alignment.py")
DOWN=load_module("multistart_down",HERE/"compare_frozen_uwb_range_gates_downstream_text3.py")
V2=DOWN.V2

def parser():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--text3-results",required=True,type=Path);p.add_argument("--cross-bag-results",required=True,type=Path)
 p.add_argument("--failure-diagnosis",required=True,type=Path);p.add_argument("--output-dir",required=True,type=Path)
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
 if not fields:fields=["status","reason"];rows=[{"status":"not_applicable","reason":"no applicable rows"}]
 with Path(p).open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
def prepare(p,overwrite=False):
 if p.exists() and any(p.iterdir()) and not overwrite:raise FileExistsError(p)
 p.mkdir(parents=True,exist_ok=True)
def manifest(directory):
 _,rows=read_csv(directory/"input_manifest.csv");return {x["name"]:Path(x["path"]) for x in rows},rows
def finite(x):
 try:return math.isfinite(float(x))
 except:return False
def semi(xs):return ";".join(str(x) for x in xs)
def predicted_range(point,anchor,height):
 d=np.asarray(point,float)-np.asarray(anchor[:2],float);return math.sqrt(float(d@d)+(height-float(anchor[2]))**2)
def metric(xs):
 a=np.asarray([float(x) for x in xs if finite(x)],float)
 if not len(a):return {"count":0,"mean":math.nan,"median":math.nan,"rmse":math.nan,"p95":math.nan,"maximum":math.nan}
 return {"count":len(a),"mean":float(a.mean()),"median":float(np.median(a)),"rmse":float(np.sqrt(np.mean(a*a))),"p95":float(np.quantile(a,.95)),"maximum":float(a.max())}

def unique_initials(selected,anchors,existing=()):
 xy=[np.asarray(anchors[x["responder_id"]][:2],float) for x in selected]
 candidates=[np.asarray(x,float) for x in existing if np.all(np.isfinite(x))]
 candidates += [np.mean(xy,axis=0),*xy]
 candidates += [(xy[i]+xy[j])*.5 for i in range(len(xy)) for j in range(i+1,len(xy))]
 out=[];seen=set()
 for x in candidates:
  key=tuple(float(v) for v in x)
  if key not in seen:seen.add(key);out.append(x)
 return out

def huber_objective(point,selected,anchors,height):
 r=np.asarray(BASE.range_residual(np.asarray(point,float),selected,anchors,height),float);z=r*r;rho=np.where(z<=1.,z,2*np.sqrt(z)-1.)
 return float(np.sum(rho))

def multistart(selected,anchors,height,existing=(),fit_cache=None):
 cache_key=(height,tuple((x["responder_id"],x.get("stamp_ns",0),x["measured_range_m"]) for x in selected))
 if fit_cache is not None and cache_key in fit_cache:return dict(fit_cache[cache_key])
 starts=unique_initials(selected,anchors,existing);valid=[]
 for index,initial in enumerate(starts):
  fit=BASE.least_squares(lambda p:BASE.range_residual(p,selected,anchors,height),initial,loss="huber",f_scale=BASE.HUBER_F_SCALE_M,max_nfev=200)
  objective=float(fit.cost*2)
  if fit.success and np.all(np.isfinite(fit.x)) and math.isfinite(objective):valid.append((objective,tuple(float(v) for v in fit.x),index,fit))
 if not valid:
  answer={"converged":False,"point":np.array([math.nan,math.nan]),"objective":math.nan,"start_count":len(starts),"maximum_abs":math.nan,"rank":0,"condition":math.inf}
  if fit_cache is not None:fit_cache[cache_key]=dict(answer)
  return answer
 objective,_,index,best=min(valid,key=lambda x:(x[0],x[1],x[2]));res=BASE.range_residual(best.x,selected,anchors,height);rank,singular,condition,gdop=BASE.position_geometry(selected,anchors,best.x,height)
 answer={"converged":bool(rank==2),"point":np.asarray(best.x,float),"objective":objective,"start_count":len(starts),"selected_start_index":index,"maximum_abs":float(np.max(np.abs(res))),"rank":rank,"condition":condition,"gdop":gdop}
 if fit_cache is not None:fit_cache[cache_key]=dict(answer)
 return answer

def multistart_subset(selected,anchors,height,fit_cache=None):
 records=[];points=[];starts=0
 for indices in itertools.combinations(range(len(selected)),3):
  subset=[selected[i] for i in indices];held=[x for i,x in enumerate(selected) if i not in indices]
  fit=multistart(subset,anchors,height,fit_cache=fit_cache);starts+=fit["start_count"]
  held_res=[predicted_range(fit["point"],anchors[x["responder_id"]],height)-x["measured_range_m"] for x in held] if fit["converged"] else []
  valid=bool(fit["converged"] and held and all(abs(x)<=2. for x in held_res))
  records.append({"subset_ids":semi(x["responder_id"] for x in subset),"held_out_ids":semi(x["responder_id"] for x in held),"x":fit["point"][0],"y":fit["point"][1],"validated":int(valid),"held_out_residuals_m":semi(held_res),"objective":fit["objective"]})
  if valid:points.append(fit["point"])
 if not points:return {"solver_success":False,"spatial_ok":False,"point":np.array([math.nan,math.nan]),"objective":math.nan,"start_count":starts,"maximum_abs":math.nan,"condition":math.inf,"validated_count":0,"dispersion":math.nan,"subsets":records}
 point=np.median(np.asarray(points),axis=0);metrics=V2.residual_geometry(point,selected,anchors,height);disp=max(float(np.linalg.norm(x-point)) for x in points)
 spatial=bool(len(points)>=2 and disp<=2. and metrics["residual_max_abs_m"]<=2. and metrics["jacobian_rank"]==2 and metrics["condition_number"]<=100.)
 return {"solver_success":True,"spatial_ok":spatial,"point":point,"objective":huber_objective(point,selected,anchors,height),"start_count":starts,"maximum_abs":metrics["residual_max_abs_m"],"condition":metrics["condition_number"],"validated_count":len(points),"dispersion":disp,"subsets":records}

def load_anchors(path):return {int(k):np.asarray(v,float) for k,v in yaml.safe_load(path.read_text())["anchors"].items()}
def load_truth(stops_path,controls_path):
 _,rows=read_csv(stops_path);stops={int(x["segment_id"]):x for x in rows};controls=yaml.safe_load(controls_path.read_text());xy={int(s):np.asarray(g["map_xy_m"],float) for g in controls["control_groups"] for s in g["segment_ids"]}
 def at(stamp):
  q=[s for s,r in stops.items() if s in xy and int(r["start_timestamp"])<=stamp<=int(r["end_timestamp"])]
  if len(q)>1:raise ValueError(f"overlapping stops at {stamp}")
  return q[0] if q else None
 return xy,at

def decision_lookup(path,cross=False):
 _,rows=read_csv(path);out={}
 for r in rows:
  if r["scheme"] not in SCHEMES:continue
  key=((r["run"],r["scheme"],r["source_csv_row"]) if cross else (r["scheme"],r["source_csv_row"]))
  out[key]={"source_csv_row":int(r["source_csv_row"]),"responder_id":int(r["responder_id"]),"stamp_ns":int(r["timestamp_ns"]),"measured_range_m":float(r["range_m"])}
 return out
def selected_for(row,lookup,cross):
 ids=[x for x in row.get("source_rows","").split(";") if x]
 return [lookup[(row["run"],row["scheme"],x) if cross else (row["scheme"],x)] for x in ids]

def datasets(text3,cross):
 tm,tr=manifest(text3);cm,cr=manifest(cross)
 yield {"dataset":"text3","run":"text3","root":text3,"position_files":[text3/"localization_per_update.csv"],"manifest":tm,"manifest_rows":tr,"cross":False,"decision":tm["frozen_decisions"],"height":.3}
 yield {"dataset":"old_bag","run":"run1_20260908_100000","root":cross,"position_files":[cross/"positioning_per_update_run1.csv"],"manifest":cm,"manifest_rows":cr,"cross":True,"decision":cross/"range_gate_per_measurement.csv","height":float(yaml.safe_load((cross/"validation_summary.yaml").read_text())["tag_height_m"])}
 yield {"dataset":"old_bag","run":"run2_20260908_103000","root":cross,"position_files":[cross/"positioning_per_update_run2.csv"],"manifest":cm,"manifest_rows":cr,"cross":True,"decision":cross/"range_gate_per_measurement.csv","height":float(yaml.safe_load((cross/"validation_summary.yaml").read_text())["tag_height_m"])}

def process_dataset(info,lookup,cache,fit_cache):
 rows=[]
 for path in info["position_files"]:
  _,q=read_csv(path);rows += [x for x in q if x["scheme"] in SCHEMES and x["mode"] in MODES]
 anchors=load_anchors(info["manifest"]["anchors"]);xy,segment_at=load_truth(info["manifest"]["stops"],info["manifest"]["controls"]);height=info["height"]
 result=[];runtime=[]
 for scheme in SCHEMES:
  states={"validated_subset_median":V2.TemporalState()}
  q=sorted([x for x in rows if x["scheme"]==scheme],key=lambda x:(int(x["target_timestamp_ns"]),MODES.index(x["mode"])))
  for row in q:
   selected=selected_for(row,lookup,info["cross"]);mode=row["mode"];key=(mode,tuple((x["responder_id"],x["stamp_ns"],x["measured_range_m"]) for x in selected))
   start=time.perf_counter()
   if len(selected)<3:
    multi={"solver_success":False,"spatial_ok":False,"point":np.array([math.nan,math.nan]),"objective":math.nan,"start_count":0,"maximum_abs":math.nan,"condition":math.inf,"validated_count":0,"dispersion":math.nan}
   elif key in cache:multi=dict(cache[key]);multi["cached"]=1
   elif mode=="all_available_huber":
    m=multistart(selected,anchors,height,fit_cache=fit_cache);multi={**m,"solver_success":m["converged"],"spatial_ok":m["converged"],"validated_count":0,"dispersion":math.nan};cache[key]=dict(multi);multi["cached"]=0
   else:
    multi=multistart_subset(selected,anchors,height,fit_cache=fit_cache) if len(selected)>=4 else {"solver_success":False,"spatial_ok":False,"point":np.array([math.nan,math.nan]),"objective":math.nan,"start_count":0,"maximum_abs":math.nan,"condition":math.inf,"validated_count":0,"dispersion":math.nan}
    cache[key]=dict(multi);multi["cached"]=0
   elapsed=time.perf_counter()-start
   old_success=row.get("solver_success")=="1";old_accepted=row.get("position_accepted")=="1";oldpoint=np.asarray([float(row["position_x"]),float(row["position_y"])]) if finite(row.get("position_x")) and finite(row.get("position_y")) else np.array([math.nan,math.nan])
   multi["final_candidate"]="multistart_solution"
   old_spatial=bool(mode=="validated_subset_median" and old_success and np.all(np.isfinite(oldpoint)) and int(row.get("validated_subset_count") or 0)>=2 and finite(row.get("subset_dispersion_max_m")) and float(row["subset_dispersion_max_m"])<=2. and finite(row.get("range_residual_max_m")) and float(row["range_residual_max_m"])<=2. and finite(row.get("condition")) and float(row["condition"])<=100.)
   if mode=="validated_subset_median" and old_success and np.all(np.isfinite(oldpoint)):
    old_candidate_objective=huber_objective(oldpoint,selected,anchors,height)
    if not multi["solver_success"] or old_candidate_objective<multi["objective"]:
     metrics=V2.residual_geometry(oldpoint,selected,anchors,height);multi.update(solver_success=True,spatial_ok=old_spatial,point=oldpoint,objective=old_candidate_objective,maximum_abs=metrics["residual_max_abs_m"],condition=metrics["condition_number"],final_candidate="formal_single_validated_median")
   accepted=bool(multi["spatial_ok"])
   temporal={"temporal_state":"","reacquisition_started":0,"reacquisition_confirmed":0}
   if mode=="validated_subset_median" and multi["spatial_ok"]:
    temporal=V2.safe_temporal(multi["point"],int(row["target_timestamp_ns"]),states[mode],ARGS,2);accepted=bool(temporal["temporal_ok"])
   newpoint=np.asarray(multi["point"],float);comparable=bool(old_success and multi["solver_success"] and np.all(np.isfinite(oldpoint)) and np.all(np.isfinite(newpoint)))
   oldobj=huber_objective(oldpoint,selected,anchors,height) if comparable else math.nan;newobj=huber_objective(newpoint,selected,anchors,height) if multi["solver_success"] else math.nan;distance=float(np.linalg.norm(newpoint-oldpoint)) if comparable else math.nan
   segment=segment_at(int(row["target_timestamp_ns"]));truth=xy.get(segment);old_error=float(np.linalg.norm(oldpoint-truth)) if truth is not None and old_accepted and np.all(np.isfinite(oldpoint)) else math.nan;new_error=float(np.linalg.norm(newpoint-truth)) if truth is not None and accepted and np.all(np.isfinite(newpoint)) else math.nan
   result.append({"dataset":info["dataset"],"run":info["run"],"scheme":scheme,"mode":mode,"target_timestamp_ns":row["target_timestamp_ns"],"trajectory_index":row["trajectory_index"],"source_combination":row["source_combination"],"source_rows":row["source_rows"],"source_timestamps_ns":row["source_timestamps_ns"],"gate_and_source_unchanged":1,"anchor_count":row["anchor_count"],"single_success":int(old_success),"multistart_success":int(multi["solver_success"]),"single_accepted":int(old_accepted),"multistart_accepted":int(accepted),"single_x":oldpoint[0],"single_y":oldpoint[1],"multistart_x":newpoint[0],"multistart_y":newpoint[1],"position_change_m":distance,"single_huber_objective":oldobj,"multistart_huber_objective":newobj,"objective_reduction":oldobj-newobj if comparable else math.nan,"multistart_objective_higher":int(comparable and newobj>oldobj+1e-9),"final_candidate":multi["final_candidate"],"single_max_residual_m":row.get("range_residual_max_m",math.nan),"multistart_max_residual_m":multi["maximum_abs"],"validated_subset_count":multi.get("validated_count",0),"subset_dispersion_m":multi.get("dispersion",math.nan),"multistart_start_count":multi["start_count"],"cached":multi.get("cached",0),"elapsed_s":elapsed,"segment_id":segment if segment else "","single_stop_error_m":old_error,"multistart_stop_error_m":new_error,"stop_error_change_m":new_error-old_error if finite(old_error) and finite(new_error) else math.nan,**temporal})
   runtime.append(elapsed)
 return result,runtime

def add_jumps(rows):
 for solver in ("single","multistart"):
  last={}
  for r in sorted(rows,key=lambda x:(x["dataset"],x["run"],x["scheme"],x["mode"],int(x["target_timestamp_ns"]))):
   r[f"{solver}_continuous_jump_m"]=math.nan;key=(r["dataset"],r["run"],r["scheme"],r["mode"]);accepted=bool(r[f"{solver}_accepted"])
   if not accepted:continue
   point=np.asarray([r[f"{solver}_x"],r[f"{solver}_y"]],float);index=int(r["trajectory_index"])
   if key in last and index==last[key][0]+1:r[f"{solver}_continuous_jump_m"]=float(np.linalg.norm(point-last[key][1]))
   last[key]=(index,point)

def aggregate(rows):
 out=[]
 keys=sorted(set((x["dataset"],x["run"],x["scheme"],x["mode"]) for x in rows))
 for key in keys:
  q=[x for x in rows if (x["dataset"],x["run"],x["scheme"],x["mode"])==key];changed=[x for x in q if finite(x["position_change_m"])]
  olderr=[x["single_stop_error_m"] for x in q];newerr=[x["multistart_stop_error_m"] for x in q];om=metric(olderr);nm=metric(newerr);oj=metric(x["single_continuous_jump_m"] for x in q);nj=metric(x["multistart_continuous_jump_m"] for x in q)
  out.append({"dataset":key[0],"run":key[1],"scheme":key[2],"mode":key[3],"record_count":len(q),"single_success_count":sum(x["single_success"] for x in q),"multistart_success_count":sum(x["multistart_success"] for x in q),"single_accepted_count":sum(x["single_accepted"] for x in q),"multistart_accepted_count":sum(x["multistart_accepted"] for x in q),"position_changed_count":sum(x["position_change_m"]>1e-6 for x in changed),"change_gt0_1_count":sum(x["position_change_m"]>.1 for x in changed),"change_gt1_count":sum(x["position_change_m"]>1 for x in changed),"change_gt5_count":sum(x["position_change_m"]>5 for x in changed),"change_gt10_count":sum(x["position_change_m"]>10 for x in changed),"objective_lower_count":sum(x["objective_reduction"]>1e-9 for x in changed),"objective_higher_count":sum(x["multistart_objective_higher"] for x in changed),"average_start_count":float(np.mean([x["multistart_start_count"] for x in q if x["multistart_start_count"]])) if any(x["multistart_start_count"] for x in q) else 0.,**{f"single_stop_{k}":v for k,v in om.items()},**{f"multistart_stop_{k}":v for k,v in nm.items()},"stop_improved_count":sum(finite(x["stop_error_change_m"]) and x["stop_error_change_m"]<0 for x in q),"stop_worsened_count":sum(finite(x["stop_error_change_m"]) and x["stop_error_change_m"]>0 for x in q),"single_jump_p95_m":oj["p95"],"single_jump_max_m":oj["maximum"],"multistart_jump_p95_m":nj["p95"],"multistart_jump_max_m":nj["maximum"]})
 return out

def main(argv=None):
 a=parser().parse_args(argv);prepare(a.output_dir,a.overwrite)
 if a.cross_bag_results.name!="run_20260915_174500_retry1":raise ValueError("cross-Bag input must be formal retry1")
 inputs=[];allrows=[];runtimes=[];cache={};fit_cache={}
 infos=list(datasets(a.text3_results,a.cross_bag_results));lookups={}
 for info in infos:
  key=(str(info["decision"]),info["cross"])
  if key not in lookups:lookups[key]=decision_lookup(info["decision"],info["cross"])
  for name,path in {**info["manifest"],"formal_positions":info["position_files"][0]}.items():
   if path.is_file():inputs.append({"dataset":info["dataset"],"run":info["run"],"name":name,"path":str(path),"size_bytes":path.stat().st_size,"sha256":sha256(path)})
  rows,times=process_dataset(info,lookups[key],cache,fit_cache);allrows+=rows;runtimes+=times;print("processed",info["dataset"],info["run"],"rows",len(rows),"solution_cache",len(cache),"fit_cache",len(fit_cache),flush=True)
 add_jumps(allrows);agg=aggregate(allrows)
 comparable=[x for x in allrows if finite(x["single_huber_objective"]) and finite(x["multistart_huber_objective"])]
 if any(x["multistart_huber_objective"]>x["single_huber_objective"]+1e-9 for x in comparable):raise RuntimeError("multistart objective exceeded single-start")
 if any(sum(x["multistart_success"] for x in allrows if (x["dataset"],x["run"],x["scheme"],x["mode"])==k)<sum(x["single_success"] for x in allrows if (x["dataset"],x["run"],x["scheme"],x["mode"])==k) for k in set((x["dataset"],x["run"],x["scheme"],x["mode"]) for x in allrows)):raise RuntimeError("multistart reduced solver success")
 changed=[x for x in allrows if finite(x["position_change_m"]) and x["position_change_m"]>1e-6]
 stoprows=[x for x in allrows if x["segment_id"]!="" and (finite(x["single_stop_error_m"]) or finite(x["multistart_stop_error_m"]))]
 maxtrace=[x for x in allrows if x["dataset"]=="old_bag" and int(x["target_timestamp_ns"])==30703441568000]
 target=[x for x in maxtrace if x["mode"]=="validated_subset_median" and x["scheme"]=="status_only"]
 if not target or not all(abs(x["single_stop_error_m"]-11.712491485032386)<1e-9 and abs(x["multistart_stop_error_m"]-.4312360663761251)<1e-6 for x in target):raise RuntimeError("11.712 m regression failed")
 out=a.output_dir;write_csv(out/"input_manifest.csv",inputs);write_csv(out/"per_solution_comparison.csv",allrows);write_csv(out/"aggregate_comparison.csv",agg);write_csv(out/"stop_error_comparison.csv",stoprows);write_csv(out/"changed_solution_records.csv",changed);write_csv(out/"maximum_error_trace.csv",maxtrace)
 runtime=[{"total_wall_s":sum(runtimes),"measured_call_count":len(runtimes),"unique_solution_cache_entries":len(cache),"unique_multistart_fit_cache_entries":len(fit_cache),"mean_dispatch_s":float(np.mean(runtimes)),"median_dispatch_s":float(np.median(runtimes)),"cache_hit_count":sum(x["cached"] for x in allrows),"nonzero_start_record_count":sum(x["multistart_start_count"]>0 for x in allrows),"mean_start_count":float(np.mean([x["multistart_start_count"] for x in allrows if x["multistart_start_count"]]))}];write_csv(out/"runtime_statistics.csv",runtime)
 fig,ax=plt.subplots(figsize=(7,7));x=[r["single_stop_error_m"] for r in stoprows if finite(r["single_stop_error_m"]) and finite(r["multistart_stop_error_m"])];y=[r["multistart_stop_error_m"] for r in stoprows if finite(r["single_stop_error_m"]) and finite(r["multistart_stop_error_m"])];ax.scatter(x,y,s=4,alpha=.3);limit=max(x+y) if x else 1;ax.plot([0,limit],[0,limit],'k--');ax.set(xlabel="single-start stop error m",ylabel="multistart stop error m");ax.grid();fig.tight_layout();fig.savefig(out/"position_error_before_after.png",dpi=150);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,7));x=[r["single_huber_objective"] for r in comparable];y=[r["multistart_huber_objective"] for r in comparable];ax.scatter(x,y,s=3,alpha=.25);limit=max(x+y) if x else 1;ax.plot([0,limit],[0,limit],'k--');ax.set(xlabel="single-start Huber objective",ylabel="multistart Huber objective");ax.grid();fig.tight_layout();fig.savefig(out/"solver_objective_before_after.png",dpi=150);plt.close(fig)
 summary={"scope":"solver initialization only; saved gates and associations","schemes":list(SCHEMES),"modes":list(MODES),"objective_tolerance":1e-9,"record_count":len(allrows),"wrong_branch_definition":"position change >0.1 m and Huber objective reduction >1e-9","wrong_branch_count":sum(x["position_change_m"]>.1 and x["objective_reduction"]>1e-9 for x in comparable),"objective_higher_count":sum(x["multistart_objective_higher"] for x in comparable),"solver_success_not_reduced":True,"maximum_error_regression":{"record_count":len(target),"single_error_m":11.712491485032386,"multistart_error_m":.4312360663761251},"stop_improved_count":sum(finite(x["stop_error_change_m"]) and x["stop_error_change_m"]<0 for x in stoprows),"stop_worsened_count":sum(finite(x["stop_error_change_m"]) and x["stop_error_change_m"]>0 for x in stoprows),"runtime":runtime[0],"parameters_or_gates_changed":False}
 (out/"validation_summary.yaml").write_text(yaml.safe_dump(BASE.yaml_plain(summary),sort_keys=False,allow_unicode=True))
 print("output_dir",out);print("records",len(allrows),"changed",len(changed),"wrong_branch",summary["wrong_branch_count"]);print("stop improved/worsened",summary["stop_improved_count"],summary["stop_worsened_count"]);print("runtime",runtime[0])
if __name__=="__main__":main()
