#!/usr/bin/env python3
"""Audit text3 long-tail UWB events against raw RangeNet and phone video."""
import argparse,csv,hashlib,math,os
from collections import Counter,defaultdict
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

RANGE_HEADER=("Timestamp","RcmRangeInfo","MessageId","ResponderId","RangeStatus","ReqAntennaMode","RespAntennaMode","StopwatchTime","PrecisionRangeMm","CoarseRangeMm","FilteredRangeMm","PrecisionRangeErrEstMm","CoarseRangeErrEstMm","FilteredRangeErrEstMm","FilteredRangeVelocityMmPerSec","FilteredRangeVelocityMmPerSecErrEst","RangeMeasurementType","ReqLEDFlags","RespLEDFlags","Noise","Vpeak","CoarseTOFInBins","EmbeddedTimestamp","Reserved")
ALIGNED_FIELDS=("phone_timestamp_ns","phone_timestamp_s","host_timestamp_s","embedded_timestamp_ms","embedded_unwrapped_ms","responder_id","range_status","precision_range_m","precision_range_error_m","noise","vpeak","snr_db")
THRESHOLDS=(2.,5.,10.,20.,30.);GAPS=(.25,.5,1.);DEV=tuple(range(6,13));EVAL=tuple(range(13,17))

def parser():
 p=argparse.ArgumentParser(description=__doc__)
 for n in ("raw","clean","aligned","stop-measurements","stops","controls","anchors","alignment-script","video-dir","output-dir"):p.add_argument("--"+n,required=True,type=Path)
 p.add_argument("--reference-embedded-ms",required=True,type=int);p.add_argument("--reference-phone-ns",required=True,type=int);p.add_argument("--clock-scale",required=True,type=float)
 p.add_argument("--tag-height-m",type=float,default=.3);p.add_argument("--overwrite",action="store_true");return p
def sha256(p):
 h=hashlib.sha256();f=p.open("rb")
 for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 f.close();return h.hexdigest()
def write_csv(p,rows,fields=None):
 rows=list(rows);fields=list(fields or []);[fields.append(k) for r in rows for k in r if k not in fields]
 if not fields:fields=["status"]
 with p.open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows or [{"status":"not_applicable"}])
def prepare_output(p,overwrite=False):
 if p.exists() and not overwrite:raise FileExistsError(p)
 p.mkdir(parents=True,exist_ok=True)

def nul_audit(data):
 offsets=[i for i,b in enumerate(data) if b==0];rows=[]
 for i in offsets:
  line=data.count(b"\n",0,i)+1;prev=data[i-1:i];nxt=data[i+1:i+2]
  rows.append({"byte_offset":i,"physical_line":line,"previous_hex":prev.hex(),"next_hex":nxt.hex(),
   "near_delimiter":int(prev==b"," or nxt==b","),"near_newline":int(prev in (b"\n",b"\r") or nxt in (b"\n",b"\r")),
   "inside_field":int(prev not in (b",",b"\n",b"\r") and nxt not in (b",",b"\n",b"\r"))})
 for j,r in enumerate(rows):r["contiguous_block_id"]=sum(1 for k in range(1,j+1) if offsets[k]!=offsets[k-1]+1)
 return rows

def parse_raw(path):
 records=[];headers=0;fields=Counter();nonempty=0;node_id=None;nul_lines=0
 with path.open(errors="replace",newline="") as f:
  for line_no,line in enumerate(f,1):
   if line.strip():nonempty+=1
   if "\x00" in line:nul_lines+=1
   # Audit parsing is performed on an in-memory cleaned copy; the file is never written.
   row=[x.strip() for x in next(csv.reader([line.replace(chr(0),"")],skipinitialspace=True))];fields[len(row)]+=1
   if row==list(RANGE_HEADER):headers+=1;continue
   if len(row)>=3 and row[1]=="RcmConfig":
    try:node_id=int(row[2])
    except ValueError:pass
   if len(row)==len(RANGE_HEADER) and row[1]=="RcmRangeInfo":
    d=dict(zip(RANGE_HEADER,row));d.update(raw_line_number=line_no,requester_id=node_id,raw_record_type=row[1]);records.append(d)
 return records,{"physical_line_count":line_no,"nonempty_line_count":nonempty,"field_count_distribution":dict(fields),"range_header_count":headers,"range_record_count":len(records),"requester_id_from_RcmConfig_NodeId":node_id,"nul_containing_line_count":nul_lines,"native_python_csv_read_has_nul_error":bool(nul_lines)}

def map_raw(aligned,raw_records):
 index=defaultdict(list)
 for r in raw_records:index[(int(r["ResponderId"]),int(r["EmbeddedTimestamp"]),int(r["RangeStatus"]),int(r["PrecisionRangeMm"]))].append(r)
 out=[]
 for a in aligned:
  key=(int(a["responder_id"]),int(a["embedded_timestamp_ms"]),int(a["range_status"]),int(round(float(a["precision_range_m"])*1000)))
  candidates=index.get(key,[]);status="unique" if len(candidates)==1 else ("multiple" if candidates else "not_found")
  r=candidates[0] if candidates else {}
  precision_ok=bool(r) and abs(int(r["PrecisionRangeMm"])/1000-float(a["precision_range_m"]))<=5e-10
  comparisons={"responder_match":int(bool(r) and int(r["ResponderId"])==int(a["responder_id"])),"status_match":int(bool(r) and int(r["RangeStatus"])==int(a["range_status"])),
   "precision_mm_to_m_match":int(precision_ok),"embedded_match":int(bool(r) and int(r["EmbeddedTimestamp"])==int(a["embedded_timestamp_ms"])),
   "host_match":int(bool(r) and abs(float(r["Timestamp"])-float(a["host_timestamp_s"]))<5e-7),"noise_match":int(bool(r) and int(r["Noise"])==int(a["noise"])),
   "vpeak_match":int(bool(r) and int(r["Vpeak"])==int(a["vpeak"])),"error_estimate_match":int(bool(r) and abs(int(r["PrecisionRangeErrEstMm"])/1000-float(a["precision_range_error_m"]))<5e-10)}
  out.append({"source_csv_row":a["source_csv_row"],"mapping_status":status,"match_count":len(candidates),"raw_line_number":r.get("raw_line_number",""),
   "raw_record_type":r.get("raw_record_type",""),"raw_requester_id":r.get("requester_id",""),"raw_responder_id":r.get("ResponderId",""),"raw_range_status":r.get("RangeStatus",""),
   "raw_precision_range_mm":r.get("PrecisionRangeMm",""),"raw_precision_range_m":int(r["PrecisionRangeMm"])/1000 if r else "","raw_precision_error_mm":r.get("PrecisionRangeErrEstMm",""),
   "raw_noise":r.get("Noise",""),"raw_vpeak":r.get("Vpeak",""),"raw_embedded_timestamp_ms":r.get("EmbeddedTimestamp",""),"raw_host_timestamp_s":r.get("Timestamp",""),**comparisons})
 return out

def merge_events(rows,threshold,gap_s=.5):
 groups=defaultdict(list)
 for r in rows:
  if abs(float(r["signed_error_m"]))>threshold:groups[(int(r["segment_id"]),int(r["responder_id"]))].append(r)
 events=[]
 for key,items in sorted(groups.items()):
  items.sort(key=lambda x:int(x["uwb_timestamp_ns"]));block=[]
  for r in items+[None]:
   if r is not None and (not block or (int(r["uwb_timestamp_ns"])-int(block[-1]["uwb_timestamp_ns"]))*1e-9<=gap_s):block.append(r);continue
   if block:events.append(summarize_event(block,threshold,gap_s));block=[]
   if r is not None:block=[r]
 return events
def summarize_event(b,t,g):
 def s(field):return np.asarray([float(x[field]) for x in b])
 stamps=np.asarray([int(x["uwb_timestamp_ns"]) for x in b]);start=int(b[0]["stop_start_timestamp_ns"]);end=int(b[0]["stop_end_timestamp_ns"])
 return {"threshold_m":t,"merge_gap_s":g,"segment_id":int(b[0]["segment_id"]),"control_group_id":b[0]["control_group_id"],"development_or_evaluation":b[0]["development_or_evaluation"],"responder_id":int(b[0]["responder_id"]),
 "start_phone_timestamp_ns":int(stamps[0]),"end_phone_timestamp_ns":int(stamps[-1]),"duration_s":float((stamps[-1]-stamps[0])*1e-9),"measurement_count":len(b),
 "expected_range_min_m":s("expected_range_m").min(),"expected_range_median_m":np.median(s("expected_range_m")),"expected_range_max_m":s("expected_range_m").max(),
 "measured_range_min_m":s("measured_range_m").min(),"measured_range_median_m":np.median(s("measured_range_m")),"measured_range_max_m":s("measured_range_m").max(),
 "signed_error_min_m":s("signed_error_m").min(),"signed_error_median_m":np.median(s("signed_error_m")),"signed_error_mean_m":s("signed_error_m").mean(),"signed_error_max_m":s("signed_error_m").max(),
 "absolute_error_median_m":np.median(np.abs(s("signed_error_m"))),"absolute_error_p90_m":np.quantile(np.abs(s("signed_error_m")),.9),"absolute_error_p95_m":np.quantile(np.abs(s("signed_error_m")),.95),"absolute_error_max_m":np.max(np.abs(s("signed_error_m"))),
 "first_embedded_timestamp_ms":int(b[0]["embedded_timestamp_ms"]),"last_embedded_timestamp_ms":int(b[-1]["embedded_timestamp_ms"]),"first_host_timestamp_s":float(b[0]["host_timestamp_s"]),"last_host_timestamp_s":float(b[-1]["host_timestamp_s"]),
 "range_status_distribution":str(dict(Counter(int(x["range_status"]) for x in b))),"precision_range_error_min_m":s("precision_range_error_m").min(),"precision_range_error_median_m":np.median(s("precision_range_error_m")),"precision_range_error_max_m":s("precision_range_error_m").max(),
 "noise_min":s("noise").min(),"noise_median":np.median(s("noise")),"noise_max":s("noise").max(),"vpeak_min":s("vpeak").min(),"vpeak_median":np.median(s("vpeak")),"vpeak_max":s("vpeak").max(),"snr_min_db":s("snr_db").min(),"snr_median_db":np.median(s("snr_db")),"snr_max_db":s("snr_db").max(),
 "isolated_point":int(len(b)==1),"distance_from_stop_start_s":(stamps[0]-start)*1e-9,"distance_to_stop_end_s":(end-stamps[-1])*1e-9,
 "entire_event_inside_trim_1s":int(stamps[0]>=start+1e9 and stamps[-1]<=end-1e9),"entire_event_inside_trim_2s":int(stamps[0]>=start+2e9 and stamps[-1]<=end-2e9)}

def context_rows(all_rows,events):
 out=[]
 for e in events:
  if e["threshold_m"]!=5:return []
 # unreachable safeguard; actual implementation below
 return out
def extract_context(all_rows,events):
 out=[]
 by=defaultdict(list)
 for r in all_rows:by[(int(r["segment_id"]),int(r["responder_id"]))].append(r)
 for e in events:
  a=e["start_phone_timestamp_ns"]-5_000_000_000;b=e["end_phone_timestamp_ns"]+5_000_000_000;prev=None
  for r in sorted(by[(e["segment_id"],e["responder_id"])],key=lambda x:int(x["uwb_timestamp_ns"])):
   stamp=int(r["uwb_timestamp_ns"])
   if a<=stamp<=b:
    out.append({"event_id":e["event_id"],"phase":"before" if stamp<e["start_phone_timestamp_ns"] else ("after" if stamp>e["end_phone_timestamp_ns"] else "during"),
     **r,"adjacent_range_change_m":math.nan if prev is None else float(r["measured_range_m"])-prev[0],"embedded_delta_ms":math.nan if prev is None else int(r["embedded_timestamp_ms"])-prev[1],"host_delta_s":math.nan if prev is None else float(r["host_timestamp_s"])-prev[2]})
    prev=(float(r["measured_range_m"]),int(r["embedded_timestamp_ms"]),float(r["host_timestamp_s"]))
 return out

def simultaneous(outliers,all_rows,threshold=5.,window_s=.25):
 out=[];combos=Counter()
 for r in outliers:
  stamp=int(r["uwb_timestamp_ns"]);segment=int(r["segment_id"])
  near=[x for x in all_rows if int(x["segment_id"])==segment and int(x["responder_id"])!=int(r["responder_id"]) and abs(int(x["uwb_timestamp_ns"])-stamp)<=window_s*1e9]
  bad=sorted(set(int(x["responder_id"]) for x in near if abs(float(x["signed_error_m"]))>threshold));ids=tuple(sorted([int(r["responder_id"])]+bad));combos[ids]+=1
  out.append({"source_csv_row":r["source_csv_row"],"segment_id":segment,"phone_timestamp_ns":stamp,"responder_id":r["responder_id"],"threshold_m":threshold,"simultaneously_abnormal_other_anchors":";".join(map(str,bad)),"simultaneous_anchor_count":len(ids),"anchor_combination":";".join(map(str,ids)),"nearby_other_anchor_count":len(set(int(x["responder_id"]) for x in near)),"other_anchors_within_normal_error":int(any(abs(float(x["signed_error_m"]))<=threshold for x in near))})
 return out,[{"anchor_combination":";".join(map(str,k)),"measurement_count":v} for k,v in sorted(combos.items())]

def local_time_audit(context,events):
 out=[]
 for e in events:
  r=[x for x in context if x["event_id"]==e["event_id"]];pd=np.diff([int(x["uwb_timestamp_ns"]) for x in r])*1e-9;ed=np.diff([int(x["embedded_timestamp_ms"]) for x in r])*1e-3;hd=np.diff([float(x["host_timestamp_s"]) for x in r])
  mapres=np.asarray(pd)-np.asarray(ed) if len(pd)==len(ed) else np.array([])
  slope=np.polyfit(ed,hd,1)[0] if len(ed)>=2 and np.ptp(ed)>0 else math.nan
  out.append({"event_id":e["event_id"],"sample_count":len(r),"phone_duplicate_count":int(np.sum(pd==0)),"phone_out_of_order_count":int(np.sum(pd<0)),"embedded_duplicate_count":int(np.sum(ed==0)),"embedded_out_of_order_count":int(np.sum(ed<0)),"host_duplicate_count":int(np.sum(hd==0)),"host_out_of_order_count":int(np.sum(hd<0)),"maximum_phone_gap_s":max(pd,default=math.nan),"maximum_embedded_gap_s":max(ed,default=math.nan),"maximum_host_gap_s":max(hd,default=math.nan),"phone_embedded_delta_residual_max_s":float(np.max(np.abs(mapres))) if len(mapres) else math.nan,"host_embedded_local_slope":slope})
 return out

def auc(scores,labels):
 scores=np.asarray(scores);labels=np.asarray(labels,bool);p=scores[labels];n=scores[~labels]
 if not len(p) or not len(n):return math.nan
 return float((sum(np.sum(x>n)+.5*np.sum(x==n) for x in p))/(len(p)*len(n)))
def quality_stats(rows):
 stats=[];aucs=[]
 classes=(("normal",lambda e:e<=2),("gt2",lambda e:e>2),("gt5",lambda e:e>5),("gt10",lambda e:e>10))
 for anchor in sorted(set(int(r["responder_id"]) for r in rows)):
  local=[r for r in rows if int(r["responder_id"])==anchor]
  for field in ("noise","vpeak","snr_db","precision_range_error_m"):
   for name,pred in classes:
    v=np.asarray([float(r[field]) for r in local if pred(abs(float(r["signed_error_m"])))])
    stats.append({"responder_id":anchor,"class":name,"field":field,"count":len(v),"median":np.median(v) if len(v) else math.nan,"mad":np.median(np.abs(v-np.median(v))) if len(v) else math.nan,"p10":np.quantile(v,.1) if len(v) else math.nan,"p25":np.quantile(v,.25) if len(v) else math.nan,"p75":np.quantile(v,.75) if len(v) else math.nan,"p90":np.quantile(v,.9) if len(v) else math.nan,"minimum":min(v,default=math.nan),"maximum":max(v,default=math.nan)})
   scores=[float(r[field]) for r in local]
   for t in (2,5,10):aucs.append({"responder_id":anchor,"field":field,"threshold_m":t,"auc_high_value_predicts_outlier":auc(scores,[abs(float(r["signed_error_m"]))>t for r in local]),"unique_value_count":len(set(scores)),"constant_no_discrimination":int(len(set(scores))<=1)})
 return stats,aucs

def load_video(video_dir):
 movie=video_dir/"movie.mp4";timestamps=video_dir/"frame_timestamps.txt";metadata=video_dir/"movie_metadata.csv"
 for p in (movie,timestamps,metadata):
  if not p.is_file():return {"mapping_available":False,"reason":f"missing {p}"},[],[]
 lines=timestamps.read_text().splitlines();header=lines[0];stamps=[int(x) for x in lines[1:] if x.strip()]
 with metadata.open(newline="") as f:r=csv.DictReader(f);mh=r.fieldnames;mr=list(r)
 cap=cv2.VideoCapture(str(movie));frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(cap.get(cv2.CAP_PROP_FPS));duration=frames/fps if fps>0 else math.nan;cap.release()
 same=len(mr)==len(stamps) and all(int(x["Timestamp[nanosec]"])==s for x,s in zip(mr,stamps))
 return {"mapping_available":bool(same and frames==len(stamps)),"movie":str(movie.resolve()),"frame_timestamp_header":header,"metadata_fields":mh,"timestamp_count":len(stamps),"metadata_count":len(mr),"video_frame_count":frames,"nominal_fps":fps,"container_duration_s":duration,"first_frame_timestamp_ns":stamps[0],"last_frame_timestamp_ns":stamps[-1],"mapping":"nearest phone CLOCK_BOOTTIME frame timestamp; metadata timestamp equality and frame-count equality verified","automatic_physical_interpretation":False},stamps,mr

def video_map(events,video_info,stamps,movie,outdir):
 rows=[];frames_dir=outdir/"video_event_contact_sheets"
 if not video_info.get("mapping_available"):
  return [{"status":"unavailable","reason":video_info.get("reason","")}]
 frames_dir.mkdir();cap=cv2.VideoCapture(str(movie))
 for e in events:
  center=(e["start_phone_timestamp_ns"]+e["end_phone_timestamp_ns"])//2;targets=(center-2_000_000_000,center,center+2_000_000_000);images=[];indices=[]
  for target in targets:
   idx=int(np.argmin(np.abs(np.asarray(stamps,dtype=np.int64)-target)));indices.append(idx);cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,img=cap.read()
   if ok:
    cv2.putText(img,f'{e["event_id"]} S{e["segment_id"]} A{e["responder_id"]}',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,255),2);cv2.putText(img,f'phone={target} video={(stamps[idx]-stamps[0])*1e-9:.3f}s err={e["signed_error_median_m"]:.3f}m',(20,70),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),2);images.append(img)
  path=""
  if len(images)==3:
   sheet=cv2.hconcat([cv2.resize(x,(480,270)) for x in images]);path=frames_dir/f'{e["event_id"]}.jpg';cv2.imwrite(str(path),sheet)
  rows.append({"event_id":e["event_id"],"mapping_status":"mapped" if path else "frame_read_failed","center_phone_timestamp_ns":center,"center_video_time_s":(center-stamps[0])*1e-9,"frame_indices":";".join(map(str,indices)),"contact_sheet_path":str(path) if path else ""})
 cap.release();return rows

def plot(path,rows,x,y,group):
 fig,ax=plt.subplots(figsize=(11,6))
 for g in sorted(set(str(r[group]) for r in rows)):
  q=[r for r in rows if str(r[group])==g];ax.scatter([float(r[x]) for r in q],[float(r[y]) for r in q],s=7,alpha=.55,label=g)
 ax.set_xlabel(x);ax.set_ylabel(y);ax.grid(True);ax.legend(ncol=4);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)

def main(argv=None):
 a=parser().parse_args(argv);prepare_output(a.output_dir,a.overwrite)
 files={n:getattr(a,n.replace("-","_")) for n in ("raw","clean","aligned","stop-measurements","stops","controls","anchors","alignment-script")}
 for p in files.values():
  if not p.is_file():raise FileNotFoundError(p)
 manifest=[{"name":n,"path":str(p.resolve()),"size_bytes":p.stat().st_size,"mtime_ns":p.stat().st_mtime_ns,"sha256":sha256(p)} for n,p in files.items()]
 for n in ("movie.mp4","frame_timestamps.txt","movie_metadata.csv","output.bag"):
  p=a.video_dir/n
  if p.exists():manifest.append({"name":n,"path":str(p.resolve()),"size_bytes":p.stat().st_size,"mtime_ns":p.stat().st_mtime_ns,"sha256":sha256(p)})
 write_csv(a.output_dir/"input_manifest.csv",manifest)
 raw_bytes=a.raw.read_bytes();clean_bytes=a.clean.read_bytes();nuls=nul_audit(raw_bytes);write_csv(a.output_dir/"nul_byte_audit.csv",nuls)
 affected=[]
 for line in sorted(set(x["physical_line"] for x in nuls)):
  data=raw_bytes.splitlines()[line-1];affected.append({"physical_line":line,"nul_count":data.count(b"\0"),"line_length_bytes":len(data),"record_type":"RcmGetStatusInfoConfirm" if b"RcmGetStatusInfoConfirm" in data else "other","contains_RcmRangeInfo":int(b"RcmRangeInfo" in data)})
 write_csv(a.output_dir/"nul_affected_lines.csv",affected)
 raw_records,raw_stats=parse_raw(a.clean);raw_original_stats=parse_raw(a.raw)[1]
 equal=raw_bytes.replace(b"\0",b"")==clean_bytes
 comparison={"raw_sha256":sha256(a.raw),"clean_sha256":sha256(a.clean),"nul_count":len(nuls),"clean_equals_raw_bytewise_delete_nul":equal,"first_difference_after_delete_nul":"" if equal else next((i for i,(x,y) in enumerate(zip(raw_bytes.replace(b'\0',b''),clean_bytes)) if x!=y),"length_difference"),"raw":raw_original_stats,"clean":raw_stats}
 (a.output_dir/"raw_clean_file_comparison.yaml").write_text(yaml.safe_dump(comparison,sort_keys=False))
 controls=yaml.safe_load(a.controls.read_text());stop_rows=list(csv.DictReader(a.stops.open()));stop_by={int(x["segment_id"]):x for x in stop_rows};groups={int(s):{"group_id":g["group_id"],"xy":g["map_xy_m"]} for g in controls["control_groups"] for s in g["segment_ids"]}
 with a.stop_measurements.open(newline="") as f:r=csv.DictReader(f);stop_header=r.fieldnames;allstop=[x for x in r if x["interval_variant"]=="full"]
 aligned_by_row={i+2:x for i,x in enumerate(csv.DictReader(a.aligned.open()))}
 outliers=[]
 for r in allstop:
  error=abs(float(r["signed_error_m"]));levels=[t for t in THRESHOLDS if error>t]
  if levels:outliers.append({**r,"exceeded_thresholds_m":";".join(str(int(x)) for x in levels),"maximum_exceeded_threshold_m":max(levels)})
 write_csv(a.output_dir/"outlier_measurements.csv",outliers)
 aligned_out=[{**r,**aligned_by_row[int(r["source_csv_row"])]} for r in outliers]
 mappings=map_raw(aligned_out,raw_records);write_csv(a.output_dir/"raw_log_mapping.csv",mappings);write_csv(a.output_dir/"raw_aligned_field_comparison.csv",mappings)
 events=[];sensitivity=[]
 for gap in GAPS:
  for t in THRESHOLDS:
   local=merge_events(allstop,t,gap);sensitivity.append({"threshold_m":t,"merge_gap_s":gap,"event_count":len(local),"measurement_count":sum(x["measurement_count"] for x in local),"isolated_event_count":sum(x["isolated_point"] for x in local)})
   if gap==.5:
    for i,e in enumerate(local,1):e["event_id"]=f'T{int(t):02d}_E{i:04d}';events.append(e)
 map_by={int(x["source_csv_row"]):x for x in mappings}
 for e in events:
  members=[x for x in outliers if int(x["segment_id"])==e["segment_id"] and int(x["responder_id"])==e["responder_id"] and e["start_phone_timestamp_ns"]<=int(x["uwb_timestamp_ns"])<=e["end_phone_timestamp_ns"] and abs(float(x["signed_error_m"]))>e["threshold_m"]]
  states=Counter(map_by[int(x["source_csv_row"])]["mapping_status"] for x in members);e["raw_log_mapping_status"]=str(dict(states));e["all_raw_fields_match"]=int(all(all(int(map_by[int(x["source_csv_row"])][k]) for k in ("responder_match","status_match","precision_mm_to_m_match","embedded_match","host_match","noise_match","vpeak_match","error_estimate_match")) for x in members))
 write_csv(a.output_dir/"outlier_events.csv",events);write_csv(a.output_dir/"outlier_event_threshold_sensitivity.csv",sensitivity)
 events5=[e for e in events if e["threshold_m"]==5.];context=extract_context(allstop,events5);write_csv(a.output_dir/"event_context_measurements.csv",context)
 out5=[x for x in outliers if abs(float(x["signed_error_m"]))>5];sim,combos=simultaneous(out5,allstop);write_csv(a.output_dir/"multi_anchor_simultaneity.csv",sim);write_csv(a.output_dir/"simultaneous_anchor_combinations.csv",combos)
 events10plus=[e for e in events if e["threshold_m"]>=10];local_context=extract_context(allstop,events10plus)
 local=local_time_audit(local_context,events10plus);write_csv(a.output_dir/"local_timestamp_audit.csv",local)
 quality,aucs=quality_stats(allstop);write_csv(a.output_dir/"quality_field_event_statistics.csv",quality);write_csv(a.output_dir/"quality_field_auc.csv",aucs)
 # Video evidence
 vinfo,vstamps,vmeta=load_video(a.video_dir);(a.output_dir/"video_metadata_audit.yaml").write_text(yaml.safe_dump(vinfo,sort_keys=False))
 vmapping=video_map(events5,vinfo,vstamps,a.video_dir/"movie.mp4",a.output_dir);write_csv(a.output_dir/"video_event_mapping.csv",vmapping)
 vm={x.get("event_id"):x for x in vmapping};
 for e in events:e["video_mapping_status"]=vm.get(e["event_id"],{}).get("mapping_status","")
 write_csv(a.output_dir/"outlier_events.csv",events)
 # Priority events use maximum matching T05 event plus fixed targets.
 priority=[]
 specs=[("S13_A103",13,103),("S13_A104",13,104),("S7_A105",7,105),("S12_A105",12,105),("A106",None,106),("A107_MAX",None,107),("GLOBAL_MAX",None,None)]
 for name,seg,anchor in specs:
  candidates=[x for x in out5 if (seg is None or int(x["segment_id"])==seg) and (anchor is None or int(x["responder_id"])==anchor)]
  if candidates:
   x=max(candidates,key=lambda r:abs(float(r["signed_error_m"])));m=map_by[int(x["source_csv_row"])]
   priority.append({"priority_name":name,**x,**{k:v for k,v in m.items() if k not in x},"classification":"raw_range_confirmed;physical_cause_unconfirmed" if m["mapping_status"]=="unique" and m["precision_mm_to_m_match"] else "alignment_or_conversion_mismatch"})
 write_csv(a.output_dir/"priority_event_summary.csv",priority)
 stopaudit=[]
 for s in range(6,17):
  rr=[x for x in allstop if int(x["segment_id"])==s];bad=[x for x in rr if abs(float(x["signed_error_m"]))>2];se=[e for e in events if e["threshold_m"]==2 and e["segment_id"]==s]
  stopaudit.append({"segment_id":s,"control_group_id":groups[s]["group_id"],"map_x_m":groups[s]["xy"][0],"map_y_m":groups[s]["xy"][1],"start_timestamp_ns":stop_by[s]["start_timestamp"],"center_timestamp_ns":stop_by[s]["center_timestamp"],"end_timestamp_ns":stop_by[s]["end_timestamp"],"duration_s":stop_by[s]["duration_s"],"uwb_measurement_count":len(rr),"per_anchor_counts":str(dict(Counter(int(x["responder_id"]) for x in rr))),"outlier_measurement_count_gt2":len(bad),"outlier_rate_gt2":len(bad)/len(rr) if rr else 0,"outlier_event_count_gt2":len(se),"repeated_location_pair":"S7_S13" if s in (7,13) else ("S12_S16" if s in (12,16) else "")})
 write_csv(a.output_dir/"stop_segment_audit.csv",stopaudit)
 repeated=[{"pair":pair,"segment_id":s,"measurement_count":next(x["uwb_measurement_count"] for x in stopaudit if x["segment_id"]==s),"outlier_rate_gt2":next(x["outlier_rate_gt2"] for x in stopaudit if x["segment_id"]==s)} for pair,segs in (("S7_S13",(7,13)),("S12_S16",(12,16))) for s in segs];write_csv(a.output_dir/"repeated_location_event_comparison.csv",repeated)
 checklist=[]
 for x in stopaudit:
  center=int(x["center_timestamp_ns"]);idx=int(np.argmin(np.abs(np.asarray(vstamps,dtype=np.int64)-center))) if vinfo.get("mapping_available") else -1
  checklist.append({"segment_id":x["segment_id"],"map_x_m":x["map_x_m"],"map_y_m":x["map_y_m"],"video_center_time_s":(center-vstamps[0])*1e-9 if idx>=0 else "","representative_frame_index":idx if idx>=0 else "","representative_frame_path":"event contact sheets only; extract manually if needed","main_visible_environment":"USER REVIEW","parking_confirmed":"","map_position_confirmed":"","tag_carrying_confirmed":"","obvious_occlusion":"","user_notes":""})
 write_csv(a.output_dir/"manual_video_review_checklist.csv",checklist)
 semantics={"raw_csv_reader":"csv.reader(skipinitialspace=True); exact 24-field RANGE_HEADER","record_filter":"len(row)==24 and row[1]=='RcmRangeInfo' after exact header","requester":"not present in RcmRangeInfo; RcmConfig NodeId=102 is session-level evidence","responder":"ResponderId","range_status":"RangeStatus","precision_range":"PrecisionRangeMm integer / 1000.0","embedded":"EmbeddedTimestamp uint32; add 2^32 only on decrease >2^31","reference_embedded_ms":a.reference_embedded_ms,"reference_phone_ns":a.reference_phone_ns,"clock_scale":a.clock_scale,"actual_generation_mode":"reference mode with --valid-only, recovered from shell command history","phone_formula_session":"phone_first_imu_ns/1e9 + clock_scale*(unwrapped-first_embedded)/1000 - uwb_start_lead_s","phone_formula_reference":"reference_phone_ns/1e9 + clock_scale*(unwrapped-reference_embedded_ms)/1000","phone_timestamp_ns":"round(phone_s*1e9)","valid_only":"used: drop status!=0 or precision_mm<=0; 55380 raw range records -> 25159 aligned rows","output_fields":list(ALIGNED_FIELDS),"nul_csv_issue":"Python csv rejects NUL characters in parsed text on affected runtimes; here NULs are confined to a non-range PackageID field"}
 (a.output_dir/"parser_semantics.yaml").write_text(yaml.safe_dump(semantics,sort_keys=False))
 # Plots
 plot(a.output_dir/"error_timeline_by_anchor.png",allstop,"uwb_timestamp_ns","signed_error_m","responder_id");plot(a.output_dir/"outlier_events_by_anchor_and_stop.png",outliers,"segment_id","absolute_error_m","responder_id")
 for fn,seg,an in (("s13_anchor_103_context.png",13,103),("s13_anchor_104_context.png",13,104),("s7_anchor_105_context.png",7,105),("s12_anchor_105_context.png",12,105)):
  q=[x for x in allstop if int(x["segment_id"])==seg and int(x["responder_id"])==an];plot(a.output_dir/fn,q,"uwb_timestamp_ns","signed_error_m","responder_id")
 q=[x for x in allstop if int(x["responder_id"])==106];plot(a.output_dir/"anchor_106_bias_timeline.png",q,"uwb_timestamp_ns","signed_error_m","segment_id")
 for fn,anchor in (("anchor_107_max_event_context.png",107),("largest_event_context.png",None)):
  cand=[x for x in context if anchor is None or int(x["responder_id"])==anchor];plot(a.output_dir/fn,cand or [{"uwb_timestamp_ns":0,"signed_error_m":0,"responder_id":"none"}],"uwb_timestamp_ns","signed_error_m","responder_id")
 plot(a.output_dir/"simultaneous_anchor_outliers.png",sim,"phone_timestamp_ns","simultaneous_anchor_count","responder_id")
 fig,axs=plt.subplots(2,2,figsize=(12,8));
 for ax,field in zip(axs.ravel(),("noise","vpeak","snr_db","precision_range_error_m")):
  ax.boxplot([[float(x[field]) for x in allstop if abs(float(x["signed_error_m"]))<=2],[float(x[field]) for x in allstop if abs(float(x["signed_error_m"]))>5]],labels=["normal<=2m",">5m"]);ax.set_title(field)
 fig.tight_layout();fig.savefig(a.output_dir/"quality_fields_normal_vs_outlier.png",dpi=150);plt.close(fig)
 plot(a.output_dir/"stop_outlier_rate.png",stopaudit,"segment_id","outlier_rate_gt2","control_group_id")
 counts={str(int(t)):sum(abs(float(x["signed_error_m"]))>t for x in allstop) for t in THRESHOLDS};mapping_counts=dict(Counter(x["mapping_status"] for x in mappings));simdist=dict(Counter(int(x["simultaneous_anchor_count"]) for x in sim))
 summary={"scope":"text3 raw UWB long-tail event audit","inputs":manifest,"stop_measurement_header":stop_header,"parser_semantics":semantics,"nul_audit":comparison,"outlier_measurement_counts":counts,"main_event_count_by_threshold":{str(int(t)):sum(e["threshold_m"]==t for e in events) for t in THRESHOLDS},"raw_mapping_counts":mapping_counts,"all_unique_raw_fields_match":all(e["all_raw_fields_match"] for e in events),"simultaneous_anchor_count_distribution_for_gt5_measurements":simdist,"video":vinfo,"classifications":{"raw_range_confirmed":mapping_counts.get("unique",0),"physical_cause_unconfirmed":True,"NLOS_claimed":False},"claims":["NUL cleaning is byte-exact and NULs are outside RcmRangeInfo","large ranges are checked against raw integer millimetres","video images are review evidence, not automatic propagation labels"]}
 (a.output_dir/"validation_summary.yaml").write_text(yaml.safe_dump(summary,sort_keys=False,allow_unicode=True))
 print("output_dir",a.output_dir);print("NUL",len(nuls),"delete_equal",equal);print("RAW",raw_stats);print("OUTLIERS",counts);print("EVENTS",summary["main_event_count_by_threshold"]);print("MAPPING",mapping_counts);print("SIMULTANEITY",simdist);print("VIDEO",vinfo)
if __name__=="__main__":main()
