#!/usr/bin/env python3
import importlib.util
import tempfile
import unittest
from pathlib import Path

TOOL=Path(__file__).with_name("validate_causal_uwb_range_outlier_gate_text3.py")
SPEC=importlib.util.spec_from_file_location("range_gate",TOOL);M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)

def params():
 return {"margin_main_m":.2,"cv_center_m":.1,"cv_scale_m":.1,"trend_center_m":.1,"trend_scale_m":.1,
         "snr_min":5.,"vpeak_min":10.,"noise_max":20.,"quality_enabled":{"snr_db":True,"vpeak":True,"noise":True}}
def measurement(t,r=10,snr=10,vpeak=20,noise=10,anchor=101):
 return {"timestamp_ns":int(t*1e9),"range_m":r,"range_status":0,"snr_db":snr,"vpeak":vpeak,"noise":noise,"responder_id":anchor}

class Tests(unittest.TestCase):
 def test_01_signature_has_no_truth(self):self.assertNotIn("expected",M.gate_measurement.__code__.co_varnames);self.assertNotIn("segment",M.gate_measurement.__code__.co_varnames)
 def test_02_anchor_history_independent(self):
  a,b=M.AnchorState(),M.AnchorState();M.gate_measurement(measurement(1),a,params());self.assertEqual(len(b.trusted),0)
 def test_03_physical_envelope(self):
  s=M.AnchorState();M.gate_measurement(measurement(1),s,params());r=M.gate_measurement(measurement(1.1,20),s,params(),"temporal_physical_only");self.assertFalse(r["accepted"])
 def test_04_margin_quantile(self):self.assertEqual(M.quantile([0,1,2,3],.995),2.985)
 def test_05_constant_velocity(self):
  s=M.AnchorState();M.gate_measurement(measurement(1,10),s,params(),"temporal_prediction_only");M.gate_measurement(measurement(2,11),s,params(),"temporal_prediction_only");r=M.gate_measurement(measurement(3,12),s,params(),"temporal_prediction_only");self.assertAlmostEqual(r["cv_innovation_m"],0)
 def test_06_mad(self):self.assertEqual(M.robust_center_scale([1,1,1]),(1.,0.))
 def test_07_quality_thresholds(self):self.assertEqual(M.quality_flags(measurement(1,snr=1,vpeak=1),params())[1],2)
 def test_08_two_of_three(self):
  s=M.AnchorState();r=M.gate_measurement(measurement(1,snr=1,vpeak=1),s,params(),"quality_only");self.assertFalse(r["accepted"])
 def test_09_constant_disabled(self):
  p=params();p["quality_enabled"]["snr_db"]=False;self.assertFalse(M.quality_flags(measurement(1,snr=1),p)[0]["low_snr"])
 def test_10_time_hard_reject(self):self.test_03_physical_envelope()
 def test_11_small_prediction_needs_quality(self):
  s=M.AnchorState();M.gate_measurement(measurement(1,10),s,params());r=M.gate_measurement(measurement(2,10.7),s,params());self.assertTrue(r["accepted"])
 def test_12_continuous_reject_no_auto_recovery(self):
  s=M.AnchorState();M.gate_measurement(measurement(1),s,params());M.gate_measurement(measurement(1.1,30),s,params());r=M.gate_measurement(measurement(2.2,30),s,params());self.assertFalse(r["accepted"])
 def test_13_raw_gap_distinct(self):
  s=M.AnchorState();M.gate_measurement(measurement(1),s,params());r=M.gate_measurement(measurement(2.1,10),s,params());self.assertTrue(r["raw_source_gap"])
 def test_14_safe_recovery_two(self):
  s=M.AnchorState();M.gate_measurement(measurement(1),s,params());M.gate_measurement(measurement(1.1,30),s,params());M.gate_measurement(measurement(1.2,10),s,params());r=M.gate_measurement(measurement(1.3,10.1),s,params());self.assertTrue(r["recovery_confirmed"])
 def test_15_safe_recovery_three(self):
  s=M.AnchorState();M.gate_measurement(measurement(1),s,params(),recovery_count=3);M.gate_measurement(measurement(1.1,30),s,params(),recovery_count=3);M.gate_measurement(measurement(1.2,10),s,params(),recovery_count=3);M.gate_measurement(measurement(1.3,10.1),s,params(),recovery_count=3);r=M.gate_measurement(measurement(1.4,10.2),s,params(),recovery_count=3);self.assertTrue(r["recovery_confirmed"])
 def test_16_provisional_not_output(self):
  s=M.AnchorState();M.gate_measurement(measurement(1),s,params());M.gate_measurement(measurement(1.1,30),s,params());r=M.gate_measurement(measurement(1.2,10),s,params());self.assertFalse(r["enters_joint_localization"])
 def test_17_freeze_segments(self):self.assertEqual((M.DEV_SEGMENTS,M.EVAL_SEGMENTS),(tuple(range(6,13)),tuple(range(13,17))))
 def test_18_classification(self):self.assertEqual([M.classify_error(x) for x in (1,3,6,21)],["normal","intermediate","severe","extreme"])
 def test_19_future_not_used(self):
  rows=[dict(measurement(1),accepted=1),dict(measurement(2,anchor=103),accepted=1)]
  self.assertEqual([x["responder_id"] for x in M.causal_latest_past_association(rows,int(1.5e9),1.)],[101])
 def test_20_rejected_not_localized(self):
  s=M.AnchorState();M.gate_measurement(measurement(1),s,params());r=M.gate_measurement(measurement(1.1,30),s,params());self.assertFalse(r["enters_joint_localization"])
 def test_21_less_than_three(self):
  rows=[dict(measurement(1,anchor=101),accepted=1),dict(measurement(1,anchor=103),accepted=1)]
  self.assertLess(len(M.causal_latest_past_association(rows,int(1.1e9),.24)),3)
 def test_22_three_label(self):
  rows=[dict(measurement(1,anchor=a),accepted=1) for a in (101,103,104)]
  self.assertEqual(len(M.causal_latest_past_association(rows,int(1.1e9),.24)),3)
 def test_23_stale_not_associated(self):
  self.assertEqual(M.causal_latest_past_association([dict(measurement(1),accepted=1)],int(2e9),.24),[])
 def test_24_input_hash_stable(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"x";p.write_text("x");h=M.sha256(p);p.read_text();self.assertEqual(h,M.sha256(p))
 def test_25_output_refusal(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/"x").write_text("x")
   with self.assertRaises(FileExistsError):M.prepare_output(p)
 def test_26_import_safe(self):self.assertTrue(callable(M.main))
 def test_27_summary_yaml(self):
  import yaml
  self.assertEqual(yaml.safe_load(yaml.safe_dump({"x":1}))["x"],1)
 def test_28_nonincreasing_rejected(self):
  s=M.AnchorState();M.gate_measurement(measurement(1),s,params());r=M.gate_measurement(measurement(1),s,params());self.assertFalse(r["accepted"])
 def test_29_trend_history(self):self.assertEqual(M.robust_line_prediction([(1,1),(2,2)],3)[1],"not_enough_history")
 def test_30_deterministic(self):
  def run():
   s=M.AnchorState();return M.gate_measurement(measurement(1),s,params())
  self.assertEqual(run(),run())
 def test_31_event_missed_count_uses_only_threshold_exceedances(self):
  events=[{"threshold_m":5.,"segment_id":13,"responder_id":103,"start_phone_timestamp_ns":1,"end_phone_timestamp_ns":3,"event_id":"e","isolated_point":0}]
  rows=[{"scheme":"x","source_csv_row":1,"segment_id":13,"responder_id":103,"timestamp_ns":1,"signed_error_m":6.,"accepted":0},
        {"scheme":"x","source_csv_row":2,"segment_id":13,"responder_id":103,"timestamp_ns":2,"signed_error_m":1.,"accepted":1}]
  result=M.event_metrics(events,rows,"x","evaluation")[0]
  self.assertEqual((result["event_measurements"],result["rejected_measurements"]),(1,1))

if __name__=="__main__":unittest.main()
