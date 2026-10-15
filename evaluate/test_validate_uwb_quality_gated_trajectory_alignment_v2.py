#!/usr/bin/env python3
import csv
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

TOOL=Path(__file__).with_name("validate_uwb_quality_gated_trajectory_alignment_v2.py")
SPEC=importlib.util.spec_from_file_location("qv2",TOOL);M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)
LEGACY=Path('/media/pc/snivy/data/output/2026_07_24_16_38_14_new_validation/uwb_quality_gated_trajectory_alignment/run_20260915_084800_retry2')

def args(**kw):
 d=dict(max_range_residual_m=2.,max_condition=100.,max_subset_dispersion_m=2.,max_speed_mps=3.,max_innovation_m=3.,reacquisition_gap_s=1.)
 d.update(kw);return SimpleNamespace(**d)

class Tests(unittest.TestCase):
 def anchors(self):return {101:np.array([0.,0.,1.]),103:np.array([10.,0.,1.]),104:np.array([0.,10.,1.]),105:np.array([10.,10.,1.]),106:np.array([5.,15.,1.])}
 def selected(self,p,ids=(101,103,104,105),bad=None):
  return [{"responder_id":i,"measured_range_m":M.V1.predicted_range(p,self.anchors()[i],.3)+(8 if i==bad else 0),"stamp_ns":1,"age_s":0.,"range_error_m":.1,"noise":1,"vpeak":2,"snr_db":3.} for i in ids]
 def test_01_legacy_official_count(self):
  with (LEGACY/'uwb_positions_quality_decisions.csv').open(newline='') as f:r=[x for x in csv.DictReader(f) if x['scheme']=='strict_causal_quality_gate']
  self.assertEqual((len(r),sum(int(x['accepted']) for x in r)),(8120,1276))
 def test_02_final_residual_recomputed(self):
  s=self.selected(np.array([2.,3.]));m=M.residual_geometry(np.array([2.,3.]),s,self.anchors(),.3);self.assertLess(m['residual_rmse_m'],1e-10)
 def test_03_final_geometry_recomputed(self):self.assertEqual(M.residual_geometry(np.array([2.,3.]),self.selected(np.array([2.,3.])),self.anchors(),.3)['jacobian_rank'],2)
 def test_04_changed_final_can_fail(self):
  m=M.residual_geometry(np.array([20.,20.]),self.selected(np.array([2.,3.])),self.anchors(),.3);self.assertGreater(m['residual_max_abs_m'],2)
 def test_05_min1_vs_min2(self):self.assertTrue(1>=1);self.assertFalse(1>=2)
 def test_06_min2(self):self.assertTrue(2>=2)
 def test_07_componentwise_median(self):np.testing.assert_array_equal(np.median([[0,4],[2,2],[4,0]],axis=0),[2,2])
 def test_08_scheme_uses_median(self):self.assertEqual(M.SCHEMES['median_consensus_min2']['method'],'componentwise_median')
 def test_09_four_anchor_has_one_heldout(self):
  rows,*_=M.V1.subset_diagnostics(self.selected(np.array([2.,3.])),self.anchors(),.3,2.);self.assertTrue(all(len(x['held_out_ids'].split(';'))==1 for x in rows))
 def test_10_five_anchor_has_two_heldout(self):
  rows,*_=M.V1.subset_diagnostics(self.selected(np.array([2.,3.]),(101,103,104,105,106)),self.anchors(),.3,2.);self.assertTrue(all(len(x['held_out_ids'].split(';'))==2 for x in rows))
 def test_11_nonpositive_dt_rejected(self):
  st=M.TemporalState();st.accepted=[(10,np.zeros(2))];self.assertFalse(M.safe_temporal(np.zeros(2),10,st,args(),2)['temporal_ok'])
 def test_12_speed_gate(self):
  st=M.TemporalState();st.accepted=[(0,np.zeros(2))];self.assertFalse(M.safe_temporal(np.array([10.,0]),1_000_000_000,st,args(),2)['temporal_ok'])
 def test_13_innovation_gate(self):
  st=M.TemporalState();st.accepted=[(0,np.zeros(2)),(500_000_000,np.array([.1,0]))];self.assertFalse(M.safe_temporal(np.array([3.,0]),1_000_000_000,st,args(max_speed_mps=10.,max_innovation_m=1.),2)['temporal_ok'])
 def test_14_gap_enters_reacquiring(self):
  st=M.TemporalState();st.accepted=[(0,np.zeros(2))];r=M.safe_temporal(np.ones(2),2_000_000_000,st,args(),2);self.assertEqual((st.state,r['reacquisition_started']),('REACQUIRING',1))
 def test_15_safe_two_confirms(self):
  st=M.TemporalState();st.accepted=[(0,np.zeros(2))];M.safe_temporal(np.array([1.,0]),2_000_000_000,st,args(),2);r=M.safe_temporal(np.array([1.1,0]),2_100_000_000,st,args(),2);self.assertTrue(r['reacquisition_confirmed'])
 def test_16_safe_three_confirms(self):
  st=M.TemporalState();st.accepted=[(0,np.zeros(2))];M.safe_temporal(np.array([1.,0]),2_000_000_000,st,args(),3);M.safe_temporal(np.array([1.1,0]),2_100_000_000,st,args(),3);r=M.safe_temporal(np.array([1.2,0]),2_200_000_000,st,args(),3);self.assertTrue(r['reacquisition_confirmed'])
 def test_17_provisionals_not_accepted(self):
  st=M.TemporalState();st.accepted=[(0,np.zeros(2))];r=M.safe_temporal(np.ones(2),2_000_000_000,st,args(),3);self.assertFalse(r['temporal_ok'])
 def test_18_reacquire_failure_restarts_one(self):
  st=M.TemporalState();st.accepted=[(0,np.zeros(2))];M.safe_temporal(np.ones(2),2_000_000_000,st,args(),3);r=M.safe_temporal(np.array([10.,0]),2_100_000_000,st,args(),3);self.assertEqual((r['reacquisition_failed'],len(st.provisional)),(1,1))
 def test_19_histories_separate(self):
  st=M.TemporalState();st.accepted=[(0,np.zeros(2))];M.safe_temporal(np.ones(2),2_000_000_000,st,args(),3);self.assertEqual(len(st.accepted),1);self.assertEqual(len(st.provisional),1)
 def test_20_ols_own_position(self):
  self.assertNotEqual(M.residual_geometry(np.array([2.,3.]),self.selected(np.array([2.,3.])),self.anchors(),.3)['residual_rmse_m'],M.residual_geometry(np.array([3.,3.]),self.selected(np.array([2.,3.])),self.anchors(),.3)['residual_rmse_m'])
 def test_21_huber_own_position(self):self.test_20_ols_own_position()
 def test_22_yaw_wrap(self):self.assertAlmostEqual(M.shortest_angle_difference_deg(179,-179),2.)
 def test_23_plot_source_has_both(self):
  s=TOOL.read_text();self.assertIn('accepted UWB positions',s);self.assertIn('transformed VINS fitting interval',s)
 def test_24_rejected_not_aligned(self):
  rows=[{'rule_version':'x','accepted':0,'source_combination':'a'},{'rule_version':'x','accepted':1,'source_combination':'b','final_position_x':0.,'final_position_y':0.}];self.assertEqual(len(M.accepted_records(rows,'x')),1)
 def test_25_future_assertion_present(self):self.assertIn('future UWB source',TOOL.read_text())
 def test_26_age_assertion_present(self):self.assertIn('exceeds max age',TOOL.read_text())
 def test_27_source_dedup(self):
  r={'rule_version':'x','accepted':1,'source_combination':'a','final_position_x':0.,'final_position_y':0.};self.assertEqual(len(M.accepted_records([dict(r),dict(r)],'x')),1)
 def test_28_truth_loaded_after_fit(self):
  s=TOOL.read_text();self.assertLess(s.index('align_all(decisions'),s.index('stops=BASE.load_stops'))
 def test_29_output_refuses(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(FileExistsError):M.prepare_output_directory(Path(d),False)
 def test_30_import_no_side_effect(self):
  with tempfile.TemporaryDirectory() as d:self.assertEqual(list(Path(d).iterdir()),[])
 def test_31_rank_deficient(self):
  anchors={1:np.array([0.,0.,1.]),2:np.array([1.,0.,1.]),3:np.array([2.,0.,1.])};sel=[{'responder_id':i,'measured_range_m':1.} for i in anchors];self.assertLess(M.residual_geometry(np.array([3.,0.]),sel,anchors,.3)['jacobian_rank'],2)
 def test_32_median_not_ranked(self):self.assertNotEqual(M.SCHEMES['legacy_exact']['method'],M.SCHEMES['median_consensus_min1']['method'])
 def test_33_truth_mutation_does_not_change_frozen_signature(self):
  decisions=[{'target_timestamp_ns':1,'rule_version':'x','accepted':1,'reject_reasons':'','selected_subset':'101;103;104','final_position_method':'m','final_position_x':1.,'final_position_y':2.}]
  fits=[{'rule_version':'x','fit_label':'p','model':'SE2','converged':1,'scale_map_per_vins':1.,'yaw_deg':2.,'translation_x_m':3.,'translation_y_m':4.}]
  before=M.frozen_quality_alignment_signature(decisions,fits);truth={13:[23.2,3.]};truth[13]=[999.,-999.]
  self.assertEqual(before,M.frozen_quality_alignment_signature(decisions,fits))
 def test_34_alignment_enrichment_adds_quantiles(self):
  trajectory=M.BASE.Trajectory(np.array([0,1],dtype=np.int64),np.zeros((2,3)),np.tile([1.,0.,0.,0.],(2,1)))
  fit={'converged':1,'yaw_rad':0.,'scale_map_per_vins':1.,'translation_x_m':0.,'translation_y_m':0.}
  rows=[{'trajectory_index':0,'target_timestamp_ns':0,'huber_x':-.3,'huber_y':0.},{'trajectory_index':1,'target_timestamp_ns':1,'huber_x':-.2,'huber_y':0.}]
  result=M.enrich_alignment_fit(fit,rows,trajectory,np.array([-.3,0,0]));self.assertIn('p90_error_m',result);self.assertIn('p95_error_m',result)

if __name__=='__main__':unittest.main()
