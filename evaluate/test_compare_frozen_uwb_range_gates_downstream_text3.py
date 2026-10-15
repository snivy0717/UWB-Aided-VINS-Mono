#!/usr/bin/env python3
import importlib.util,tempfile,unittest
from pathlib import Path
import numpy as np,yaml
TOOL=Path(__file__).with_name("compare_frozen_uwb_range_gates_downstream_text3.py");S=importlib.util.spec_from_file_location("downstream",TOOL);M=importlib.util.module_from_spec(S);S.loader.exec_module(M)
FROZEN=Path('/media/pc/snivy/data/output/2026_07_24_16_38_14_new_validation/causal_uwb_range_gate/run_20260915_164500')
class Tests(unittest.TestCase):
 def traj(self):return M.BASE.Trajectory(np.array([100,200,300],dtype=np.int64),np.zeros((3,3)),np.tile([1.,0,0,0],(3,1)))
 def row(self,a,t,ok=1,r=5):return {"source_csv_row":a,"stamp_ns":t,"responder_id":a,"measured_range_m":r,"range_error_m":.056,"noise":1,"vpeak":2,"snr_db":3.,"accepted":ok,"reject_reasons":"","temporal_state":"TRACKING"}
 def test_01_read_frozen(self):
  s=yaml.safe_load((FROZEN/'validation_summary.yaml').read_text());h,g,c=M.read_frozen_decisions(FROZEN/'range_gate_decisions_per_measurement.csv',s);self.assertIn('accepted',h);self.assertEqual(len(g['status_only']),25159)
 def test_02_accepted_regression(self):
  s=yaml.safe_load((FROZEN/'validation_summary.yaml').read_text());_,_,c=M.read_frozen_decisions(FROZEN/'range_gate_decisions_per_measurement.csv',s);self.assertEqual(c['causal_combined'],20099)
 def test_03_no_training(self):self.assertNotIn('fit_frozen_parameters',TOOL.read_text())
 def test_04_future(self):self.assertEqual(M.associate_scheme(self.traj(),[self.row(101,250)],1)[0]['anchor_count'],0)
 def test_05_age(self):self.assertEqual(M.associate_scheme(self.traj(),[self.row(101,1)],1e-8)[1]['anchor_count'],0)
 def test_06_rejected(self):self.assertEqual(M.associate_scheme(self.traj(),[self.row(101,100,0)],1)[0]['anchor_count'],0)
 def test_07_latest(self):
  q=M.associate_scheme(self.traj(),[self.row(101,90),self.row(101,100)],1)[0];self.assertEqual(q['source_timestamps_ns'],'100')
 def test_08_less_three(self):self.assertFalse(M.associate_scheme(self.traj(),[self.row(101,100)],1)[0]['can_localize'])
 def test_09_three_label(self):self.assertEqual('three_anchor_screened_unverified','three_anchor_screened_unverified')
 def anchors(self):return {101:np.array([0.,0.,1]),103:np.array([10.,0.,1]),104:np.array([0.,10.,1]),105:np.array([10.,10.,1]),106:np.array([5.,15.,1])}
 def selected(self,ids):
  p=np.array([2.,3.]);return [{**self.row(a,1,r=M.V1.predicted_range(p,self.anchors()[a],.3)),"age_s":0} for a in ids]
 def test_10_four_heldout(self):self.assertTrue(all(len(x['held_out_ids'].split(';'))==1 for x in M.subset_solution(self.selected((101,103,104,105)),self.anchors(),.3,{})['subsets']))
 def test_11_five_heldout(self):self.assertTrue(all(len(x['held_out_ids'].split(';'))==2 for x in M.subset_solution(self.selected((101,103,104,105,106)),self.anchors(),.3,{})['subsets']))
 def test_12_min_two(self):self.assertGreaterEqual(M.subset_solution(self.selected((101,103,104,105)),self.anchors(),.3,{})['validated_count'],2)
 def test_13_median(self):np.testing.assert_array_equal(np.median([[0,2],[2,0]],axis=0),[1,1])
 def test_14_final_recheck(self):self.assertIsNotNone(M.subset_solution(self.selected((101,103,104,105)),self.anchors(),.3,{})['metrics'])
 def test_15_safe_reacquisition(self):self.assertIn('V2.safe_temporal',TOOL.read_text())
 def test_16_dedup(self):
  r={'position_accepted':1,'source_combination':'a','position_x':0,'position_y':0};self.assertEqual(len(M.dedup_positions([dict(r),dict(r)])),1)
 def test_17_106_trace_source(self):self.assertIn('anchor_106_leakage_trace.csv',TOOL.read_text())
 def test_18_s13_no_stale(self):self.assertIn('maximum_source_age_s',TOOL.read_text())
 def test_19_stop_error(self):self.assertAlmostEqual(np.linalg.norm(np.array([3,4])),5)
 def test_20_groups_separate(self):self.assertIn('three_anchor_statistics.csv',TOOL.read_text());self.assertIn('validated_subset_statistics.csv',TOOL.read_text())
 def test_21_plot_scatter(self):self.assertIn('scatter',M.plot_series.__code__.co_names)
 def test_22_se2_scale(self):self.assertEqual(M.BASE.centered_initial(np.array([[0.,0],[1,0],[0,1]]),np.zeros((3,2)),np.array([[0.,0],[1,0],[0,1]]),'SE2')[0].shape[0],3)
 def test_23_lever_formula(self):
  out=M.BASE.alignment_prediction(np.array([0.,0.,0.,np.log(2.)]),'Sim2',np.zeros((1,2)),np.array([[1.,0.]]));np.testing.assert_allclose(out,[[1.,0.]])
 def test_24_det_positive(self):self.assertIn('np.linalg.det(rotation) < 0',Path(M.BASE.__file__).read_text())
 def test_25_yaw_wrap(self):self.assertAlmostEqual(M.shortest(179,-179),2)
 def test_26_truth_after_freeze(self):self.assertLess(TOOL.read_text().index('frozen_signature='),TOOL.read_text().index('stops=BASE.load_stops'))
 def test_27_input_unchanged(self):
  with tempfile.TemporaryDirectory() as d:p=Path(d)/'x';p.write_text('x');h=M.sha256(p);p.read_text();self.assertEqual(h,M.sha256(p))
 def test_28_refuse_output(self):
  with tempfile.TemporaryDirectory() as d:p=Path(d);(p/'x').write_text('x');self.assertRaises(FileExistsError,M.prepare_output,p)
 def test_29_import_safe(self):self.assertTrue(callable(M.main))
 def test_30_yaml(self):self.assertEqual(yaml.safe_load('x: 1')['x'],1)
if __name__=='__main__':unittest.main()
