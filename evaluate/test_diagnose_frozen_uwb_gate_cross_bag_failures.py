#!/usr/bin/env python3
import csv,importlib.util,tempfile,unittest
from pathlib import Path
import numpy as np,yaml
TOOL=Path(__file__).with_name("diagnose_frozen_uwb_gate_cross_bag_failures.py")
S=importlib.util.spec_from_file_location("failure_diag",TOOL);M=importlib.util.module_from_spec(S);S.loader.exec_module(M)
FORMAL=Path('/media/pc/snivy/data/output/2026_07_24_16_22_28_restore_test/evaluate/updated/frozen_text3_uwb_gate_cross_bag_validation/run_20260915_174500_retry1')
FROZEN=Path('/media/pc/snivy/data/output/2026_07_24_16_38_14_new_validation/causal_uwb_range_gate/run_20260915_164500')
class Tests(unittest.TestCase):
 def test_01_import_safe(self):self.assertTrue(callable(M.main))
 def test_02_output_refusal(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'x').write_text('x');self.assertRaises(FileExistsError,M.prepare,p)
 def test_03_manifest_paths(self):self.assertIn('stops',M.paths_from_manifest(FORMAL)[0])
 def test_04_frozen_sha(self):self.assertEqual(M.sha256(FROZEN/'frozen_gate_signature.yaml'),'57912b9ac7b03d67ea702794bab859df0cc12cf461e05bb87022f2a0e10f74e0')
 def test_05_reproduction_rows(self):
  _,r=M.read_csv(FORMAL/'frozen_decision_reproduction.csv');self.assertTrue(all(x['decision_mismatch_count']=='0' for x in r))
 def test_06_max_constant(self):self.assertAlmostEqual(M.MAX_ERROR,11.712491485032386)
 def test_07_prediction_formula(self):self.assertAlmostEqual(M.pred([0,0],np.array([3.,4.,0.]),0),5)
 def test_08_no_truth_in_gate_signature(self):
  names=M.GATE.gate_measurement.__code__.co_varnames[:M.GATE.gate_measurement.__code__.co_argcount];self.assertNotIn('expected_range',names)
 def test_09_future_excluded_downstream(self):
  t=M.DOWN.BASE.Trajectory(np.array([100],dtype=np.int64),np.zeros((1,3)),np.array([[1.,0,0,0]]));r={'source_csv_row':1,'stamp_ns':101,'responder_id':101,'measured_range_m':1.,'accepted':1};self.assertEqual(M.DOWN.associate_scheme(t,[r],.24)[0]['anchor_count'],0)
 def test_10_rejected_excluded_downstream(self):
  t=M.DOWN.BASE.Trajectory(np.array([100],dtype=np.int64),np.zeros((1,3)),np.array([[1.,0,0,0]]));r={'source_csv_row':1,'stamp_ns':100,'responder_id':101,'measured_range_m':1.,'accepted':0};self.assertEqual(M.DOWN.associate_scheme(t,[r],.24)[0]['anchor_count'],0)
 def test_11_runs_keyed_separately(self):self.assertIn('run',M.selected_sources.__code__.co_consts)
 def test_12_tie_scheme_names(self):self.assertIn('causal_combined_recovery3',M.COMPARE_SCHEMES)
 def test_13_normal_definition(self):self.assertEqual(M.GATE.classify_error(2.0),'normal')
 def test_14_severe_definition(self):self.assertEqual(M.GATE.classify_error(5.1),'severe')
 def test_15_event_gap_fixed(self):self.assertIn('>.5',TOOL.read_text())
 def test_16_simultaneous_window_fixed(self):self.assertIn('250000000',TOOL.read_text())
 def test_17_all_max_extraction_asserted(self):self.assertIn('len(maxrows)!=12',TOOL.read_text())
 def test_18_source_trace_required(self):self.assertIn('source_reuse_count_for_scheme_run',TOOL.read_text())
 def test_19_yaml_parse(self):self.assertIn('tag_height_m',yaml.safe_load((FORMAL/'validation_summary.yaml').read_text()))
 def test_20_main_guard(self):self.assertIn('if __name__=="__main__"',TOOL.read_text())
 def test_21_no_fit_frozen_parameters(self):self.assertNotIn('fit_frozen_parameters(',TOOL.read_text())
 def test_22_csv_writer_header(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.csv';M.write_csv(p,[])
   with p.open() as f:self.assertEqual(next(csv.reader(f)),['status','reason'])
 def test_23_truth_change_does_not_enter_gate(self):self.assertNotIn('segment_id',M.GATE.gate_measurement.__code__.co_varnames[:M.GATE.gate_measurement.__code__.co_argcount])
 def test_24_multistart_uses_only_geometry_and_ranges(self):
  anchors={101:np.array([0.,0.,1.]),102:np.array([10.,0.,1.]),103:np.array([0.,10.,1.]),104:np.array([10.,10.,1.])};truth=np.array([3.,4.]);height=.3
  selected=[{'responder_id':i,'measured_range_m':M.pred(truth,a,height)} for i,a in anchors.items()]
  solved=M.deterministic_multistart_position(selected,anchors,height)
  self.assertTrue(solved['converged']);self.assertLess(np.linalg.norm(solved['point']-truth),1e-6)
  self.assertGreaterEqual(solved['seed_count'],len(anchors)+1)
if __name__=='__main__':unittest.main()
