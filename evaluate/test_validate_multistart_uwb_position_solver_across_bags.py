#!/usr/bin/env python3
import csv,importlib.util,tempfile,unittest
from pathlib import Path
import numpy as np,yaml
TOOL=Path(__file__).with_name("validate_multistart_uwb_position_solver_across_bags.py")
S=importlib.util.spec_from_file_location("multistart_validation",TOOL);M=importlib.util.module_from_spec(S);S.loader.exec_module(M)
DIAG=Path('/media/pc/snivy/data/output/2026_07_24_16_22_28_restore_test/evaluate/updated/frozen_uwb_gate_failure_diagnosis/run_20260916_090000_retry3')
ANCHORS=Path('/home/pc/文档/mycode/vins_ws/src/VINS-Mono/evaluate/uwb_map_anchors_2026_07_24.yaml')
class Tests(unittest.TestCase):
 def test_import_safe(self):self.assertTrue(callable(M.main))
 def test_refuse_nonempty(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'x').write_text('x');self.assertRaises(FileExistsError,M.prepare,p)
 def test_initials_deterministic_and_unique(self):
  a={1:np.array([0.,0.,1]),2:np.array([2.,0.,1]),3:np.array([0.,2.,1])};s=[{'responder_id':x} for x in a]
  x=M.unique_initials(s,a);y=M.unique_initials(s,a);self.assertEqual([tuple(z) for z in x],[tuple(z) for z in y]);self.assertEqual(len(x),len(set(tuple(z) for z in x)))
 def test_multistart_objective_not_higher(self):
  a={1:np.array([0.,0.,1]),2:np.array([10.,0.,1]),3:np.array([0.,10.,1]),4:np.array([10.,10.,1])};truth=np.array([3.,4.]);s=[{'responder_id':k,'measured_range_m':M.predicted_range(truth,v,.3)} for k,v in a.items()]
  old=M.BASE.solve_uwb_position(s,a,.3,'huber');new=M.multistart(s,a,.3);self.assertLessEqual(new['objective'],M.huber_objective(old['point'],s,a,.3)+1e-9)
 def test_11712_regression(self):
  with (DIAG/'maximum_subset_error_ranges.csv').open() as f:q=list(csv.DictReader(f))[:4]
  anchors=M.load_anchors(ANCHORS);selected=[{'responder_id':int(x['responder_id']),'stamp_ns':int(x['source_timestamp_ns']),'measured_range_m':float(x['measured_range_m'])} for x in q]
  fit=M.multistart_subset(selected,anchors,.3);repeat=M.multistart_subset(selected,anchors,.3);truth=np.array([45.373,6.346]);self.assertTrue(fit['spatial_ok']);self.assertAlmostEqual(float(np.linalg.norm(fit['point']-truth)),.4312360663761251,places=6);np.testing.assert_array_equal(fit['point'],repeat['point']);self.assertEqual(fit['objective'],repeat['objective'])
 def test_sources_unchanged(self):
  lookup={('s','7'):{'source_csv_row':7,'responder_id':101,'stamp_ns':10,'measured_range_m':2.}}
  row={'scheme':'s','source_rows':'7'};self.assertEqual(M.selected_for(row,lookup,False)[0]['source_csv_row'],7)
 def test_summary_yaml_parse(self):self.assertIsInstance(yaml.safe_load((DIAG/'diagnosis_summary.yaml').read_text()),dict)
 def test_csv_writer_header(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.csv';M.write_csv(p,[])
   with p.open() as f:self.assertEqual(next(csv.reader(f)),['status','reason'])
 def test_main_guard(self):self.assertIn('if __name__=="__main__"',TOOL.read_text())
if __name__=='__main__':unittest.main()
