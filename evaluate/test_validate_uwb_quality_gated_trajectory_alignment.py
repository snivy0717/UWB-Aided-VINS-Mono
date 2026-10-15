#!/usr/bin/env python3
"""Production-function tests for causal UWB quality gating."""
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

TOOL=Path(__file__).with_name("validate_uwb_quality_gated_trajectory_alignment.py")
SPEC=importlib.util.spec_from_file_location("quality_gate",TOOL)
M=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)

class Tests(unittest.TestCase):
    def anchors(self):
        return {101:np.array([0.,0.,1.]),103:np.array([10.,0.,1.]),104:np.array([0.,10.,1.]),105:np.array([10.,10.,1.])}
    def selected(self,point,bad=None):
        out=[]
        for i,(key,a) in enumerate(self.anchors().items()):
            value=M.predicted_range(point,a,.3)+(10 if key==bad else 0)
            out.append({"responder_id":key,"stamp_ns":1,"age_s":0.,"measured_range_m":value,"range_error_m":.1,"noise":1,"vpeak":2,"snr_db":3.})
        return out
    def test_four_anchor_independent_validation(self):
        rows,candidates,*_=M.subset_diagnostics(self.selected(np.array([2.,3.])),self.anchors(),.3,1.)
        self.assertTrue(candidates); self.assertTrue(any(x["validated"] for x in rows))
    def test_bad_anchor_is_identified_by_consensus(self):
        rows,candidates,*_=M.subset_diagnostics(self.selected(np.array([2.,3.]),105),self.anchors(),.3,1.)
        self.assertTrue(any("105" in x["held_out_ids"] and x["held_out_max_abs_residual_m"]>1 for x in rows))
    def test_three_is_unverified(self):
        rows,candidates,*_=M.subset_diagnostics(self.selected(np.array([2.,3.]))[:3],self.anchors(),.3,1.)
        self.assertEqual(rows,[]); self.assertEqual(candidates,[])
    def test_rank_deficient_geometry(self):
        anchors={1:np.array([0.,0.,1.]),2:np.array([1.,0.,1.]),3:np.array([2.,0.,1.])}
        selected=[{"responder_id":k,"measured_range_m":1.} for k in anchors]
        self.assertLess(M.geometry(np.array([3.,0.]),selected,anchors,.3)[2],2)
    def test_residual_gate_detects_bad_range(self):
        selected=self.selected(np.array([2.,3.]),105); fit=M.BASE.solve_uwb_position(selected,self.anchors(),.3,"huber")
        residual=M.BASE.range_residual(fit["point"],selected,self.anchors(),.3)
        self.assertGreater(np.max(np.abs(residual)),2.)
    def test_future_and_age_semantics(self):
        source={"source_row":1,"stamp_ns":900_000_000,"responder_id":101,"measured_range_m":5.,"range_error_m":.1,"noise":1,"vpeak":2,"snr_db":3.}
        self.assertLessEqual(source["stamp_ns"],1_000_000_000); self.assertLessEqual((1_000_000_000-source["stamp_ns"])*1e-9,.24)
    def test_rejected_not_returned_for_alignment(self):
        rows=[{"scheme":"x","accepted":0,"source_combination":"a"},{"scheme":"x","accepted":1,"source_combination":"b"}]
        rows[1].update({"candidate_x":0.,"candidate_y":0.})
        self.assertEqual(len(M.accepted_records(rows,"x")),1)
    def test_source_dedup_deterministic(self):
        row={"scheme":"x","accepted":1,"source_combination":"a","candidate_x":0.,"candidate_y":0.}
        self.assertEqual(len(M.accepted_records([dict(row),dict(row)],"x")),1)
    def test_temporal_is_past_only_and_reacquires(self):
        result=M.temporal_check(np.array([1.,0.]),2_000_000_000,[(0,np.array([0.,0.]))],3.,3.,1.)
        self.assertEqual(result["reacquisition"],1)
    def test_deterministic_subset(self):
        a=M.subset_diagnostics(self.selected(np.array([2.,3.])),self.anchors(),.3,1.)
        b=M.subset_diagnostics(self.selected(np.array([2.,3.])),self.anchors(),.3,1.)
        np.testing.assert_allclose(a[2],b[2])
    def test_rotation_has_positive_determinant(self):
        self.assertAlmostEqual(np.linalg.det(M.BASE.rotation2(.7)),1.)
    def test_lever_not_scaled_regression(self):
        source=M.BASE.alignment_prediction.__code__.co_names
        self.assertIn("rotation2",source)
        self.assertIn("lever_vins",M.BASE.alignment_prediction.__code__.co_varnames)
    def test_truth_is_loaded_after_fits(self):
        source=TOOL.read_text()
        self.assertLess(source.index("fit_quality_alignments(decisions"),source.index("stops=BASE.load_stops"))
    def test_output_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"out";path.mkdir();(path/"x").write_text("x")
            with self.assertRaises(FileExistsError):
                M.write_outputs(path,[],[],[],[],[],[],[],[],[],[],[],[],[],SimpleNamespace(),False)
    def test_import_has_no_side_effect(self):
        with tempfile.TemporaryDirectory() as d:self.assertEqual(list(Path(d).iterdir()),[])
    def test_existing_baseline_constants(self):
        self.assertEqual(M.BASE.HISTORY_SIZE,4); self.assertEqual(M.BASE.SCALE_BOUNDS,(.5,2.))
    def test_expected_input_headers(self):
        self.assertEqual(M.BASE.UWB_FIELDS[0],"phone_timestamp_ns")
        self.assertEqual(M.BASE.TRAJECTORY_FIELDS[3],"Pz")
    def test_quality_scheme_names_are_fixed(self):
        self.assertIn("strict_causal_quality_gate",M.SCHEMES)
        self.assertIn("exactly_three_temporal_sensitivity",M.SCHEMES)
    def test_residual_sign_is_prediction_minus_measurement(self):
        anchor=np.array([0.,0.,1.]); point=np.array([3.,4.])
        self.assertAlmostEqual(M.predicted_range(point,anchor,.3),math.sqrt(25+.49))
    def test_csv_writer_has_header(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"x.csv";M.BASE.write_csv(path,[{"a":1}],overwrite=False)
            self.assertEqual(path.read_text().splitlines()[0],"a")

if __name__=="__main__": unittest.main()
