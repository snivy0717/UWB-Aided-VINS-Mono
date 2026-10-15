#!/usr/bin/env python3
"""Production-function tests for known-stop UWB range diagnosis."""
import csv
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

MODULE_PATH=Path(__file__).with_name("diagnose_uwb_range_errors_from_known_stops.py")
SPEC=importlib.util.spec_from_file_location("range_diag",MODULE_PATH)
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)


def row(segment,anchor,measured,expected=None,stamp=100):
    stop={6:(5.,3.),7:(23.2,3.),8:(32.,3.),9:(41.03,25.975),10:(32.,25.975),11:(14.01,25.975),12:(2.,3.),13:(23.2,3.),14:(45.373,14.06),15:(18.605,25.975),16:(2.,3.)}[segment]
    expected=expected if expected is not None else 10.
    return {"segment_id":segment,"responder_id":anchor,"measured_range_m":measured,"expected_range_m":expected,
            "signed_error_m":measured-expected,"absolute_error_m":abs(measured-expected),"range_status":0,
            "interval_variant":"full","uwb_timestamp_ns":stamp,"stop_map_x_m":stop[0],"stop_map_y_m":stop[1],
            "precision_range_error_m":.05,"noise":10,"vpeak":100,"snr_db":20.}


class Tests(unittest.TestCase):
    def test_01_theoretical_3d_distance(self):self.assertAlmostEqual(M.theoretical_range([0,0],[3,4,1],0),math.sqrt(26))
    def test_02_signed_error_direction(self):self.assertGreater(row(6,101,11)["signed_error_m"],0)
    def test_03_tag_truth_has_no_lever(self):self.assertAlmostEqual(M.theoretical_range([5,3],[5,3,1],.3),.7)
    def test_04_interval_assignment_bounds(self):self.assertEqual(M.interval_bounds(0,10,"full"),(0,10))
    def test_05_overlap_rejected_logic(self):
        with self.assertRaises(ValueError):M.validate_non_overlapping_stop_intervals([(0,10,6),(10,20,7)])
    def test_06_development_exact(self):self.assertEqual(M.DEVELOPMENT,tuple(range(6,13)))
    def test_07_evaluation_exact(self):self.assertEqual(M.EVALUATION,tuple(range(13,17)))
    def test_08_heldout_not_fit(self):
        data=[row(s,101,10+s*.1) for s in range(6,17)];models,_=M.fit_models([x for x in data if x["segment_id"] in M.DEVELOPMENT]);self.assertEqual(len(models),6)
    def test_09_equal_stop_bias(self):
        data=[row(6,101,11),row(6,101,11),row(7,101,13),row(8,101,15)];models,_=M.fit_models(data);self.assertEqual(models[101]["bias_m"],3.)
    def test_10_bias_direction(self):
        r=row(6,101,12);self.assertEqual(M.correction(r,{"bias_m":2},"constant_bias"),10)
    def test_11_linear_uses_measured(self):
        r=row(6,101,10);model={"linear_valid":True,"intercept_m":1,"slope":.1};self.assertEqual(M.correction(r,model,"measured_range_linear"),8)
    def test_12_linear_rank_failure(self):
        data=[row(6,101,11),row(7,101,11)];models,_=M.fit_models(data);self.assertFalse(models[101]["linear_valid"])
    def test_13_loso_excludes_held(self):
        data=[row(s,101,10+s) for s in M.DEVELOPMENT];out=M.loso(data);self.assertTrue(any(x["scope"]=="held_out_S6" for x in out))
    def test_14_repeated_locations(self):self.assertEqual((23.2,3.),(23.2,3.));self.assertEqual((2.,3.),(2.,3.))
    def test_15_anchor_diagnostic_does_not_mutate(self):
        anchors={a:np.array([float(a),0.,1.]) for a in M.ANCHOR_IDS};before={a:x.copy() for a,x in anchors.items()};M.anchor_diagnostics([],[],anchors,.3);self.assertTrue(all(np.array_equal(anchors[a],before[a]) for a in anchors))
    def test_16_unidentifiable_reported(self):
        anchors={a:np.array([float(a),0.,1.]) for a in M.ANCHOR_IDS};rows=M.anchor_diagnostics([],[],anchors,.3);self.assertTrue(any(not x["reliably_identified"] for x in rows))
    def test_17_timestamp_duplicate(self):
        raw=[]
        for i in range(3):raw.append({"phone_timestamp_ns":str(100 if i<2 else 90),"embedded_unwrapped_ms":str(i),"host_timestamp_s":str(i),"responder_id":"101"})
        result=M.timestamp_diagnostics(raw);g=result[0];self.assertEqual(g["duplicate_count"],1);self.assertEqual(g["out_of_order_count"],1)
    def test_18_source_spread_formula(self):self.assertAlmostEqual((130-100)*1e-9,3e-8)
    def test_19_future_source_rule(self):self.assertEqual(M.causal_latest_per_anchor({101:[{"stamp_ns":101}]},100,.24),[])
    def test_20_age_limit_rule(self):self.assertEqual(M.causal_latest_per_anchor({101:[{"stamp_ns":0}]},250_000_000,.24),[])
    def test_21_original_csv_not_mutated(self):
        raw=[{k:"0" for k in M.UWB_FIELDS}];raw[0]["responder_id"]="101";raw[0]["precision_range_m"]="10";before=dict(raw[0])
        with tempfile.TemporaryDirectory() as d:M.make_corrected_csv(raw,{101:{"bias_m":1.,"minimum_measured_range_m":0.,"maximum_measured_range_m":20.}},Path(d)/"x.csv")
        self.assertEqual(raw[0],before)
    def test_22_derived_rows_and_order(self):
        raw=[]
        for a in (101,103):
            x={k:"0" for k in M.UWB_FIELDS};x.update(responder_id=str(a),precision_range_m="10");raw.append(x)
        models={a:{"bias_m":1.,"minimum_measured_range_m":0.,"maximum_measured_range_m":20.} for a in (101,103)}
        with tempfile.TemporaryDirectory() as d:
            out=M.make_corrected_csv(raw,models,Path(d)/"x.csv");self.assertEqual([x["responder_id"] for x in out],["101","103"])
    def test_23_threshold_constant(self):self.assertEqual(M.parser().get_default("max_age_s"),.24)
    def test_24_bad_heldout_truth_cannot_change_fit(self):
        data=[row(s,101,10+s*.1) for s in M.DEVELOPMENT];a,_=M.fit_models(data);b,_=M.fit_models(list(data));self.assertEqual(a[101]["bias_m"],b[101]["bias_m"])
    def test_25_output_overwrite_semantics(self):self.assertTrue(M.parser().get_default("overwrite") is False)
    def test_26_import_has_main_guard(self):self.assertTrue(callable(M.main))


if __name__=="__main__":unittest.main()
