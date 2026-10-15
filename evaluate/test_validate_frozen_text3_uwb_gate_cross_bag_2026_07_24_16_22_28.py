#!/usr/bin/env python3
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

TOOL = Path(__file__).with_name("validate_frozen_text3_uwb_gate_cross_bag_2026_07_24_16_22_28.py")
SPEC = importlib.util.spec_from_file_location("cross_bag_validation", TOOL)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)
FROZEN = Path("/media/pc/snivy/data/output/2026_07_24_16_38_14_new_validation/causal_uwb_range_gate/run_20260915_164500")


class Tests(unittest.TestCase):
    def row(self, anchor, stamp, accepted=1, distance=5.0):
        return {"source_csv_row": stamp+anchor, "stamp_ns": stamp,
                "responder_id": anchor, "measured_range_m": distance,
                "range_error_m": .056, "noise": 1000, "vpeak": 5000,
                "snr_db": 20., "accepted": accepted, "reject_reasons": "",
                "temporal_state": "TRACKING"}

    def trajectory(self):
        return M.BASE.Trajectory(np.asarray([100, 200, 300], dtype=np.int64),
                                 np.zeros((3, 3)), np.tile([1., 0., 0., 0.], (3, 1)))

    def test_01_frozen_parameter_load_does_not_fit(self):
        _, params, constants = M.load_frozen_parameters(FROZEN/"frozen_gate_signature.yaml")
        self.assertEqual(len(params), 6); self.assertEqual(constants["vmax_mps"], 3.)

    def test_02_text3_reproduction(self):
        summary = yaml.safe_load((FROZEN/"validation_summary.yaml").read_text())
        _, params, _ = M.load_frozen_parameters(FROZEN/"frozen_gate_signature.yaml")
        result = M.reproduce_text3(FROZEN, params, tuple(summary["schemes"]))
        self.assertTrue(all(x["reproduced_exactly"] for x in result))

    def test_03_future_source_excluded(self):
        out = M.DOWN.associate_scheme(self.trajectory(), [self.row(101, 150)], 1.)
        self.assertEqual(out[0]["anchor_count"], 0)

    def test_04_rejected_source_excluded(self):
        out = M.DOWN.associate_scheme(self.trajectory(), [self.row(101, 100, 0)], 1.)
        self.assertEqual(out[0]["anchor_count"], 0)

    def test_05_age_limit(self):
        out = M.DOWN.associate_scheme(self.trajectory(), [self.row(101, 100)], 5e-8)
        self.assertEqual(out[-1]["anchor_count"], 0)

    def test_06_latest_past_per_anchor(self):
        out = M.DOWN.associate_scheme(self.trajectory(), [self.row(101, 90), self.row(101, 100)], 1.)
        self.assertEqual(out[0]["source_timestamps_ns"], "100")

    def test_07_run_state_isolation(self):
        _, params, _ = M.load_frozen_parameters(FROZEN/"frozen_gate_signature.yaml")
        measurement = {"source_csv_row":1,"timestamp_ns":1,"range_m":5.,"responder_id":101,
                       "range_status":0,"snr_db":30.,"vpeak":6000.,"noise":500.,
                       "precision_range_error_m":.056,"embedded_timestamp_ms":1,"host_timestamp_s":1.}
        a,_=M.run_gate([measurement],params,("status_only",),"run1")
        b,_=M.run_gate([measurement],params,("status_only",),"run2")
        self.assertEqual(a[0]["previous_state"], b[0]["previous_state"])

    def test_08_truth_not_in_gate_signature(self):
        parameters = set(M.GATE.gate_measurement.__code__.co_varnames[:M.GATE.gate_measurement.__code__.co_argcount])
        self.assertFalse(parameters & {"expected_range", "signed_error", "segment_id", "map_xy"})

    def test_08b_changing_truth_cannot_change_frozen_decision(self):
        gate_row={"run":"run1","source_csv_row":1,"timestamp_ns":10,
                  "responder_id":101,"scheme":"status_only","accepted":1,
                  "previous_state":"UNINITIALIZED","temporal_state":"TRACKING",
                  "reject_reasons":"","provisional_count":0,
                  "recovery_confirmed":0,"recovery_failed":0,
                  "range_m":5.0}
        before=M.decision_signature([gate_row])
        _=M.label_gate_truth([gate_row],{101:np.array([0.,0.,1.])},
            {3:np.array([999.,-999.])},{3:"G"},lambda stamp:3,.3)
        self.assertEqual(before,M.decision_signature([gate_row]))

    def test_09_three_anchor_label(self):
        self.assertIn("three_anchor_screened_unverified", Path(M.DOWN.__file__).read_text())

    def test_10_four_anchor_subset(self):
        anchors={101:np.array([0.,0.,1.]),103:np.array([10.,0.,1.]),104:np.array([0.,10.,1.]),105:np.array([10.,10.,1.])}
        point=np.array([2.,3.]);selected=[]
        for anchor in anchors:
            r=self.row(anchor,1,distance=M.DOWN.V1.predicted_range(point,anchors[anchor],.3));r["age_s"]=0;selected.append(r)
        fit=M.DOWN.subset_solution(selected,anchors,.3,{})
        self.assertGreaterEqual(fit["validated_count"],2)

    def test_11_run_names_are_distinct(self):
        self.assertEqual(len(set(M.RUN_NAMES)), 2)

    def test_12_output_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);(path/"existing").write_text("x")
            with self.assertRaises(FileExistsError): M.prepare_output(path)

    def test_13_import_has_main_guard(self):
        self.assertTrue(callable(M.main)); self.assertIn('if __name__ == "__main__"', TOOL.read_text())

    def test_14_yaml_parse(self):
        self.assertIn("parameters", yaml.safe_load((FROZEN/"frozen_gate_signature.yaml").read_text()))

    def test_15_continuity_is_explicit(self):
        self.assertIn("continuous_dt_le_1s", TOOL.read_text())

    def test_16_truth_loaded_after_freeze(self):
        source=TOOL.read_text();self.assertLess(source.index("frozen_runtime_signature ="),source.index("load_truth(\n        args.stops"))


if __name__ == "__main__":
    unittest.main()
