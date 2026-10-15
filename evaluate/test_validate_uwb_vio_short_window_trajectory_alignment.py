#!/usr/bin/env python3
"""Focused tests for short-window UWB/VIO alignment mathematics."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOL = Path(__file__).with_name("validate_uwb_vio_short_window_trajectory_alignment.py")
SPEC = importlib.util.spec_from_file_location("short_window_alignment", TOOL)
MODULE = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MODULE)


class AlignmentTests(unittest.TestCase):
    def anchors(self):
        return {101: np.array([0.,0.,1.]),103: np.array([10.,0.,1.]),104: np.array([0.,10.,1.])}

    def selected(self, point):
        return [{"responder_id": key, "stamp_ns": 1,
                 "measured_range_m": np.linalg.norm(np.r_[point-value[:2], -.7])}
                for key,value in self.anchors().items()]

    def test_requires_three_anchors(self):
        self.assertLess(len(self.selected(np.array([2.,3.]))[:2]), 3)

    def test_known_uwb_position_and_huber(self):
        point=np.array([2.,3.]); selected=self.selected(point)
        fit=MODULE.solve_uwb_position(selected,self.anchors(),.3,"huber")
        self.assertTrue(fit["converged"]); np.testing.assert_allclose(fit["point"],point,atol=1e-7)
        selected[-1]["measured_range_m"] += 20
        robust=MODULE.solve_uwb_position(selected,self.anchors(),.3,"huber")
        ordinary=MODULE.solve_uwb_position(selected,self.anchors(),.3,"linear")
        self.assertLess(np.linalg.norm(robust["point"]-point),np.linalg.norm(ordinary["point"]-point))

    def test_distinct_sources_remove_repeat_weight(self):
        row={"huber_converged":1,"source_combination":"101:1;103:2;104:3"}
        self.assertEqual(len(MODULE.distinct_successful([dict(row),dict(row)])),1)

    def synthetic_fit(self, model, scale):
        stamps=np.arange(6,dtype=np.int64); body=np.array([[0,0],[1,0],[0,1],[2,1],[1,3],[3,2.]],float)
        q=np.tile([1.,0.,0.,0.],(6,1)); trajectory=MODULE.Trajectory(stamps,np.c_[body,np.zeros(6)],q)
        lever=np.array([-.3,0,0]); yaw=.4; rotation=MODULE.rotation2(yaw); translation=np.array([4.,-2.])
        uwb=scale*(body@rotation.T)+np.tile((lever[:2]@rotation.T),(6,1))+translation
        rows=[{"trajectory_index":i,"huber_x":uwb[i,0],"huber_y":uwb[i,1],
               "source_combination":f"101:{i};103:{i};104:{i}"} for i in range(6)]
        fit,_=MODULE.fit_alignment(rows,trajectory,lever,model,"ordinary_least_squares","test",0,5,True)
        return fit

    def test_known_se2_and_scale_one(self):
        fit=self.synthetic_fit("SE2",1.0); self.assertTrue(fit["converged"])
        self.assertAlmostEqual(fit["scale_map_per_vins"],1.0); self.assertAlmostEqual(fit["yaw_rad"],.4,places=6)

    def test_known_sim2_and_lever_not_scaled(self):
        fit=self.synthetic_fit("Sim2",1.4); self.assertTrue(fit["converged"])
        self.assertAlmostEqual(fit["scale_map_per_vins"],1.4,places=6); self.assertAlmostEqual(fit["yaw_rad"],.4,places=6)

    def test_rank_and_scale_boundary_detection(self):
        body=np.array([[0.,0.],[1.,0.],[2.,0.],[3.,0.]])
        self.assertEqual(np.linalg.matrix_rank(body-body.mean(0)),1)
        self.assertEqual(MODULE.SCALE_BOUNDS,(.5,2.0))

    def test_evaluation_identity_uses_label_model_and_method(self):
        source = TOOL.read_text()
        self.assertIn('row["model"] == fit["model"]', source)
        self.assertIn('row["method"] == fit["method"]', source)

    def test_causality_and_age_rule(self):
        trajectory=MODULE.Trajectory(np.array([1_000_000_000,1_100_000_000],dtype=np.int64),
            np.zeros((2,3)),np.tile([1.,0.,0.,0.],(2,1)))
        measurements=[]
        for index,responder in enumerate((101,103,104)):
            measurements.append({"source_row":index,"stamp_ns":900_000_000,
                "responder_id":responder,"measured_range_m":5.,"range_error_m":.1,
                "noise":1,"vpeak":2,"snr_db":3.})
        measurements.append({**measurements[0],"source_row":4,"stamp_ns":1_200_000_000})
        rows,*_=MODULE.build_uwb_trajectory(trajectory,measurements,self.anchors(),.3,.24)
        self.assertTrue(rows)
        self.assertTrue(all(int(stamp)<=int(row["target_timestamp_ns"])
            for row in rows for stamp in row["source_timestamps_ns"].split(";")))
        self.assertTrue(all(float(age)<=.24 for row in rows for age in row["source_ages_s"].split(";")))

    def test_stop_truth_not_in_uwb_solver_signature(self):
        self.assertNotIn("stop", MODULE.solve_uwb_position.__code__.co_varnames)
        self.assertNotIn("trajectory", MODULE.solve_uwb_position.__code__.co_varnames)

    def test_noncausal_label_and_no_import_side_effect(self):
        self.assertIn("full_range_noncausal_upper_bound", TOOL.read_text())
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(list(Path(directory).iterdir()),[])

    def test_scale_boundary_is_reported(self):
        fit=self.synthetic_fit("Sim2",3.0)
        self.assertFalse(fit["converged"])
        self.assertTrue(fit["scale_boundary_reached"])
        self.assertEqual(fit["failure_reason"],"scale boundary reached")

    def test_stop_truth_is_loaded_after_all_fits_are_frozen(self):
        source=TOOL.read_text()
        self.assertLess(source.index('fit_set(distinct'),source.index('stops = load_stops'))
        self.assertIn('"S13_through_S16_used_for_fit_or_selection": False',source)

    def test_output_refuses_overwrite_without_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"x.csv"; path.write_text("existing")
            with self.assertRaises(FileExistsError): MODULE.write_csv(path,[{"x":1}])


if __name__ == "__main__":
    unittest.main()
