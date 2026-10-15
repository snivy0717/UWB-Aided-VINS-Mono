#!/usr/bin/env python3
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


MODULE_PATH = Path(__file__).with_name("validate_uwb_preview_output_continuity_text2.py")
SPEC = importlib.util.spec_from_file_location("preview_continuity", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def frame(rows):
    return pd.DataFrame(rows)


class PreviewContinuityTest(unittest.TestCase):
    def test_rate_limit_uses_actual_dt(self):
        value, limited = MODULE.limit_vector_change([0, 0], [3, 4], 2.0)
        np.testing.assert_allclose(value, [1.2, 1.6])
        self.assertTrue(limited)

    def test_hold_timeout_then_smooth_exit(self):
        data = frame([
            {"target_timestamp_ns": 900_000_000, "generation": 1, "accepted": 0,
             "dp_vins_x": 0.0, "dp_vins_y": 0.0},
            {"target_timestamp_ns": 1_000_000_000, "generation": 1, "accepted": 1,
             "dp_vins_x": 1.0, "dp_vins_y": 0.0},
            {"target_timestamp_ns": 1_100_000_000, "generation": 1, "accepted": 0,
             "dp_vins_x": 0.0, "dp_vins_y": 0.0},
            {"target_timestamp_ns": 1_300_000_000, "generation": 1, "accepted": 0,
             "dp_vins_x": 0.0, "dp_vins_y": 0.0},
        ])
        events = [{"header_stamp_ns": 0, "receive_time_s": 0, "generation": 1,
                   "valid": 1, "frozen": 1}]
        output, states, _, _, _ = MODULE.replay_continuous_output(
            data, events, [], hold_timeout_s=0.24, max_output_dp_rate_mps=1.0)
        self.assertEqual(states, ["baseline_zero", "accepted_rate_limited",
                                  "holding_rejected", "baseline_zero"])
        self.assertGreater(output[2, 0], output[3, 0])

    def test_reboot_clears_without_smoothing(self):
        data = frame([
            {"target_timestamp_ns": 1_000_000_000, "generation": 1, "accepted": 1,
             "dp_vins_x": 1.0, "dp_vins_y": 0.0},
            {"target_timestamp_ns": 1_100_000_000, "generation": 1, "accepted": 0,
             "dp_vins_x": 0.0, "dp_vins_y": 0.0},
        ])
        events = [{"header_stamp_ns": 0, "receive_time_s": 0, "generation": 1,
                   "valid": 1, "frozen": 1}]
        output, states, _, _, _ = MODULE.replay_continuous_output(
            data, events, [1_050_000_000], hold_timeout_s=1.0, max_output_dp_rate_mps=100.0)
        np.testing.assert_allclose(output[1], [0, 0])
        self.assertTrue(states[1].startswith("cleared_"))

    def test_generation_change_clears(self):
        data = frame([
            {"target_timestamp_ns": 1_000_000_000, "generation": 1, "accepted": 1,
             "dp_vins_x": 1.0, "dp_vins_y": 0.0},
            {"target_timestamp_ns": 1_100_000_000, "generation": 2, "accepted": 0,
             "dp_vins_x": 0.0, "dp_vins_y": 0.0},
        ])
        events = [
            {"header_stamp_ns": 0, "receive_time_s": 0, "generation": 1, "valid": 1, "frozen": 1},
            {"header_stamp_ns": 1_050_000_000, "receive_time_s": 1, "generation": 2,
             "valid": 1, "frozen": 1},
        ]
        output, _, _, _, _ = MODULE.replay_continuous_output(
            data, events, [], hold_timeout_s=1.0, max_output_dp_rate_mps=100.0)
        np.testing.assert_allclose(output[1], [0, 0])

    def test_invalid_d_clears_without_exit_ramp(self):
        data = frame([
            {"target_timestamp_ns": 1_000_000_000, "generation": 1, "accepted": 1,
             "dp_vins_x": 1.0, "dp_vins_y": 0.0},
            {"target_timestamp_ns": 1_100_000_000, "generation": 1, "accepted": 0,
             "dp_vins_x": 0.0, "dp_vins_y": 0.0},
        ])
        events = [
            {"header_stamp_ns": 0, "receive_time_s": 0, "generation": 1, "valid": 1, "frozen": 1},
            {"header_stamp_ns": 1_050_000_000, "receive_time_s": 1, "generation": 1,
             "valid": 0, "frozen": 0},
        ]
        output, states, _, _, _ = MODULE.replay_continuous_output(
            data, events, [], hold_timeout_s=1.0, max_output_dp_rate_mps=100.0)
        np.testing.assert_allclose(output[1], [0, 0])
        self.assertEqual(states[1], "cleared_d_invalid")


if __name__ == "__main__":
    unittest.main()
