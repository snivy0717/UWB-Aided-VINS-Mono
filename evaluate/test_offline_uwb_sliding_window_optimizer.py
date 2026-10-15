#!/usr/bin/env python3
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


BINARY = Path(os.environ.get(
    "UWB_OFFLINE_OPTIMIZER_BINARY",
    "/home/pc/文档/mycode/vins_ws/devel/lib/vins_estimator/"
    "offline_uwb_sliding_window_optimizer"))


class OfflineUwbSlidingWindowOptimizerTest(unittest.TestCase):
    def run_binary(self, *args):
        return subprocess.run(
            [str(BINARY), *args], check=False, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_help_has_no_output_side_effect(self):
        result = self.run_binary("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--gate-decisions", result.stdout)
        self.assertIn("--gate-run", result.stdout)
        self.assertIn("--group-role-config", result.stdout)
        self.assertIn("--merge-method", result.stdout)
        self.assertIn("--window-solutions", result.stdout)

    def test_production_self_test(self):
        result = self.run_binary("--self-test")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SELF_TEST_PASS", result.stdout)
        self.assertIn("gate run filtering", result.stdout)
        self.assertIn("configuration-driven evaluation", result.stdout)
        self.assertIn("atomic merge continuity", result.stdout)
        self.assertIn("range statistics semantics", result.stdout)
        self.assertIn("decoupled warm start", result.stdout)
        self.assertIn("center priority merge", result.stdout)
        self.assertIn("window solution replay identity", result.stdout)

    def test_existing_output_directory_is_rejected_before_input_read(self):
        with tempfile.TemporaryDirectory(prefix="uwb_optimizer_existing_") as directory:
            args = []
            for key in ("trajectory", "gate-decisions", "anchors", "d-summary",
                        "runtime-config", "optimizer-config", "stops", "controls",
                        "group-role-config", "bag", "uwb"):
            args += ["--" + key, "/definitely/not/read"]
        args += ["--gate-scheme", "causal_combined", "--gate-run", "run1",
                 "--merge-method", "atomic_whole_window",
                 "--output-dir", directory]
            result = self.run_binary(*args)
            self.assertEqual(result.returncode, 2)
            self.assertIn("already exists", result.stderr)


if __name__ == "__main__":
    unittest.main()
