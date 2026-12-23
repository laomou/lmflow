import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from compare_reports import compare


class CompareReportsTest(unittest.TestCase):
    def test_changed_added_and_removed_results(self):
        report = compare(
            {"language": "cpp", "results": [
                {"name": "a", "packets_per_second": 100, "nanoseconds_per_packet": 10},
                {"name": "removed", "packets_per_second": 1, "nanoseconds_per_packet": 1},
            ]},
            {"language": "python", "results": [
                {"name": "a", "packets_per_second": 125, "nanoseconds_per_packet": 8},
                {"name": "added", "packets_per_second": 2, "nanoseconds_per_packet": 2},
            ]},
        )
        self.assertEqual(report["baseline_language"], "cpp")
        self.assertEqual(report["candidate_language"], "python")
        self.assertEqual(report["results"][0]["packets_per_second_delta_percent"], 25.0)
        self.assertEqual(report["results"][1], {"name": "added", "status": "added"})
        self.assertEqual(report["results"][2], {"name": "removed", "status": "removed"})
        self.assertNotIn("regressions", report)

    def test_noise_calibrated_regression_detection(self):
        baseline = {
            "language": "cpp",
            "results": [
                {
                    "name": "steady",
                    "packets_per_second": 1000.0,
                    "nanoseconds_per_packet": 1000.0,
                    "dispersion": {
                        "packets_per_second": {"median_absolute_deviation": 5.0},
                        "nanoseconds_per_packet": {"median_absolute_deviation": 5.0},
                    },
                },
                {
                    "name": "noisy",
                    "packets_per_second": 1000.0,
                    "nanoseconds_per_packet": 1000.0,
                    "dispersion": {
                        "packets_per_second": {"median_absolute_deviation": 30.0},
                        "nanoseconds_per_packet": {"median_absolute_deviation": 30.0},
                    },
                },
            ],
        }
        candidate = {
            "language": "cpp",
            "results": [
                {
                    "name": "steady",
                    "packets_per_second": 900.0,
                    "nanoseconds_per_packet": 1111.11,
                    "dispersion": {
                        "packets_per_second": {"median_absolute_deviation": 4.5},
                        "nanoseconds_per_packet": {"median_absolute_deviation": 5.0},
                    },
                },
                {
                    "name": "noisy",
                    "packets_per_second": 900.0,
                    "nanoseconds_per_packet": 1111.11,
                    "dispersion": {
                        "packets_per_second": {"median_absolute_deviation": 27.0},
                        "nanoseconds_per_packet": {"median_absolute_deviation": 30.0},
                    },
                },
            ],
        }
        report = compare(
            baseline,
            candidate,
            min_regression_percent=5.0,
            mad_multiplier=5.0,
        )
        regressed_pairs = {(r["name"], r["metric"]) for r in report["regressions"]}
        self.assertEqual(
            regressed_pairs,
            {("steady", "packets_per_second"), ("steady", "nanoseconds_per_packet")},
        )

    def test_cli_fail_on_regression_exit_code(self):
        script = Path(__file__).resolve().parent / "compare_reports.py"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.json"
            cand = Path(tmp) / "cand.json"
            base.write_text(
                json.dumps({"language": "cpp", "results": [{"name": "k", "packets_per_second": 100.0}]}),
                encoding="utf-8",
            )
            cand.write_text(
                json.dumps({"language": "cpp", "results": [{"name": "k", "packets_per_second": 80.0}]}),
                encoding="utf-8",
            )
            failed = subprocess.run(
                [sys.executable, str(script), str(base), str(cand), "--fail-on-regression"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(failed.returncode, 1)
            payload = json.loads(failed.stdout)
            self.assertEqual(len(payload["regressions"]), 1)

            passed = subprocess.run(
                [sys.executable, str(script), str(base), str(base), "--fail-on-regression"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(passed.returncode, 0)


if __name__ == "__main__":
    unittest.main()
