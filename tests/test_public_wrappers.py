from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _run_help(script_name: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script_name), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


class WrapperHelpTests(unittest.TestCase):
    def test_all_wrapper_help_commands_exit_cleanly(self) -> None:
        for script_name in (
            "data.py",
            "build.py",
            "train.py",
            "evaluate.py",
            "analysis.py",
            "ablation.py",
        ):
            with self.subTest(script_name=script_name):
                result = _run_help(script_name)
                self.assertEqual(result.returncode, 0, msg=result.stderr)
                self.assertTrue(result.stdout.strip())

    def test_core_build_wrapper_excludes_ablation_tasks(self) -> None:
        result = _run_help("build.py")
        self.assertNotIn("materialize-coarse-views", result.stdout)
        self.assertNotIn("build-failure-hourly", result.stdout)
        self.assertNotIn("build-ignition-hourly", result.stdout)
        self.assertNotIn("build-failure-feature-engineered", result.stdout)

    def test_core_analysis_wrapper_excludes_ablation_summary_tasks(self) -> None:
        result = _run_help("analysis.py")
        self.assertNotIn("summarize-failure-hourly", result.stdout)
        self.assertNotIn("summarize-ignition-hourly", result.stdout)
        self.assertNotIn("summarize-failure-feature-engineering", result.stdout)

    def test_ablation_wrapper_contains_ablation_tasks(self) -> None:
        result = _run_help("ablation.py")
        self.assertIn("build-failure-hourly", result.stdout)
        self.assertIn("build-ignition-hourly", result.stdout)
        self.assertIn("summarize-ignition-hourly", result.stdout)


if __name__ == "__main__":
    unittest.main()
