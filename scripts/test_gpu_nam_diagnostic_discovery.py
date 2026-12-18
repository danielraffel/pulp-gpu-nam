import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


class DiagnosticDiscoveryTests(unittest.TestCase):
    def test_import_does_not_launch_diagnostic(self):
        script = Path(__file__).with_name("test_gpu_nam_diagnostic_controls.py")
        discovery_args = ["unittest", "discover", "-s", "scripts", "-p", "test_*.py"]
        with (
            patch.object(sys, "argv", discovery_args),
            patch("subprocess.run", side_effect=AssertionError("Import launched the diagnostic")),
        ):
            runpy.run_path(str(script))


if __name__ == "__main__":
    unittest.main()
