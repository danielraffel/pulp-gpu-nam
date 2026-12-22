"""Check that publication refuses mismatched benchmark and uploaded assets."""

import json
from pathlib import Path
import tempfile
import unittest

from publish import verify_draft
from run import sha256


class PublicationTests(unittest.TestCase):
    def test_draft_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            installer = root / "GpuNam-1.3.7.signed.pkg"
            installer.write_bytes(b"installer")
            report = root / "report-1.3.7-vs-0.8.2.json"
            report.write_text(json.dumps({
                "schema": "pulp.bench.ab.v1",
                "plan": {"format": "vst3", "b": "/installer/GpuNam.vst3"},
                "complete": True,
                "verdicts_withheld": False,
            }))
            receipt = root / "inputs-1.3.7-vs-0.8.2.json"
            receipt.write_text(json.dumps({
                "candidate": {"version": "1.3.7", "bundle": "/installer/GpuNam.vst3"},
                "candidate_package_sha256": sha256(installer),
                "report_sha256": sha256(report),
                "bench_environment": {"gate_passed": True},
            }))
            draft = {"tagName": "v1.3.7", "isDraft": True, "assets": [
                {"name": path.name, "digest": "sha256:" + sha256(path)}
                for path in (installer, receipt, report)
            ]}
            comparison = [(receipt, report)]
            verify_draft(draft, "v1.3.7", installer, comparison)
            with self.assertRaisesRegex(ValueError, "expected an uploaded draft"):
                verify_draft({**draft, "isDraft": False}, "v1.3.7", installer, comparison)
            draft["assets"][-1]["digest"] = "sha256:other-report"
            with self.assertRaisesRegex(ValueError, "uploaded asset digest"):
                verify_draft(draft, "v1.3.7", installer, comparison)
            report.write_text("{}")
            with self.assertRaisesRegex(ValueError, "report does not match"):
                verify_draft(draft, "v1.3.7", installer, comparison)
            installer.write_bytes(b"another installer")
            with self.assertRaisesRegex(ValueError, "candidate installer does not match"):
                verify_draft(draft, "v1.3.7", installer, comparison)


if __name__ == "__main__":
    unittest.main()
