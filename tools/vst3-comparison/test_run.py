"""Regression tests for release benchmark admission and installer provenance."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run


class BenchmarkLauncherTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.probe = {
            "worker_available": True,
            "gate": {
                "load": 2, "idle_seconds": 120, "ac": True,
                "low_power": False, "thermal_nominal": True,
            },
            "gate_passed": False,
            "gate_failures": ["load"],
        }

    def probe_result(self, record):
        return subprocess.CompletedProcess([], 0, stdout=json.dumps(record))

    def admission(self):
        return [json.loads(line) for line in
                (self.root / "admission.jsonl").read_text().splitlines()]

    def test_retries_and_records_admission(self):
        ready = {**self.probe, "gate_passed": True, "gate_failures": []}
        with patch.object(run.subprocess, "run", side_effect=[
            self.probe_result(self.probe), self.probe_result(ready)
        ]), patch.object(run.time, "sleep") as sleep:
            self.assertEqual(run.wait_for_host("pulp", {}, self.root, 60), ready)
        sleep.assert_called_once()
        self.assertEqual(self.admission(), [self.probe, ready])

    def test_refusals_record_the_failed_probe(self):
        scenarios = [
            ({**self.probe, "worker_available": False}, "no native benchmark worker"),
            ({**self.probe, "gate": {}}, "lacks host probes"),
            (self.probe, "host admission failed: load"),
        ]
        for record, message in scenarios:
            with self.subTest(message=message), patch.object(
                run.subprocess, "run", return_value=self.probe_result(record)
            ), patch.object(run.time, "sleep") as sleep:
                with self.assertRaisesRegex(ValueError, message):
                    run.wait_for_host("pulp", {}, self.root, 0)
                sleep.assert_not_called()
                self.assertEqual(self.admission(), [record])
                (self.root / "admission.jsonl").unlink()

    def make_bundle(self, bundle):
        contents = bundle / "Contents"
        (contents / "MacOS").mkdir(parents=True)
        (contents / "Info.plist").write_bytes(plistlib.dumps({
            "CFBundleExecutable": "GpuNam",
            "CFBundleShortVersionString": "1.3.7",
        }))
        (contents / "MacOS/GpuNam").write_bytes(b"plugin executable")

    def test_installer_input_and_bundle_count(self):
        package = self.root / "release.pkg"
        package.write_bytes(b"final signed installer")
        reference = self.root / "reference.vst3"
        self.make_bundle(reference)
        model = self.root / "model.nam"
        model.write_bytes(b"model")
        for count in (0, 1, 2):
            output = self.root / f"run-{count}"
            argv = [
                "run.py", "--candidate-pkg", str(package), "--reference", str(reference),
                "--model", str(model), "--out", str(output),
            ]

            def invoke(command, **kwargs):
                if command[1] == "--expand-full":
                    for index in range(count):
                        self.make_bundle(Path(command[3]) / f"part-{index}/Payload/"
                                         "Library/Audio/Plug-Ins/VST3/GpuNam.vst3")
                elif command[1:3] == ["bench", "ab"]:
                    report_dir = Path(command[command.index("--out") + 1])
                    report_dir.mkdir()
                    (report_dir / "report.json").write_bytes(b"benchmark report")
                return subprocess.CompletedProcess(command, 0)

            with self.subTest(count=count), patch.object(sys, "argv", argv), patch.object(
                run.subprocess, "run", side_effect=invoke
            ) as process, patch.object(run, "wait_for_host", return_value=self.probe),                     contextlib.redirect_stderr(io.StringIO()) as stderr:
                if count == 1:
                    self.assertEqual(run.main(), 0)
                    receipt = json.loads((output / "inputs.json").read_text())
                    self.assertEqual(receipt["candidate_package_sha256"],
                                     hashlib.sha256(package.read_bytes()).hexdigest())
                    self.assertEqual(receipt["candidate"]["executable_sha256"],
                                     hashlib.sha256(b"plugin executable").hexdigest())
                    self.assertEqual(receipt["report_sha256"],
                                     hashlib.sha256(b"benchmark report").hexdigest())
                    self.assertIn(receipt["candidate"]["bundle"], receipt["command"])
                    self.assertEqual(process.call_count, 3)
                else:
                    with self.assertRaises(SystemExit):
                        run.main()
                    self.assertIn("expected exactly one GPU NAM VST3", stderr.getvalue())
                    self.assertEqual(process.call_count, 2)
                    self.assertFalse((output / "inputs.json").exists())
                process.assert_any_call(
                    ["/usr/sbin/pkgutil", "--check-signature", str(package)], check=True
                )
                process.assert_any_call(
                    ["/usr/sbin/pkgutil", "--expand-full", str(package),
                     str(output / "installer")], check=True
                )


if __name__ == "__main__":
    unittest.main()
