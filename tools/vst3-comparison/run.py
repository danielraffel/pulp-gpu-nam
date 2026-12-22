#!/usr/bin/env python3
"""Run Pulp's paired VST3 CPU benchmark with GPU NAM model fixtures."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import struct
import subprocess
import sys
import time


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
        return digest.hexdigest()


def bundle_identity(bundle):
    contents = bundle / "Contents"
    with (contents / "Info.plist").open("rb") as stream:
        info = plistlib.load(stream)
    executable = contents / "MacOS" / info["CFBundleExecutable"]
    identity = {
        "bundle": str(bundle),
        "version": info["CFBundleShortVersionString"],
        "executable_sha256": sha256(executable),
    }
    build_info = contents / "Resources" / "pulp-build-info.json"
    if build_info.is_file():
        identity["pulp_build_info"] = json.loads(build_info.read_text())
    return identity


def upstream_v082_state(model):
    # NeuralAmpModeler 0.8.2 serialized state, using its default CPU controls.
    strings = ("###NeuralAmpModeler###", "0.8.2", str(model), "")
    fields = [field.encode("utf-8") for field in strings]
    header = b"".join(struct.pack("<i", len(field)) + field for field in fields)
    # Input, gate threshold, bass, mid, treble, output, gate, EQ, IR,
    # input calibration enabled and level, output mode, Slim, host bypass.
    return header + struct.pack("<13di", 0, -80, 5, 5, 5, 0, 1, 1, 1, 0, 12, 1, 0, 0)


def wait_for_host(pulp, environment, output, wait_seconds):
    deadline = time.monotonic() + wait_seconds
    while True:
        probe = subprocess.run([pulp, "bench", "env", "--json"], env=environment,
                               capture_output=True, text=True, timeout=30, check=False)
        if not probe.stdout:
            raise ValueError(probe.stderr.strip() or "benchmark environment probe returned no data")
        bench_env = json.loads(probe.stdout)
        with (output / "admission.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(bench_env) + "\n")
        if not bench_env.get("worker_available"):
            raise ValueError("this Pulp CLI has no native benchmark worker")
        gate = bench_env.get("gate", {})
        missing = [key for key in ("load", "idle_seconds", "ac", "low_power", "thermal_nominal")
                   if gate.get(key) is None]
        if missing:
            raise ValueError("benchmark worker lacks host probes: " + ", ".join(missing))
        if bench_env.get("gate_passed"):
            return bench_env
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError("host admission failed: " + ", ".join(bench_env["gate_failures"]))
        time.sleep(min(60, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    candidate_input = parser.add_mutually_exclusive_group(required=True)
    candidate_input.add_argument("--candidate", type=Path)
    candidate_input.add_argument("--candidate-pkg", type=Path,
                                 help="extract the VST3 from the final signed macOS installer")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pulp", default="pulp", help="CLI with the native benchmark worker")
    parser.add_argument("--blocks", default="64,128,512")
    parser.add_argument("--pairs", default=30, type=int)
    parser.add_argument("--gate-profile", type=Path)
    parser.add_argument("--wait-for-host", type=int, default=0, metavar="SECONDS",
                        help="wait for the default host gate and save each admission attempt")
    parser.add_argument("--candidate-state", type=Path)
    reference_state = parser.add_mutually_exclusive_group()
    reference_state.add_argument("--reference-state", type=Path)
    reference_state.add_argument("--upstream-v082-state", action="store_true")
    parser.add_argument("--bit-identical", action="store_true")
    args = parser.parse_args()
    try:
        blocks = [int(block) for block in args.blocks.split(",")]
        if any(block < 1 or block > 800 for block in blocks):
            parser.error("--blocks must contain positive integers up to 800 for the stereo worker")
        if not 30 <= args.pairs <= 10_000:
            parser.error("--pairs must be between 30 and 10000")
        if args.wait_for_host < 0 or (args.wait_for_host and args.gate_profile):
            parser.error("--wait-for-host requires a nonnegative timeout and the default gate")
        output = args.out.resolve()
        output.mkdir(parents=True, exist_ok=False)
        package_sha256 = None
        if args.candidate_pkg is not None:
            package = args.candidate_pkg.resolve(strict=True)
            subprocess.run(["/usr/sbin/pkgutil", "--check-signature", str(package)], check=True)
            expanded = output / "installer"
            subprocess.run(["/usr/sbin/pkgutil", "--expand-full", str(package), str(expanded)],
                           check=True)
            candidates = list(expanded.glob("*/Payload/**/GpuNam.vst3"))
            if len(candidates) != 1:
                parser.error("expected exactly one GPU NAM VST3 in the installer")
            candidate = candidates[0]
            package_sha256 = sha256(package)
        else:
            candidate = args.candidate.resolve(strict=True)
        reference = args.reference.resolve(strict=True)
        model = args.model.resolve(strict=True)
        identities = {"candidate": bundle_identity(candidate), "reference": bundle_identity(reference)}
        if args.upstream_v082_state and identities["reference"]["version"] != "0.8.2":
            parser.error("--upstream-v082-state requires the NeuralAmpModelerPlugin 0.8.2 VST3")

        environment = dict(os.environ, GPU_NAM_MODEL=str(model))
        if args.gate_profile is None:
            bench_env = wait_for_host(args.pulp, environment, output, args.wait_for_host)
        else:
            probe = subprocess.run([args.pulp, "bench", "env", "--json"], env=environment,
                                   capture_output=True, text=True, timeout=30, check=False)
            bench_env = json.loads(probe.stdout)
            if not bench_env.get("worker_available"):
                parser.error("this Pulp CLI has no native benchmark worker")

        stimulus = output / "stimulus.json"
        stimulus.write_text(json.dumps({
            "input_channels": 2,
            "output_channels": 2,
            "frames": max(blocks) * 10_000,
        }) + "\n")
        state_a = args.reference_state
        if args.upstream_v082_state:
            state_a = output / "upstream-0.8.2-state.bin"
            state_a.write_bytes(upstream_v082_state(model))

        metadata = {
            **identities, "model": str(model), "model_sha256": sha256(model),
            "bench_environment": bench_env, "stimulus_sha256": sha256(stimulus),
        }
        command = [
            args.pulp, "bench", "ab", "--a", str(reference), "--b", str(candidate),
            "--label-a", "Reference " + identities["reference"]["version"],
            "--label-b", "Candidate " + identities["candidate"]["version"],
            "--format", "vst3", "--suite", "cpu", "--rates", "48000",
            "--blocks", args.blocks, "--pairs", str(args.pairs),
            "--stimulus", str(stimulus), "--out", str(output / "run"),
        ]
        for name, path in (
            ("--state-a", state_a), ("--state-b", args.candidate_state),
            ("--gate-profile", args.gate_profile),
        ):
            if path is not None:
                path = path.resolve(strict=True)
                command.extend((name, str(path)))
                metadata[name + "_sha256"] = sha256(path)
        if args.bit_identical:
            command.append("--bit-identical")
        if package_sha256 is not None:
            metadata["candidate_package_sha256"] = package_sha256
        metadata["command"] = command
        inputs = output / "inputs.json"
        inputs.write_text(json.dumps(metadata, indent=2) + "\n")
        result = subprocess.run(command, env=environment, check=False)
        report = output / "run" / "report.json"
        if report.is_file():
            metadata["report_sha256"] = sha256(report)
            receipt = output / "inputs.json.pending"
            receipt.write_text(json.dumps(metadata, indent=2) + "\n")
            receipt.replace(inputs)
        return result.returncode
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
