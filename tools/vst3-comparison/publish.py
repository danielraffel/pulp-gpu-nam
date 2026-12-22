#!/usr/bin/env python3
"""Verify uploaded installer and benchmark evidence before publishing a draft."""

import argparse
import json
from pathlib import Path
import subprocess

from run import sha256


def verify_comparison(tag, installer_digest, inputs_path, report_path):
    inputs = json.loads(inputs_path.read_text())
    report = json.loads(report_path.read_text())
    if inputs["candidate"]["version"] != tag.removeprefix("v"):
        raise ValueError("benchmark candidate version does not match the release tag")
    if inputs["candidate_package_sha256"] != installer_digest:
        raise ValueError("benchmark candidate installer does not match the release installer")
    if inputs["report_sha256"] != sha256(report_path):
        raise ValueError("benchmark report does not match the input receipt")
    if inputs["bench_environment"].get("gate_passed") is not True:
        raise ValueError("benchmark did not pass default host admission")
    if report["schema"] != "pulp.bench.ab.v1":
        raise ValueError("unrecognized benchmark report schema")
    if report.get("complete") is not True:
        raise ValueError("benchmark report is incomplete")
    if report["plan"]["format"] != "vst3" or report["plan"]["b"] != inputs["candidate"]["bundle"]:
        raise ValueError("benchmark report does not identify the candidate VST3")


def verify_draft(draft, tag, installer, comparisons):
    if draft["tagName"] != tag or not draft["isDraft"]:
        raise ValueError("expected an uploaded draft for " + tag)
    assets = {asset["name"]: asset.get("digest") for asset in draft["assets"]}
    installer_digest = sha256(installer)
    if {name for name in assets if name.lower().endswith(".pkg")} != {installer.name}:
        raise ValueError("draft must contain exactly the installer that was benchmarked")
    local_assets = [(installer, installer_digest)]
    for inputs, report in comparisons:
        verify_comparison(tag, installer_digest, inputs, report)
        local_assets.extend(((inputs, sha256(inputs)), (report, sha256(report))))
    for path, digest in local_assets:
        if assets.get(path.name) != "sha256:" + digest:
            raise ValueError("uploaded asset digest does not match " + path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--repo", default="danielraffel/pulp-gpu-nam")
    parser.add_argument("--installer", required=True, type=Path)
    parser.add_argument("--comparison", required=True, action="append", nargs=2, type=Path,
                        metavar=("INPUTS", "REPORT"))
    args = parser.parse_args()
    try:
        gh_command = ["ghapp", "release"]
        draft = subprocess.check_output(
            [*gh_command, "view", args.tag, "--repo", args.repo,
             "--json", "tagName,isDraft,assets"], text=True
        )
        verify_draft(json.loads(draft), args.tag, args.installer, args.comparison)
        subprocess.run([*gh_command, "edit", args.tag, "--repo", args.repo,
                        "--verify-tag", "--draft=false"], check=True)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
