#!/usr/bin/env python3
"""Drive cmake/GpuNamEditorLayer.cmake through each Pulp SDK shape.

An SDK with Pulp's own UI keeps Pulp's view. One whose UI comes from Vellum
builds the editor on Vellum's view core, and is refused when the Vellum pieces
the editor needs are missing. On macOS an SDK with no view target is refused
rather than silently dropping the editor, gpu-nam-shot and gpu-nam-ui-test.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tools/validation/editor_layer_fixture"

CASES = [
    # name, flags, expect configure to succeed, text that must appear
    ("pulp-ui", ["FIXTURE_VIEW"], True,
     "RESULT vellum=OFF libs=pulp::view;pulp::canvas defs="),
    ("vellum-ui", ["FIXTURE_VIEW", "FIXTURE_VELLUM_BRIDGE", "FIXTURE_MIRROR_VIEW",
                   "FIXTURE_UI_FROM_VELLUM"], True,
     "RESULT vellum=ON libs=Vellum::MirrorView_core defs=GPU_NAM_VELLUM_EDITOR=1"),
    ("vellum-ui-without-bridge", ["FIXTURE_VIEW", "FIXTURE_MIRROR_VIEW",
                                  "FIXTURE_UI_FROM_VELLUM"], False, "which the editor needs (ViewProcessor<>)"),
    ("vellum-ui-without-view-core", ["FIXTURE_VIEW", "FIXTURE_VELLUM_BRIDGE",
                                     "FIXTURE_UI_FROM_VELLUM"], False,
     "exports no Vellum::MirrorView_core"),
]
if sys.platform == "darwin":
    CASES += [
        ("pulp-ui-without-view", [], False, "exports no pulp::view"),
        ("vellum-ui-without-view", ["FIXTURE_VELLUM_BRIDGE", "FIXTURE_MIRROR_VIEW",
                                    "FIXTURE_UI_FROM_VELLUM"], False, "exports no pulp::view"),
    ]


def main():
    failures = []
    with tempfile.TemporaryDirectory() as directory:
        for name, flags, ok, text in CASES:
            args = ["cmake", "-S", str(FIXTURE), "-B", str(Path(directory) / name),
                    f"-DGPU_NAM_SOURCE_DIR={ROOT}", *[f"-D{flag}=ON" for flag in flags]]
            result = subprocess.run(args, text=True, capture_output=True)
            output = result.stdout + result.stderr
            if (result.returncode == 0) != ok:
                failures.append(f"{name}: configure {'failed' if ok else 'succeeded'}:\n{output}")
            elif text not in output:
                failures.append(f"{name}: expected {text!r} in:\n{output}")
            else:
                print(f"ok: {name}")
    if failures:
        raise SystemExit("\n\n".join(failures))


if __name__ == "__main__":
    main()
