#!/usr/bin/env python3
"""The installer payload check refuses AppleDouble (._) entries.

Fixture packages are written byte by byte (odc cpio payload, PackageInfo, Bom)
and wrapped with pkgutil and productbuild, so no fixture file passes through
pkgbuild's extended-attribute handling and the tests behave the same on any
macOS host.
"""

import gzip
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "scripts" / "check_pkg_appledouble.sh"
PACKAGE = ROOT / "src" / "package.sh"
TOOLS = all(shutil.which(t) for t in ("pkgutil", "productbuild", "mkbom", "cpio"))


def odc_cpio(entries):
    """Return an odc ("070707") cpio archive holding (path, mode, data) entries."""
    out = bytearray()

    def member(name, mode, data, ino):
        raw = name.encode() + b"\0"
        out.extend(b"070707")
        for value, width in ((0, 6), (ino, 6), (mode, 6), (0, 6), (0, 6), (1, 6), (0, 6)):
            out.extend(b"%0*o" % (width, value))
        out.extend(b"%011o" % 0)
        out.extend(b"%06o" % len(raw))
        out.extend(b"%011o" % len(data))
        out.extend(raw)
        out.extend(data)

    for ino, (name, mode, data) in enumerate(entries, start=1):
        member(name, mode, data, ino)
    member("TRAILER!!!", 0, b"", 0)
    return bytes(out)


def component(workdir, ident, entries, payload=None):
    """Write a flat component package and return its path."""
    d = Path(workdir) / f"{ident}.expanded"
    d.mkdir()
    (d / "Payload").write_bytes(payload if payload is not None else gzip.compress(odc_cpio(entries)))
    (d / "PackageInfo").write_text(
        f'<?xml version="1.0" encoding="utf-8"?>\n'
        f'<pkg-info format-version="2" identifier="{ident}" version="1.0" '
        f'install-location="/Library/GpuNamTest" auth="root">\n'
        f'    <payload numberOfFiles="{len(entries)}" installKBytes="1"/>\n'
        f"</pkg-info>\n")
    bom_list = Path(workdir) / f"{ident}.bomlist"
    bom_list.write_text("".join(
        f"{name}\t{mode:o}\t0/0\n" if stat.S_ISDIR(mode) else f"{name}\t{mode:o}\t0/0\t{len(data)}\t0\n"
        for name, mode, data in entries))
    subprocess.run(["mkbom", "-i", str(bom_list), str(d / "Bom")], check=True)
    pkg = Path(workdir) / f"{ident}.pkg"
    subprocess.run(["pkgutil", "--flatten", str(d), str(pkg)], check=True, capture_output=True)
    return pkg


def product(workdir, name, components):
    """Wrap component packages in an unsigned product archive, as the release recipe does."""
    out = Path(workdir) / name
    cmd = ["productbuild"]
    for c in components:
        cmd += ["--package", str(c)]
    subprocess.run(cmd + [str(out)], check=True, capture_output=True)
    return out


DIR = stat.S_IFDIR | 0o755
FILE = stat.S_IFREG | 0o644
BUNDLE = [(".", DIR, b""), ("./GpuNam.vst3", DIR, b""), ("./GpuNam.vst3/Info.plist", FILE, b"<plist/>")]
CONTENT = [(".", DIR, b""), ("./Models", DIR, b""), ("./Models/lstm.nam", FILE, b"{}")]
APPLEDOUBLE = [("./Models/._lstm.nam", FILE, b"\0\5\26\7")]


def fixtures(workdir):
    """Clean and dirty product archives that differ only by one ._ entry in the last component."""
    a = Path(workdir) / "a"
    b = Path(workdir) / "b"
    a.mkdir()
    b.mkdir()
    clean = product(workdir, "clean.pkg", [component(a, "test.bundle", BUNDLE), component(a, "test.content", CONTENT)])
    dirty = product(workdir, "dirty.pkg", [component(b, "test.bundle", BUNDLE),
                                           component(b, "test.content", CONTENT + APPLEDOUBLE)])
    return clean, dirty


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


@unittest.skipUnless(sys.platform == "darwin" and TOOLS, "needs the macOS packaging tools")
class CheckPkgAppleDoubleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clean, self.dirty = fixtures(self.tmp.name)

    def check(self, pkg):
        return run(["/bin/bash", str(CHECK), str(pkg)])

    def test_clean_package_passes(self):
        # Every component has zero matches, so grep -c exits 1 on each; under
        # pipefail an unguarded count would abort here instead of passing.
        p = self.check(self.clean)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("AppleDouble entries in raw payloads: 0 (2 components)", p.stdout)

    def test_appledouble_entry_in_any_component_fails(self):
        p = self.check(self.dirty)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("AppleDouble entries in raw payloads: 1 (2 components)", p.stdout)
        self.assertIn("test.content.pkg entries=4 appledouble=1", p.stdout)

    def test_component_package_is_checked_directly(self):
        p = self.check(component(self.tmp.name, "single", CONTENT + APPLEDOUBLE))
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)

    def test_unreadable_payload_is_refused(self):
        bad = product(self.tmp.name, "bad-product.pkg", [component(self.tmp.name, "bad", CONTENT, payload=b"not a payload")])
        p = self.check(bad)
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("payload is not gzip", p.stderr)

    def test_empty_payload_is_refused(self):
        empty = component(self.tmp.name, "empty", [], payload=gzip.compress(odc_cpio([])))
        p = self.check(empty)
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("lists no entries", p.stderr)

    def test_missing_package_is_refused(self):
        p = self.check(Path(self.tmp.name) / "absent.pkg")
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)


@unittest.skipUnless(sys.platform == "darwin" and TOOLS, "needs the macOS packaging tools")
class PackageScriptTests(unittest.TestCase):
    """src/package.sh runs the check on what the installer recipe produced."""

    FAKE_RECIPE = """#!/bin/bash
set -euo pipefail
printf '%s\\n' "$@" > "$RECIPE_ARGS"
while [ $# -gt 0 ]; do
  case "$1" in
    --name) name=$2; shift 2;; --version) ver=$2; shift 2;; --out) out=$2; shift 2;;
    --plugin) shift 3;; --app) shift 3;; --content) shift 5;; *) shift;;
  esac
done
mkdir -p "$out"; cp "$FIXTURE_PKG" "$out/$name-$ver.pkg"
"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        t = Path(self.tmp.name)
        self.clean, self.dirty = fixtures(t)
        self.repo = t / "repo"
        (self.repo / "src" / "models").mkdir(parents=True)
        (self.repo / "scripts").mkdir()
        recipe = self.repo / "pulp" / "tools" / "scripts" / "build_combined_installer.sh"
        recipe.parent.mkdir(parents=True)
        shutil.copy(PACKAGE, self.repo / "src" / "package.sh")
        shutil.copy(CHECK, self.repo / "scripts" / "check_pkg_appledouble.sh")
        (self.repo / "src" / "CMakeLists.txt").write_text('set(GPU_NAM_VERSION "9.8.7")\n')
        for f in ("wavenet.nam", "wavenet_a1_standard.nam", "lstm.nam", "cabinet.wav", "README-content.txt"):
            (self.repo / "src" / "models" / f).write_text("x")
        recipe.write_text(self.FAKE_RECIPE)
        recipe.chmod(0o755)
        self.build = t / "build"
        for b in ("AU/GpuNam.component", "VST3/GpuNam.vst3", "CLAP/GpuNam.clap", "src/GpuNam.app"):
            (self.build / b / "Contents").mkdir(parents=True)
            (self.build / b / "Contents" / "Info.plist").write_text("<plist/>")
        self.out = t / "out"
        self.args = t / "recipe-args"

    def package(self, fixture, **env):
        e = dict(os.environ, BUILD=str(self.build), OUT=str(self.out), FIXTURE_PKG=str(fixture),
                 RECIPE_ARGS=str(self.args), **env)
        return run(["/bin/bash", str(self.repo / "src" / "package.sh")], env=e)

    def test_clean_package_is_kept(self):
        p = self.package(self.clean, NOTARIZE="0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue((self.out / "GpuNam-9.8.7.pkg").is_file())
        args = self.args.read_text().splitlines()
        self.assertIn("--no-notarize", args)
        # The recipe signs in place, so it must be handed the staged copies.
        plugin_paths = [args[i + 2] for i, a in enumerate(args) if a == "--plugin"]
        self.assertEqual(len(plugin_paths), 3)
        for path in plugin_paths:
            self.assertFalse(path.startswith(str(self.build)), path)

    def test_package_with_appledouble_fails_and_is_renamed(self):
        p = self.package(self.dirty)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("carries AppleDouble", p.stderr)
        self.assertNotIn("installer:", p.stdout)
        self.assertFalse((self.out / "GpuNam-9.8.7.pkg").exists())
        self.assertTrue((self.out / "GpuNam-9.8.7.pkg.rejected").is_file())
        self.assertNotIn("--no-notarize", self.args.read_text().splitlines())

    def test_notarize_one_proceeds_with_notarization(self):
        p = self.package(self.clean, NOTARIZE="1")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue((self.out / "GpuNam-9.8.7.pkg").is_file())
        self.assertNotIn("--no-notarize", self.args.read_text().splitlines())

    def test_malformed_notarize_is_refused_before_staging(self):
        for value in ("yes", "2", "", "true", "01"):
            with self.subTest(NOTARIZE=value):
                tmpdir = Path(self.tmp.name) / f"tmp-{len(value)}-{value or 'empty'}"
                tmpdir.mkdir()
                p = self.package(self.clean, NOTARIZE=value, TMPDIR=str(tmpdir))
                self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
                self.assertIn("NOTARIZE must be 0 or 1", p.stderr)
                self.assertNotIn("installer:", p.stdout)
                # Neither the recipe nor the staging step ran.
                self.assertFalse(self.args.exists())
                self.assertFalse(self.out.exists())
                self.assertEqual(list(tmpdir.iterdir()), [])

    def test_missing_bundle_fails_before_packaging(self):
        shutil.rmtree(self.build / "CLAP")
        p = self.package(self.clean)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertFalse(self.args.exists())


if __name__ == "__main__":
    unittest.main()
