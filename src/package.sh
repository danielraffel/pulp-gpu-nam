#!/bin/bash
# GPU NAM release: invoke the generic Pulp combined-installer recipe
# (tools/scripts/build_combined_installer.sh) — ONE signed + notarized installer
# whose Customize pane offers the standalone app and the AU/VST3/CLAP/AAX plugins.
# This file is just the GPU-NAM-specific inputs; the packaging logic lives in the
# shared tool so every plugin uses the same one.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"        # the src/ dir
ROOT="$(cd "$HERE/.." && pwd)"               # the pulp-gpu-nam repo root
PULP="$ROOT/pulp"                            # the Pulp submodule (packaging tooling)
BUILD="${BUILD:-$ROOT/build}"
# Default the installer version from the single source in src/CMakeLists.txt
# (set(GPU_NAM_VERSION "x.y.z")) so the PKG can't drift from the bundle plists.
VER="${VER:-$(sed -n 's/.*set(GPU_NAM_VERSION "\([0-9][0-9.]*\)").*/\1/p' "$HERE/CMakeLists.txt" | head -1)}"
VER="${VER:-1.2.0}"   # fallback if the version line is ever moved/renamed
APP_ID="${APP_ID:-D10A184D5A207EAA926955447DC27E2AD965DFB8}"   # Developer ID Application
INST_ID="${INST_ID:-0E91CD0D8592220A75AE9D13D4031E36472EE58D}" # Developer ID Installer
OUT="${OUT:-/tmp/gpu-nam-release}"
# NOTARIZE=0 builds a signed, un-notarized test package; unset means 1. Any
# other value, including an empty string, is refused before anything is staged
# so a typo cannot quietly produce an un-notarized installer.
NOTARIZE="${NOTARIZE-1}"
# Optional pre-signed AAX bundle. PACE signs this before packaging.
GPU_NAM_AAX_SIGNED="${GPU_NAM_AAX_SIGNED-}"
case "$NOTARIZE" in
  0|1) ;;
  *) echo "error: NOTARIZE must be 0 or 1 (got '$NOTARIZE')" >&2; exit 2;;
esac

# pkgbuild records every extended attribute of a payload file as an AppleDouble
# (._) entry, and the installer then writes those entries out beside the real
# files. Package from staged copies with their attributes stripped, and ask the
# copy tools not to carry attributes. On recent macOS releases a process
# launched from an app tags every file it writes with com.apple.provenance, which xattr
# cannot remove; the payload check after the build refuses such a package.
export COPYFILE_DISABLE=1
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT   # staged bundles and the assembled content tree

# Assemble the optional sample-content tree the installer offers in its Customize
# pane: NAM example captures + a cabinet IR + a README, laid out as the plugin's
# file choosers expect (Models/, Cabinets/). Installed to
# /Library/Application Support/GPU NAM/ (see gpu_nam_content_dir()).
MODELS="$HERE/models"
CONTENT="$STAGE/content/GPU NAM"
mkdir -p "$CONTENT/Models" "$CONTENT/Cabinets"
cp "$MODELS/wavenet.nam"              "$CONTENT/Models/" 2>/dev/null \
  || cp "$MODELS/example.nam"         "$CONTENT/Models/wavenet.nam"
cp "$MODELS/wavenet_a1_standard.nam"  "$CONTENT/Models/"
cp "$MODELS/lstm.nam"                 "$CONTENT/Models/"
cp "$MODELS/cabinet.wav"              "$CONTENT/Cabinets/"
cp "$MODELS/README-content.txt"       "$CONTENT/README.txt"

# Stage the bundles. The recipe signs what it is given in place, so the build
# tree is left untouched as well.
for bundle in AU/GpuNam.component VST3/GpuNam.vst3 CLAP/GpuNam.clap src/GpuNam.app; do
  [ -d "$BUILD/$bundle" ] || { echo "error: $BUILD/$bundle is missing; build it first" >&2; exit 1; }
  mkdir -p "$STAGE/bundles/$(dirname "$bundle")"
  /usr/bin/ditto --noextattr --noacl --noqtn "$BUILD/$bundle" "$STAGE/bundles/$bundle"
done
if [ -n "$GPU_NAM_AAX_SIGNED" ]; then
  [ -d "$GPU_NAM_AAX_SIGNED" ] || { echo "error: GPU_NAM_AAX_SIGNED is not a bundle: $GPU_NAM_AAX_SIGNED" >&2; exit 1; }
  codesign --verify --deep --strict "$GPU_NAM_AAX_SIGNED" || { echo "error: GPU_NAM_AAX_SIGNED is not Apple-valid" >&2; exit 1; }
  mkdir -p "$STAGE/bundles/AAX"
  /usr/bin/ditto --noextattr --noacl --noqtn "$GPU_NAM_AAX_SIGNED" "$STAGE/bundles/AAX/GpuNam.aaxplugin"
fi
/usr/bin/xattr -cr "$STAGE"
tagged=$(/usr/bin/xattr -r "$STAGE" 2>/dev/null | grep -c 'com.apple.provenance' || true)
if [ "$tagged" != 0 ]; then
  echo "warning: $tagged staged files still carry com.apple.provenance (this shell tags what it writes);" >&2
  echo "         pkgbuild will add a ._ entry for each and the payload check will refuse the package." >&2
fi

args=(--name GpuNam --version "$VER"
      --sign-identity "$APP_ID" --installer-identity "$INST_ID" --out "$OUT"
      --plugin au   "$STAGE/bundles/AU/GpuNam.component"
      --plugin vst3 "$STAGE/bundles/VST3/GpuNam.vst3"
      --plugin clap "$STAGE/bundles/CLAP/GpuNam.clap"
      --app "Standalone app" "$STAGE/bundles/src/GpuNam.app"
      --content "Sample models & cabinet" \
                "NAM example captures (two WaveNet sizes + an LSTM) and a cabinet IR, installed to /Library/Application Support/GPU NAM. Optional — the plugin's file choosers open here first." \
                "/Library/Application Support/GPU NAM" "$CONTENT")


if [ -n "$GPU_NAM_AAX_SIGNED" ]; then
  args+=(--plugin aax "$STAGE/bundles/AAX/GpuNam.aaxplugin")
fi

if [ "$NOTARIZE" = 0 ]; then args+=(--no-notarize); fi

# Not exec'd: run as a child so package.sh's EXIT trap cleans the staging tree.
"$PULP/tools/scripts/build_combined_installer.sh" "${args[@]}"

# Count ._ entries in every component's raw payload. A package that has any is
# renamed so it cannot be mistaken for a release, and the script fails.
PKG="$OUT/GpuNam-$VER.pkg"
[ -f "$PKG" ] || { echo "error: the installer recipe did not write $PKG" >&2; exit 1; }
if ! "$ROOT/scripts/check_pkg_appledouble.sh" "$PKG"; then
  mv -f "$PKG" "$PKG.rejected"
  echo "error: $PKG carries AppleDouble (._) entries or could not be read; moved to $PKG.rejected" >&2
  exit 1
fi
echo "installer: $PKG"
