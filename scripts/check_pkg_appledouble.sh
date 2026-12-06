#!/bin/bash
# Refuse an installer package whose component payloads carry AppleDouble (._)
# entries.
#
# pkgbuild records every extended attribute of a payload file as a ._ sibling
# entry. On recent macOS releases a file written by an app-launched process carries
# com.apple.provenance, which xattr cannot remove, so a package built from such a
# shell gains one ._ entry per file and installs them all.
#
# The count is taken from each component's raw cpio payload. `pkgutil
# --expand-full` folds ._ entries back into extended attributes, so a count
# taken after it reads 0 whatever the package holds.
#
# Usage: check_pkg_appledouble.sh PKG
# Exit status: 0 no ._ entries, 1 ._ entries found, 2 the package could not be read.
set -euo pipefail

pkg=${1:?usage: check_pkg_appledouble.sh PKG}
[ -f "$pkg" ] || { echo "check_pkg_appledouble: no such package: $pkg" >&2; exit 2; }

work=$(mktemp -d "${TMPDIR:-/tmp}/pkg-appledouble.XXXXXX")
trap 'rm -rf "$work"' EXIT

unreadable() { echo "check_pkg_appledouble: $1" >&2; exit 2; }

pkgutil --expand "$pkg" "$work/x" >/dev/null 2>"$work/expand.err" \
  || unreadable "pkgutil --expand failed: $(cat "$work/expand.err")"

find "$work/x" -name Payload -type f > "$work/payloads" \
  || unreadable "could not list component payloads"

total=0
components=0
while IFS= read -r payload; do
  components=$((components + 1))
  component=${payload#"$work/x/"}
  component=${component%/Payload}
  [ "$component" = Payload ] && component=$(basename "$pkg")
  # pkgbuild writes a gzip-compressed odc cpio archive. Anything else is not
  # something this check knows how to read, so it refuses rather than guess.
  magic=$(head -c 2 "$payload" | od -An -tx1 | tr -d ' \n')
  [ "$magic" = 1f8b ] || unreadable "$component: payload is not gzip (magic $magic)"
  gunzip -c < "$payload" > "$work/payload.cpio" \
    || unreadable "$component: payload does not decompress"
  cpio -it < "$work/payload.cpio" > "$work/list" 2>"$work/cpio.err" \
    || unreadable "$component: payload is not a readable cpio archive: $(cat "$work/cpio.err")"
  entries=$(wc -l < "$work/list" | tr -d ' ')
  [ "$entries" -gt 0 ] || unreadable "$component: payload lists no entries"
  n=$(grep -Ec '(^|/)\._' "$work/list" || true)
  echo "  payload $component entries=$entries appledouble=$n"
  total=$((total + n))
done < "$work/payloads"

[ "$components" -gt 0 ] || unreadable "no component payloads in $pkg"

echo "AppleDouble entries in raw payloads: $total ($components components)"
[ "$total" = 0 ] || exit 1
