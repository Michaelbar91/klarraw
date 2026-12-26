#!/bin/bash
# Auf einem Mac: signiert das Paket ad hoc (ohne Apple-Konto) und packt es: mac_fertig.sh <tar.gz> <Zielordner>
set -euo pipefail
tmp=$(mktemp -d)
tar -xzf "$1" -C "$tmp"
app="$tmp/KlarRaw/KlarRaw.app"
find "$app/Contents/Resources" -type f \( -name '*.dylib' -o -name '*.so' -o -name 'python3*' \) -print0 |
  while IFS= read -r -d '' f; do
    if file -b "$f" | grep -q Mach-O; then codesign --force -s - "$f"; fi
  done
codesign --force -s - "$app"
codesign --verify --deep --strict "$app"
ditto -c -k --keepParent "$tmp/KlarRaw" "$2/$(basename "$1" -unsigniert.tar.gz)-apple-chip.zip"
